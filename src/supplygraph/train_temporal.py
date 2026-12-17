"""Phase 5 training: HGT encoder + GRU trained jointly, end to end, on multi-horizon labels.

One step = one target week t of the train split: the model reads snapshots t-W+1..t and predicts all
horizons at once. Loss = BCE over the known labels, pos_weight per horizon from TRAINING labels only.
Early stopping on validation PR-AUC at the longest horizon (same target as Phases 3-4).
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch import nn

from supplygraph.hgt import set_seed
from supplygraph.inference import predict_weeks
from supplygraph.metrics import best_f1_threshold
from supplygraph.temporal import TemporalHGT, target_weeks, window


def horizon_pos_weight(Y: torch.Tensor, M: torch.Tensor, weeks: list[int]) -> torch.Tensor:
    m, y = M[weeks], Y[weeks]
    pos, n = (y * m).sum((0, 1)), m.sum((0, 1)).float()
    if (pos == 0).any() or (pos == n).any():
        raise ValueError("a horizon has a single class in the training labels")
    return (n - pos) / pos


def val_scores(model, snaps, Y, M, weeks, k: int):
    """y, p at horizon index k for the known labels of `weeks` (week order, then supplier order)."""
    p = predict_weeks(model, snaps, weeks)[..., k]
    m = M[weeks][..., k].numpy()
    return Y[weeks][..., k].numpy()[m].astype(int), p[m]


def train_temporal(snaps, Y, M, horizons, enc: dict, variant: dict, opt: dict, seed: int, min_week: int):
    """Returns (best model, history, info). Only train and val snapshots/labels are read."""
    set_seed(seed)
    train, val = target_weeks(snaps, "train", min_week), target_weeks(snaps, "val", min_week)
    k = horizons.index(max(horizons))
    pw = horizon_pos_weight(Y, M, train)
    model = TemporalHGT(snaps[0].metadata(), {t: snaps[0][t].x.shape[1] for t in snaps[0].node_types},
                        enc, variant, len(horizons))
    optim = torch.optim.AdamW(model.parameters(), lr=opt["lr"], weight_decay=opt["weight_decay"])
    order_rng = torch.Generator().manual_seed(seed)
    best_ap, best_state, best_epoch, wait, history = -1.0, None, 0, 0, []
    for epoch in range(1, opt["max_epochs"] + 1):
        model.train()
        losses = []
        for i in torch.randperm(len(train), generator=order_rng).tolist():
            t = train[i]
            m = M[t]
            logits = model(window(snaps, t, model.window))
            loss = F.binary_cross_entropy_with_logits(logits[m], Y[t][m], pos_weight=pw.expand_as(m)[m])
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            losses.append(loss.item())
        ap = float(average_precision_score(*val_scores(model, snaps, Y, M, val, k)))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_pr_auc": ap})
        if ap > best_ap:
            best_ap, best_state, best_epoch, wait = ap, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= opt["patience"]:
                break
    model.load_state_dict(best_state)
    thresholds = [best_f1_threshold(*val_scores(model, snaps, Y, M, val, j)) for j in range(len(horizons))]
    info = {"seed": seed, "best_epoch": best_epoch, "epochs_run": len(history), "val_pr_auc": best_ap,
            "pos_weight": pw.tolist(), "thresholds": thresholds, "train_weeks": [train[0], train[-1]],
            "n_parameters": sum(p.numel() for p in model.parameters())}
    return model, history, info


def save_checkpoint(path: str | Path, model: TemporalHGT, snap, enc: dict, variant: dict, horizons: list[int],
                    thresholds: list[float], extra: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "metadata": snap.metadata(),
                "in_dims": {t: snap[t].x.shape[1] for t in snap.node_types}, "encoder": enc, "variant": variant,
                "horizons": list(horizons), "thresholds": [float(x) for x in thresholds], **extra}, path)
    torch.load(path, weights_only=True)   # fail now, not at inference, if anything unsafe slipped in
    return path
