"""Phase 4: Heterogeneous Graph Transformer (HGT) for supplier disruption prediction.

Architecture, per weekly snapshot graph:
  1. Type-specific input encoders  Linear(F_type -> hidden) + GELU + dropout
     Node types have different feature sets (supplier 20, facilities 14, customer 10). HGT needs one hidden
     size, and separate encoders keep factory features from being read with supplier weights.
  2. L x HGTConv(hidden, hidden, metadata, heads)  (Hu et al., WWW 2020)
     Typed message passing: per-node-type K/Q/V projections and per-relation attention/message matrices,
     so "factory -> supplier" and "alternative supplier -> supplier" messages are learned separately, and
     multi-head attention weighs which neighbours matter. HGTConv's built-in gated skip connection keeps
     each node's own features. Needs every node type to receive messages, which the rev_* edges guarantee.
  3. Supplier embedding -> MLP head -> 1 logit ("a new disruption starts within H weeks").
Edge attributes are not used: HGTConv has no edge-feature input; relation types carry the edge semantics.

Training: one snapshot per step, BCE with pos_weight = negatives/positives of TRAINING labels, AdamW,
gradient clipping, early stopping on validation PR-AUC with the best weights restored.
"""
from __future__ import annotations

import copy
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch import nn
from torch_geometric.nn import HGTConv


class HGTClassifier(nn.Module):
    def __init__(self, metadata, in_dims: dict[str, int], hidden: int = 64, heads: int = 2, layers: int = 2,
                 dropout: float = 0.3):
        super().__init__()
        self.dropout = dropout
        self.encoders = nn.ModuleDict({k: nn.Linear(d, hidden) for k, d in in_dims.items()})
        self.convs = nn.ModuleList(HGTConv(hidden, hidden, metadata, heads=heads) for _ in range(layers))
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden, 1))

    def embed(self, x_dict, edge_index_dict) -> torch.Tensor:
        """Supplier embeddings [num_suppliers, hidden] after typed message passing."""
        h = {k: F.dropout(F.gelu(self.encoders[k](x)), self.dropout, self.training) for k, x in x_dict.items()}
        for conv in self.convs:
            h = {k: F.dropout(v, self.dropout, self.training) for k, v in conv(h, edge_index_dict).items()}
        return h["supplier"]

    def forward(self, x_dict, edge_index_dict) -> torch.Tensor:
        return self.head(self.embed(x_dict, edge_index_dict)).squeeze(-1)


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True, warn_only=True)


def build_model(snap, arch: dict) -> HGTClassifier:
    return HGTClassifier(snap.metadata(), {k: snap[k].x.shape[1] for k in snap.node_types},
                         hidden=arch["hidden"], heads=arch["heads"], layers=arch["layers"], dropout=arch["dropout"])


def split_snaps(snaps, split: str) -> list:
    out = [g for g in snaps if g.split == split]
    if not out:
        raise ValueError(f"no snapshots tagged {split!r}")
    return out


def pos_weight(train_snaps) -> float:
    y = torch.cat([g["supplier"].y[g["supplier"].label_mask] for g in train_snaps])
    pos = float(y.sum())
    if pos == 0 or pos == len(y):
        raise ValueError("training labels contain a single class")
    return (len(y) - pos) / pos


@torch.no_grad()
def predict_split(model: HGTClassifier, snaps, split: str):
    """y, probabilities, keys [(week, supplier_id)] for labelled rows of a split, in the same order as
    baseline.make_xy (week order, then supplier order)."""
    model.eval()
    ys, ps, keys = [], [], []
    for g in split_snaps(snaps, split):
        m = g["supplier"].label_mask
        ys.append(g["supplier"].y[m])
        ps.append(torch.sigmoid(model(g.x_dict, g.edge_index_dict))[m])
        keys += [(g.week, s) for s, keep in zip(g["supplier"].node_id, m.tolist()) if keep]
    return torch.cat(ys).numpy().astype(int), torch.cat(ps).numpy(), keys


def train_hgt(snaps, arch: dict, opt: dict, seed: int):
    """Train on 'train' snapshots, early-stop on 'val' PR-AUC. Returns (best model, history, info)."""
    set_seed(seed)
    train = split_snaps(snaps, "train")
    pw = pos_weight(train)
    model = build_model(snaps[0], arch)
    optim = torch.optim.AdamW(model.parameters(), lr=opt["lr"], weight_decay=opt["weight_decay"])
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(pw))
    order_rng = torch.Generator().manual_seed(seed)
    best_ap, best_state, best_epoch, wait, history = -1.0, None, 0, 0, []
    for epoch in range(1, opt["max_epochs"] + 1):
        model.train()
        losses = []
        for i in torch.randperm(len(train), generator=order_rng).tolist():
            g = train[i]
            m = g["supplier"].label_mask
            loss = loss_fn(model(g.x_dict, g.edge_index_dict)[m], g["supplier"].y[m])
            optim.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            losses.append(loss.item())
        y, p, _ = predict_split(model, snaps, "val")
        ap = float(average_precision_score(y, p))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_pr_auc": ap})
        if ap > best_ap:
            best_ap, best_state, best_epoch, wait = ap, copy.deepcopy(model.state_dict()), epoch, 0
        else:
            wait += 1
            if wait >= opt["patience"]:
                break
    model.load_state_dict(best_state)
    info = {"seed": seed, "best_epoch": best_epoch, "epochs_run": len(history), "val_pr_auc": best_ap,
            "pos_weight": pw, "n_parameters": sum(p.numel() for p in model.parameters())}
    return model, history, info


def save_checkpoint(path: str | Path, model: HGTClassifier, snap, arch: dict, extra: dict) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "arch": arch, "metadata": snap.metadata(),
                "in_dims": {k: snap[k].x.shape[1] for k in snap.node_types}, **extra}, path)
    torch.load(path, weights_only=True)   # fail now, not at evaluation, if anything unsafe slipped in
    return path


def load_checkpoint(path: str | Path) -> tuple[HGTClassifier, dict]:
    ckpt = torch.load(path, weights_only=True)   # plain tensors/containers only: safe loader
    a = ckpt["arch"]
    model = HGTClassifier(ckpt["metadata"], ckpt["in_dims"], hidden=a["hidden"], heads=a["heads"],
                          layers=a["layers"], dropout=a["dropout"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, ckpt
