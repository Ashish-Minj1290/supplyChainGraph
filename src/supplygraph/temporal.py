"""Phase 5: temporal heterogeneous GNN (HGT encoder + GRU) - model, windows and multi-horizon labels.

For target week t and window W the model reads snapshots t-W+1 .. t (oldest first, never later than t):
  1. a shared HGT encoder (the Phase 4 architecture, trained jointly with the GRU) turns each week's graph
     into supplier embeddings - the same weights for every week;
  2. per week, the embedding is concatenated with that supplier's own feature vector of that week;
  3. a GRU reads the W steps in chronological order; its last hidden state summarises the history;
  4. a head outputs one logit per horizon h: "a new disruption starts within weeks t+1..t+h".
Variants switch parts off (graph / raw / gru) for the HGT-only comparator and the ablations.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from supplygraph.hgt import HGTClassifier


class TemporalHGT(nn.Module):
    def __init__(self, metadata, in_dims: dict[str, int], enc: dict, variant: dict, n_horizons: int):
        super().__init__()
        self.window, self.use_graph = int(variant["window"]), bool(variant["graph"])
        self.use_raw, self.use_gru = bool(variant["raw"]), bool(variant["gru"])
        if not (self.use_graph or self.use_raw):
            raise ValueError("variant needs graph and/or raw features")
        if self.window < 1 or (not self.use_gru and self.window != 1):
            raise ValueError("window must be >= 1, and exactly 1 without a GRU")
        hidden = enc["hidden"]
        if self.use_graph:
            self.encoder = HGTClassifier(metadata, in_dims, hidden=hidden, heads=enc["heads"], layers=enc["layers"],
                                         dropout=enc["dropout"])
            self.encoder.head = nn.Identity()   # only .embed() is used
        d = (hidden if self.use_graph else 0) + (in_dims["supplier"] if self.use_raw else 0)
        self.seq = nn.GRU(d, hidden, batch_first=True) if self.use_gru else nn.Sequential(nn.Linear(d, hidden), nn.GELU())
        self.head = nn.Sequential(nn.Linear(hidden, hidden), nn.GELU(), nn.Dropout(enc["dropout"]),
                                  nn.Linear(hidden, n_horizons))

    def forward(self, window: list) -> torch.Tensor:
        """window: HeteroData snapshots, consecutive weeks, oldest first, last = target week.
        Returns logits [suppliers, horizons]."""
        if len(window) != self.window:
            raise ValueError(f"expected {self.window} snapshots, got {len(window)}")
        if any(b.week != a.week + 1 for a, b in zip(window, window[1:])):
            raise ValueError("window must be consecutive weeks in chronological order")
        steps = []
        for g in window:
            parts = [self.encoder.embed(g.x_dict, g.edge_index_dict)] if self.use_graph else []
            if self.use_raw:
                parts.append(g["supplier"].x)
            steps.append(torch.cat(parts, dim=-1))
        seq = torch.stack(steps, dim=1)                  # [suppliers, W, features]
        z = self.seq(seq)[1][-1] if self.use_gru else self.seq(seq[:, -1])
        return self.head(z)


def window(snaps: list, t: int, size: int) -> list:
    """Snapshots t-size+1 .. t. Refuses windows that would start before week 0 or reach past the data."""
    if t - size + 1 < 0 or t >= len(snaps):
        raise ValueError(f"week {t} has no full {size}-week history")
    out = snaps[t - size + 1: t + 1]
    if [g.week for g in out] != list(range(t - size + 1, t + 1)):
        raise ValueError("snapshots must be indexed by week")
    return out


def horizon_labels(raw_dir: str | Path, meta: dict, horizons: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """Y[t, s, k] = 1 if supplier s starts a disruption in weeks t+1..t+horizons[k]; M[t, s, k] = label is
    known inside the simulated period (t + h <= last week). Same definition as the Phase 2 label."""
    H = meta["label_horizon_weeks"]
    if not horizons or min(horizons) < 1 or max(horizons) > H:
        raise ValueError(f"horizons must lie in 1..{H} so the purged splits stay leak-free")
    ev = pd.read_csv(Path(raw_dir) / "disruption_events.csv")
    n_weeks, ids = meta["n_weeks"], meta["node_ids"]["supplier"]
    col = {s: i for i, s in enumerate(ids)}
    starts = np.zeros((n_weeks, len(ids)), bool)
    for s, w in zip(ev["supplier_id"], ev["start_week"]):
        if 0 <= w < n_weeks:
            starts[w, col[s]] = True
    Y = np.zeros((n_weeks, len(ids), len(horizons)), np.float32)
    M = np.zeros(Y.shape, bool)
    for k, h in enumerate(horizons):
        for t in range(n_weeks - h):
            Y[t, :, k] = starts[t + 1: t + h + 1].any(0)
            M[t, :, k] = True
    return torch.from_numpy(Y), torch.from_numpy(M)


def target_weeks(snaps: list, split: str, min_week: int) -> list[int]:
    """Weeks of a split usable as prediction targets (enough history for every variant)."""
    weeks = [g.week for g in snaps if g.split == split and g.week >= min_week]
    if not weeks:
        raise ValueError(f"no {split!r} weeks >= {min_week}")
    return weeks
