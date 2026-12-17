"""Phase 5 inference: load a trained temporal checkpoint and score suppliers for a week.

Deliberately imports no training code (a test enforces this), so the API in Phase 7 can depend on it alone.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from supplygraph.temporal import TemporalHGT, window


def load_model(path: str | Path) -> tuple[TemporalHGT, dict]:
    ckpt = torch.load(path, weights_only=True)   # plain tensors/containers only: safe loader
    model = TemporalHGT(ckpt["metadata"], ckpt["in_dims"], ckpt["encoder"], ckpt["variant"], len(ckpt["horizons"]))
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    cal = Path(path).with_name("calibration.json")   # written by scripts/robustness.py (Platt, validation weeks)
    ckpt["calibration"] = json.loads(cal.read_text()) if cal.exists() else None
    return model, ckpt


@torch.no_grad()
def predict_weeks(model: TemporalHGT, snaps: list, weeks: list[int]) -> np.ndarray:
    """Risk probabilities [len(weeks), suppliers, horizons]; week t only sees snapshots <= t."""
    model.eval()
    return torch.stack([torch.sigmoid(model(window(snaps, t, model.window))) for t in weeks]).numpy()


def risk_table(model: TemporalHGT, ckpt: dict, snaps: list, week: int) -> pd.DataFrame:
    """One row per supplier: risk and alert flag (validation-chosen threshold) for each horizon."""
    p = predict_weeks(model, snaps, [week])[0].astype(np.float64)   # float64: clean 4-decimal JSON
    g = snaps[week]
    out = pd.DataFrame({"supplier_id": g["supplier"].node_id, "week": week, "snapshot_date": g.snapshot_date})
    for k, h in enumerate(ckpt["horizons"]):
        out[f"risk_h{h}"] = p[:, k].round(4)
        out[f"flag_h{h}"] = (p[:, k] >= ckpt["thresholds"][k]).astype(int)
        if (c := ckpt.get("calibration")) is not None:
            q = np.clip(p[:, k], 1e-6, 1 - 1e-6)
            out[f"calibrated_h{h}"] = (1 / (1 + np.exp(-(c["a"][k] * np.log(q / (1 - q)) + c["b"][k])))).round(4)
    return out.sort_values(f"risk_h{max(ckpt['horizons'])}", ascending=False, ignore_index=True)


GNN_MEANING = ("estimated probability that the supplier STARTS a disruption within h weeks after the snapshot "
               "(learned from synthetic data; weak signal, see reports/temporal_report.md). Raw values are not "
               "calibrated: compare ranks. 'calibrated', where present, is Platt-scaled on validation weeks. "
               "Not an input to the deterministic simulation.")


INFLUENCE_MEANING = ("change in the longest-horizon probability when this neighbour's messages to the supplier are "
                     "removed in every week of the window and the model is re-run (occlusion). Positive = the "
                     "neighbour pushes the risk up. Model behaviour on synthetic data, not a causal effect.")


def _rows(t: torch.Tensor) -> list:
    return [round(float(v), 4) for v in t]


@torch.no_grad()
def trace_supplier(model: TemporalHGT, ckpt: dict, snaps: list, week: int, supplier_id: str) -> dict:
    """Every stage of one real forward pass for one supplier: input features, per-type encoding, HGT message
    passing, GRU memory per week, output probabilities, plus each in-neighbour's occlusion influence."""
    model.eval()
    win = window(snaps, week, model.window)                 # ValueError if there is not enough history
    ids = list(win[-1]["supplier"].node_id)
    if supplier_id not in ids:
        raise KeyError(supplier_id)
    i = ids.index(supplier_id)

    steps, seq = [], []
    for g in win:
        rec, parts = {"week": int(g.week), "input": _rows(g["supplier"].x[i])}, []
        if model.use_graph:
            enc = model.encoder
            h = {k: F.gelu(enc.encoders[k](x)) for k, x in g.x_dict.items()}   # eval: dropout is a no-op
            rec["encoded"] = _rows(h["supplier"][i])
            for conv in enc.convs:
                h = conv(h, g.edge_index_dict)
            rec["message_passed"] = _rows(h["supplier"][i])
            parts.append(h["supplier"])
        if model.use_raw:
            parts.append(g["supplier"].x)
        seq.append(torch.cat(parts, dim=-1))
        steps.append(rec)
    seq = torch.stack(seq, dim=1)
    if model.use_gru:
        out = model.seq(seq)[0]                              # [suppliers, W, hidden]; last step = final memory
        for k, rec in enumerate(steps):
            rec["memory"] = _rows(out[i, k])
        z = out[:, -1]
    else:
        z = model.seq(seq[:, -1])
    logits = model.head(z)
    assert torch.allclose(logits, model(win), atol=1e-5), "trace must reproduce the model's own forward pass"
    prob = torch.sigmoid(logits[i])

    neighbours = []
    last = len(ckpt["horizons"]) - 1
    for et in win[-1].edge_types:
        src_t, rel, dst_t = et
        if dst_t != "supplier":
            continue
        ei = win[-1][et].edge_index
        for j in sorted(set(ei[0, ei[1] == i].tolist())):
            cut = []
            for g in win:
                g2 = g.clone()
                e = g2[et].edge_index
                g2[et].edge_index = e[:, ~((e[0] == j) & (e[1] == i))]
                cut.append(g2)
            p_wo = float(torch.sigmoid(model(cut)[i, last]))
            neighbours.append({"node_id": win[-1][src_t].node_id[j], "type": src_t, "relation": rel,
                               "probability_without": round(p_wo, 4),
                               "influence": round(float(prob[last]) - p_wo, 4) + 0.0})
    neighbours.sort(key=lambda n: -abs(n["influence"]))

    enc = ckpt["encoder"]
    return {
        "supplier_id": supplier_id, "week": int(week), "model": f"{ckpt['model']} seed {ckpt['info']['seed']}",
        "architecture": {"hidden": enc["hidden"], "heads": enc["heads"], "hgt_layers": enc["layers"],
                         "window": model.window, "uses_graph": model.use_graph, "uses_raw_features": model.use_raw,
                         "uses_gru": model.use_gru, "input_dims": ckpt["in_dims"], "horizons": ckpt["horizons"],
                         "edge_types": [list(e) for e in win[-1].edge_types]},
        "steps": steps,
        "logits": _rows(logits[i]),
        "probability": {f"h{h}": round(float(prob[k]), 4) for k, h in enumerate(ckpt["horizons"])},
        "threshold": {f"h{h}": round(float(t), 4) for h, t in zip(ckpt["horizons"], ckpt["thresholds"])},
        "neighbours": neighbours, "influence_meaning": INFLUENCE_MEANING, "meaning": GNN_MEANING,
    }


def describe_supplier(tab: pd.DataFrame, ckpt: dict, supplier_id: str) -> dict:
    """One supplier's row of a risk_table, with its rank at the longest horizon (1 = highest risk)."""
    hit = tab.index[tab["supplier_id"] == supplier_id]
    if not len(hit):
        raise KeyError(supplier_id)
    i = int(hit[0])
    return {"model": f"{ckpt['model']} seed {ckpt['info']['seed']}", "week": int(tab.at[i, "week"]),
            "risk": {f"h{h}": float(tab.at[i, f"risk_h{h}"]) for h in ckpt["horizons"]},
            "flag": {f"h{h}": int(tab.at[i, f"flag_h{h}"]) for h in ckpt["horizons"]},
            "rank_among_suppliers": i + 1, "n_suppliers": len(tab), "meaning": GNN_MEANING}
