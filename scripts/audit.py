"""Phase 9 project audit: re-check every saved artifact against the data it claims to come from.

Checks (each prints PASS/FAIL; exit code 1 if any fails):
  data       raw CSVs pass the Phase 1 validator and match manifest.json hashes
  graph      saved HeteroData snapshots pass the Phase 2 tensor validation and were built from the same raw data
  scaling    feature scalers were fitted on training weeks only
  leakage    split is purged; no label / hidden ground-truth column is a model feature;
             predictions for week t do not change when every later snapshot is corrupted
  models     every baseline, HGT and temporal checkpoint loads, matches the raw data hash and reproduces the
             saved test predictions
  metrics    PR-AUC in metrics files equals PR-AUC recomputed from the saved test predictions

Usage:  uv run python scripts/audit.py      (reads only; writes nothing)
"""
from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score

from supplygraph import hgt
from supplygraph.baseline import dataset, load_run, predict
from supplygraph.graph import check_split, load_processed, unscale, validate_snapshots
from supplygraph.inference import load_model, predict_weeks
from supplygraph.schema import DATA_DICTIONARY
from supplygraph.validate import validate

RAW, PROC, ART = Path("data/raw"), Path("data/processed"), Path("artifacts")
results: list[tuple[str, str, bool, str]] = []


def check(section: str, name: str, ok: bool, detail: str = "") -> None:
    results.append((section, name, bool(ok), detail))
    print(f"  [{'PASS' if ok else 'FAIL'}] {section:8s} {name}" + (f"  ({detail})" if detail else ""))


# data -------------------------------------------------------------------------------------------------
manifest = json.loads((RAW / "manifest.json").read_text())
raw_checks = validate(RAW)
check("data", "Phase 1 validator", all(ok for _, ok, _ in raw_checks), f"{sum(ok for _, ok, _ in raw_checks)}/{len(raw_checks)}")
bad = [f for f, v in manifest["files"].items() if hashlib.sha256((RAW / f).read_bytes()).hexdigest() != v["sha256"]]
check("data", "raw files match manifest hashes", not bad, ", ".join(bad) or f"{len(manifest['files'])} files")
raw_sha = {f: v["sha256"] for f, v in manifest["files"].items()}

# graph ------------------------------------------------------------------------------------------------
snaps, meta = load_processed(PROC)
graph_checks = validate_snapshots(snaps, meta, RAW)
check("graph", "Phase 2 tensor validation", all(ok for _, ok, _ in graph_checks), f"{sum(ok for _, ok, _ in graph_checks)}/{len(graph_checks)}")
check("graph", "snapshots built from current raw data", meta["raw_sha256"] == raw_sha)
check("graph", "one snapshot per week", len(snaps) == meta["n_weeks"] and [g.week for g in snaps] == list(range(meta["n_weeks"])))

# scaling: if a scaler had been fitted on all weeks, the train-week mean of unscaled values would not equal it
train = range(meta["split"]["train"][0], meta["split"]["train"][1] + 1)
worst = 0.0
for kind in meta["feature_names"]:
    sc = meta["scalers"][kind]
    for j, name in enumerate(sc["columns"]):
        raw_train = np.concatenate([unscale(g, meta, kind, name) for g in snaps if g.week in train])
        worst = max(worst, abs(raw_train.mean() - sc["mean"][j]) / (sc["std"][j] or 1.0))
check("scaling", "node scalers = train-week mean/std", worst < 1e-3, f"max deviation {worst:.1e} std")

# leakage ----------------------------------------------------------------------------------------------
H = meta["label_horizon_weeks"]
try:
    check_split({f"{k}_weeks": v for k, v in meta["split"].items()}, meta["n_weeks"], H)
    check("leakage", "split purged by label horizon", True, f"{meta['split']} H={H}")
except ValueError as e:
    check("leakage", "split purged by label horizon", False, str(e))
forbidden = {d["column"] for d in DATA_DICTIONARY if d["role"] in ("label", "ground_truth")}
used = {c for v in meta["feature_names"].values() for c in v} | {c for v in meta["edge_feature_names"].values() for c in v}
check("leakage", "no label / ground-truth column used as a feature", not (used & forbidden),
      ", ".join(sorted(used & forbidden)) or f"{len(forbidden)} forbidden columns checked")

t = meta["split"]["test"][0]
corrupted = copy.deepcopy(snaps)   # every snapshot after week t: random features, flipped labels
gen = torch.Generator().manual_seed(0)
for g in corrupted[t + 1:]:
    for nt in g.node_types:
        g[nt].x = torch.randn(g[nt].x.shape, generator=gen) * 10
        if "y" in g[nt]:
            g[nt].y = 1 - g[nt].y

# models -----------------------------------------------------------------------------------------------
saved = pd.read_csv(ART / "metrics/test_predictions.csv")
analytics = pd.read_csv("reports/graph_analytics.csv")
for d in sorted((ART / "baseline").glob("*/preprocessing.json")):
    model, prep = load_run(d.parent)
    X, _, keys, _, _ = dataset(snaps, meta, analytics, prep["feature_set"], "test")
    got = pd.DataFrame(keys, columns=["week", "supplier_id"]).assign(p=predict(model, X))
    ref = saved[saved.run == d.parent.name].merge(got, on=["week", "supplier_id"], suffixes=("_saved", ""))
    check("models", f"baseline {d.parent.name} reproduces test predictions",
          prep["raw_sha256"] == raw_sha and len(ref) == len(got) and np.allclose(ref.p, ref.p_saved, atol=1e-5), f"{len(ref)} rows")

for d in sorted((ART / "hgt").glob("seed_*/model.pt")):
    model, ckpt = hgt.load_checkpoint(d)
    _, p, keys = hgt.predict_split(model, snaps, "test")
    got = pd.DataFrame(keys, columns=["week", "supplier_id"]).assign(p=p)
    ref = saved[saved.run == f"hgt__{d.parent.name}"].merge(got, on=["week", "supplier_id"], suffixes=("_saved", ""))
    check("models", f"HGT {d.parent.name} reproduces test predictions",
          ckpt["raw_sha256"] == raw_sha and len(ref) == len(got) and np.allclose(ref.p, ref.p_saved, atol=1e-5), f"{len(ref)} rows")
    with torch.no_grad():
        model.eval()
        same = torch.equal(model(snaps[t].x_dict, snaps[t].edge_index_dict), model(corrupted[t].x_dict, corrupted[t].edge_index_dict))
    check("leakage", f"HGT {d.parent.name}: week {t} prediction ignores later snapshots", same)

tsaved = pd.read_csv(ART / "metrics/temporal_test_predictions.csv")
test_weeks = list(range(meta["split"]["test"][0], meta["split"]["test"][1] + 1))
for d in sorted((ART / "temporal").glob("*/seed_*/model.pt")):
    variant, seed = d.parent.parent.name, int(d.parent.name.split("_")[1])
    model, ckpt = load_model(d)
    P = predict_weeks(model, snaps, test_weeks)
    got = pd.DataFrame([(w, s, h, P[i, j, k]) for i, w in enumerate(test_weeks)
                        for j, s in enumerate(meta["node_ids"]["supplier"]) for k, h in enumerate(ckpt["horizons"])],
                       columns=["week", "supplier_id", "horizon", "p"])
    mine = tsaved[(tsaved.variant == variant) & (tsaved.seed == seed)]
    ref = mine.merge(got, on=["week", "supplier_id", "horizon"], suffixes=("_saved", ""))
    check("models", f"temporal {variant}/seed {seed} reproduces test predictions",
          ckpt["raw_sha256"] == raw_sha and 0 < len(ref) == len(mine) and np.allclose(ref.p, ref.p_saved, atol=1e-5), f"{len(ref)} rows")
    if variant == "hgt_gru" and seed == 0:
        same = np.array_equal(predict_weeks(model, snaps, [t]), predict_weeks(model, corrupted, [t]))
        check("leakage", f"temporal hgt_gru (window {ckpt['variant']['window']}): week {t} prediction ignores later snapshots", same)

# metrics ----------------------------------------------------------------------------------------------
m = json.loads((ART / "metrics/metrics.json").read_text())
diff = max(abs(r["test"]["pr_auc"] - average_precision_score(saved[saved.run == r["run"]].y_true, saved[saved.run == r["run"]].p))
           for r in m["runs"])
check("metrics", "metrics.json PR-AUC = recomputed from saved predictions", diff < 1e-9, f"max diff {diff:.1e}, {len(m['runs'])} runs")
tm = json.loads((ART / "metrics/temporal_metrics.json").read_text())
diffs = []
for r in tm["runs"]:
    for h, v in r["horizons"].items():
        s = tsaved[(tsaved.variant == r["variant"]) & (tsaved.seed == r["seed"]) & (tsaved.horizon == int(h))]
        diffs.append(abs(v["test"]["pr_auc"] - average_precision_score(s.y_true, s.p)))
check("metrics", "temporal_metrics.json PR-AUC = recomputed", max(diffs) < 1e-9, f"max diff {max(diffs):.1e}, {len(diffs)} values")

n_fail = sum(not ok for _, _, ok, _ in results)
print(f"\n{len(results) - n_fail}/{len(results)} audit checks passed")
sys.exit(1 if n_fail else 0)
