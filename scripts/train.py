"""Train models. Uses ONLY the train and validation splits; the test split is never loaded here.

    python scripts/train.py [--models logreg xgboost hgt temporal] [--feature-sets tabular tabular+graph] [--seed 0]

Baselines -> artifacts/baseline/<model>__<feature set>/  (model.joblib|model.json, preprocessing.json)
HGT       -> artifacts/hgt/search.json                   (hidden x layers grid, seed 0, validation PR-AUC)
             artifacts/hgt/seed_<s>/model.pt, history.csv (best config retrained per seed in [hgt].seeds)
Temporal  -> artifacts/temporal/<variant>/seed_<s>/model.pt, history.csv  (every [temporal.variants] x seed)
"""
import argparse
import itertools
import json
import platform
import time
from pathlib import Path

import pandas as pd
import sklearn
import torch
import torch_geometric
import xgboost

from supplygraph import hgt, train_temporal
from supplygraph.baseline import FEATURE_SETS, MODELS, class_weights, dataset, fit, predict, save_run
from supplygraph.generator import load_config
from supplygraph.graph import load_processed
from supplygraph.metrics import best_f1_threshold
from supplygraph.temporal import horizon_labels

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--processed", default="data/processed")
p.add_argument("--analytics", default="reports/graph_analytics.csv")
p.add_argument("--config", default="configs/default.toml")
p.add_argument("--out", default="artifacts")
p.add_argument("--raw", default="data/raw")
p.add_argument("--models", nargs="+", default=[*MODELS, "hgt", "temporal"], choices=[*MODELS, "hgt", "temporal"])
p.add_argument("--variants", nargs="+", help="temporal variants to train (default: all in the config)")
p.add_argument("--feature-sets", nargs="+", default=list(FEATURE_SETS), choices=FEATURE_SETS)
p.add_argument("--seed", type=int, default=0, help="baseline seed (HGT seeds come from the config)")
a = p.parse_args()

snaps, meta = load_processed(a.processed)
analytics = pd.read_csv(a.analytics)
versions = {"python": platform.python_version(), "scikit-learn": sklearn.__version__, "xgboost": xgboost.__version__,
            "torch": str(torch.__version__), "torch_geometric": torch_geometric.__version__}  # str: TorchVersion breaks safe loading
baselines = [m for m in a.models if m in MODELS]

for fs in a.feature_sets if baselines else []:
    X_tr, y_tr, _, names, gscaler = dataset(snaps, meta, analytics, fs, "train")
    X_va, y_va, *_ = dataset(snaps, meta, analytics, fs, "val")
    weights, spw = class_weights(y_tr)
    for name in baselines:
        model, params, log = fit(name, X_tr, y_tr, X_va, y_va, a.seed)
        thr = best_f1_threshold(y_va, predict(model, X_va))
        prep = {
            "model": name, "feature_set": fs, "seed": a.seed, "feature_names": names,
            "supplier_scaler": meta["scalers"]["supplier"], "graph_scaler": gscaler,
            "class_weights": weights, "scale_pos_weight": spw,
            "train_rows": len(y_tr), "train_positives": int(y_tr.sum()),
            "params": params, "search": log, "threshold": thr, "threshold_rule": "max F1 on validation",
            "split": meta["split"], "label_horizon_weeks": meta["label_horizon_weeks"],
            "data_seed": meta["seed"], "raw_sha256": meta["raw_sha256"], "versions": versions,
        }
        run = save_run(Path(a.out) / "baseline" / f"{name}__{fs}", model, name, prep)
        best = max(r["val_pr_auc"] for r in log)
        print(f"{name:<8} {fs:<14} best {params}  val PR-AUC {best:.3f}  threshold {thr:.3f}  -> {run}")

if "hgt" in a.models:
    c = load_config(a.config)["hgt"]
    opt = {k: c[k] for k in ("lr", "weight_decay", "max_epochs", "patience")}
    out = Path(a.out) / "hgt"
    search, models = [], {}
    for hidden, layers in itertools.product(c["hidden"], c["layers"]):
        arch = {"hidden": hidden, "layers": layers, "heads": c["heads"], "dropout": c["dropout"]}
        t0 = time.perf_counter()
        model, history, info = hgt.train_hgt(snaps, arch, opt, seed=c["seeds"][0])
        search.append({**arch, **info, "seconds": round(time.perf_counter() - t0, 1)})
        models[(hidden, layers)] = (model, history, info)
        print(f"hgt search {arch}  val PR-AUC {info['val_pr_auc']:.3f}  best epoch {info['best_epoch']}"
              f"/{info['epochs_run']}  {search[-1]['seconds']}s")
    best = max(search, key=lambda r: r["val_pr_auc"])
    arch = {k: best[k] for k in ("hidden", "layers", "heads", "dropout")}
    out.mkdir(parents=True, exist_ok=True)
    (out / "search.json").write_text(json.dumps({"selected": arch, "search": search}, indent=2))
    for seed in c["seeds"]:
        if seed == c["seeds"][0]:
            model, history, info = models[(arch["hidden"], arch["layers"])]   # already trained in the search
        else:
            model, history, info = hgt.train_hgt(snaps, arch, opt, seed=seed)
        y, prob, _ = hgt.predict_split(model, snaps, "val")
        thr = best_f1_threshold(y, prob)
        run = out / f"seed_{seed}"
        hgt.save_checkpoint(run / "model.pt", model, snaps[0], arch, {
            "model": "hgt", "feature_set": "graph", "params": {**arch, **opt}, "info": info, "threshold": thr,
            "threshold_rule": "max F1 on validation", "split": meta["split"], "raw_sha256": meta["raw_sha256"],
            "label_horizon_weeks": meta["label_horizon_weeks"], "versions": versions})
        pd.DataFrame(history).to_csv(run / "history.csv", index=False)
        print(f"hgt seed {seed}  {arch}  val PR-AUC {info['val_pr_auc']:.3f}  epoch {info['best_epoch']}  "
              f"threshold {thr:.3f}  -> {run}")

if "temporal" in a.models:
    c = load_config(a.config)["temporal"]
    opt = {k: c[k] for k in ("lr", "weight_decay", "max_epochs", "patience")}
    Y, M = horizon_labels(a.raw, meta, c["horizons"])
    for name in a.variants or c["variants"]:
        variant = c["variants"][name]
        for seed in c["seeds"]:
            t0 = time.perf_counter()
            model, history, info = train_temporal.train_temporal(snaps, Y, M, c["horizons"], c["encoder"], variant,
                                                                 opt, seed, c["min_target_week"])
            run = Path(a.out) / "temporal" / name / f"seed_{seed}"
            train_temporal.save_checkpoint(run / "model.pt", model, snaps[0], c["encoder"], variant, c["horizons"],
                                           info["thresholds"], {
                "model": name, "params": opt, "info": info, "min_target_week": c["min_target_week"],
                "threshold_rule": "max F1 on validation, per horizon", "split": meta["split"],
                "raw_sha256": meta["raw_sha256"], "label_horizon_weeks": meta["label_horizon_weeks"],
                "versions": versions})
            pd.DataFrame(history).to_csv(run / "history.csv", index=False)
            print(f"temporal {name:<15} seed {seed}  val PR-AUC(h={max(c['horizons'])}) {info['val_pr_auc']:.3f}  "
                  f"epoch {info['best_epoch']}/{info['epochs_run']}  {time.perf_counter() - t0:.0f}s  -> {run}", flush=True)
