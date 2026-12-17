"""Evaluate every trained model on validation and (once) on test, and write the experiment report.

    python scripts/evaluate.py

Models: artifacts/baseline/*/ (Phase 3) and artifacts/hgt/seed_*/ (Phase 4).
Writes artifacts/metrics/metrics.json, artifacts/metrics/test_predictions.csv,
reports/experiment_report.md and reports/figures/model_*.png.
Every model is scored on exactly the same (week, supplier) test rows, with the decision threshold it
stored at training time (chosen on validation), never tuned on test.
"""
import argparse
import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve

from supplygraph import hgt
from supplygraph.baseline import GRAPH_COLS, GRIDS, dataset, load_run, predict
from supplygraph.graph import load_processed
from supplygraph.metrics import bootstrap_ci, classification_metrics

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--artifacts", default="artifacts")
p.add_argument("--processed", default="data/processed")
p.add_argument("--analytics", default="reports/graph_analytics.csv")
p.add_argument("--reports", default="reports")
a = p.parse_args()

snaps, meta = load_processed(a.processed)
analytics = pd.read_csv(a.analytics)
art = Path(a.artifacts)


def same_data(name, saved):
    if saved["raw_sha256"] != meta["raw_sha256"] or saved["split"] != meta["split"]:
        raise SystemExit(f"{name}: trained on different data or split than {a.processed}; retrain")


# collect runs: each knows how to predict a split ------------------------------------------------------
runs = []
for d in sorted((art / "baseline").glob("*/preprocessing.json")):
    model, prep = load_run(d.parent)
    same_data(d.parent.name, prep)

    def pred(split, model=model, prep=prep):
        X, y, keys, names, _ = dataset(snaps, meta, analytics, prep["feature_set"], split)
        if names != prep["feature_names"]:
            raise SystemExit(f"{prep['model']}: feature names differ from training; retrain")
        return y, predict(model, X), keys

    imp = np.abs(model.coef_[0]) if prep["model"] == "logreg" else model.feature_importances_
    runs.append({"run": d.parent.name, "model": prep["model"], "feature_set": prep["feature_set"],
                 "params": prep["params"], "threshold": prep["threshold"], "predict": pred,
                 "importance": (prep["feature_names"], imp)})
for d in sorted((art / "hgt").glob("seed_*/model.pt")):
    model, ckpt = hgt.load_checkpoint(d)
    same_data(d.parent.name, ckpt)
    runs.append({"run": f"hgt__{d.parent.name}", "model": "hgt", "feature_set": "graph", "params": ckpt["params"],
                 "threshold": ckpt["threshold"], "info": ckpt["info"],
                 "predict": lambda split, model=model: hgt.predict_split(model, snaps, split),
                 "history": pd.read_csv(d.parent / "history.csv")})
if not runs:
    raise SystemExit(f"no trained models under {art}: run scripts/train.py first")

# score ------------------------------------------------------------------------------------------------
results, preds, curves, ref_keys = [], [], {}, None
for r in runs:
    row = {k: r[k] for k in ("run", "model", "feature_set", "params")} | ({"info": r["info"]} if "info" in r else {})
    for split in ("val", "test"):
        y, prob, keys = r["predict"](split)
        row[split] = classification_metrics(y, prob, r["threshold"])
        if split == "test":
            if ref_keys is None:
                ref_keys = keys
            elif keys != ref_keys:
                raise SystemExit(f"{r['run']}: test rows differ from {runs[0]['run']}; comparison would be unfair")
            row["test"]["ci95"] = bootstrap_ci(y, prob)
            curves[r["run"]] = precision_recall_curve(y, prob)
            preds.append(pd.DataFrame({"run": r["run"], "week": [k[0] for k in keys],
                                       "supplier_id": [k[1] for k in keys], "y_true": y, "p": prob}))
    results.append(row)

KEYS = ("pr_auc", "roc_auc", "precision", "recall", "f1")
hgt_rows = [r for r in results if r["model"] == "hgt"]
hgt_summary = {s: {k: [float(np.mean([r[s][k] for r in hgt_rows])), float(np.std([r[s][k] for r in hgt_rows]))]
                   for k in KEYS} for s in ("val", "test")} if hgt_rows else None

metrics_dir = art / "metrics"
metrics_dir.mkdir(parents=True, exist_ok=True)
(metrics_dir / "metrics.json").write_text(json.dumps({"runs": results, "hgt_mean_std": hgt_summary}, indent=2))
pd.concat(preds).to_csv(metrics_dir / "test_predictions.csv", index=False)

# figures ----------------------------------------------------------------------------------------------
figs = Path(a.reports) / "figures"
figs.mkdir(parents=True, exist_ok=True)
prev = results[0]["test"]["prevalence"]
fig, ax = plt.subplots(figsize=(7, 5))
for r in results:
    pr, rc, _ = curves[r["run"]]
    ax.plot(rc, pr, lw=1.6 if r["model"] == "hgt" else 1.0, ls="-" if r["model"] == "hgt" else "--",
            label=f"{r['run']} (AP {r['test']['pr_auc']:.3f})")
ax.axhline(prev, color="gray", ls=":", label=f"random (= prevalence {prev:.3f})")
ax.set(xlabel="recall", ylabel="precision", title="Test precision-recall curves", ylim=(0, 1))
ax.legend(fontsize=7)
fig.savefig(figs / "model_pr_curves.png", dpi=130, bbox_inches="tight")

fig, axes = plt.subplots(1, len(results), figsize=(2.7 * len(results), 2.9))
for ax, r in zip(np.atleast_1d(axes), results):
    cm = r["test"]["confusion_matrix"]
    m = np.array([[cm["tn"], cm["fp"]], [cm["fn"], cm["tp"]]])
    ax.imshow(m, cmap="Blues")
    for (i, j), v in np.ndenumerate(m):
        ax.text(j, i, v, ha="center", va="center", color="white" if v > m.max() / 2 else "black")
    ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["pred 0", "pred 1"], yticklabels=["true 0", "true 1"])
    ax.set_title(r["run"].replace("__", "\n"), fontsize=8)
fig.suptitle("Test confusion matrices (threshold chosen on validation)")
fig.tight_layout()
fig.savefig(figs / "model_confusion_matrices.png", dpi=130, bbox_inches="tight")

imps = [r for r in runs if "importance" in r]
if imps:
    fig, axes = plt.subplots(1, len(imps), figsize=(4.5 * len(imps), 5))
    for ax, r in zip(np.atleast_1d(axes), imps):
        names, imp = r["importance"]
        top = np.argsort(imp)[-10:]
        ax.barh([names[i] for i in top], imp[top])
        ax.set_title(r["run"].replace("__", "\n") + ("\n|coefficient|" if r["model"] == "logreg" else "\ngain share"), fontsize=9)
        ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(figs / "model_feature_importance.png", dpi=130, bbox_inches="tight")

hist = [r for r in runs if "history" in r]
if hist:
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for r in hist:
        h = r["history"]
        axes[0].plot(h["epoch"], h["train_loss"], label=r["run"])
        axes[1].plot(h["epoch"], h["val_pr_auc"], label=r["run"])
        axes[1].axvline(r["info"]["best_epoch"], ls=":", lw=0.8, color=axes[1].lines[-1].get_color())
    axes[0].set(title="HGT training loss (weighted BCE)", xlabel="epoch")
    axes[1].set(title="HGT validation PR-AUC (dotted = restored best epoch)", xlabel="epoch")
    axes[1].legend(fontsize=8)
    fig.savefig(figs / "model_hgt_training.png", dpi=130, bbox_inches="tight")

# report -----------------------------------------------------------------------------------------------
base_prep = json.loads(next((art / "baseline").glob("*/preprocessing.json")).read_text()) if imps else None
split_rows = []
for s in ("train", "val", "test"):
    _, y, keys, *_ = dataset(snaps, meta, analytics, "tabular", s)
    lo, hi = meta["split"][s]
    split_rows.append(f"| {s} | {lo}-{hi} | {meta['snapshot_dates'][lo]} .. {meta['snapshot_dates'][hi]} "
                      f"| {len(y)} | {int(y.sum())} | {y.mean():.1%} |")


def ci(r, k):
    c = r["test"]["ci95"][k]
    return f"{r['test'][k]:.3f} [{c[0]:.3f}, {c[1]:.3f}]"


test_rows = [f"| {r['run']} | {ci(r, 'pr_auc')} | {ci(r, 'roc_auc')} | {r['test']['precision']:.3f} | "
             f"{r['test']['recall']:.3f} | {r['test']['f1']:.3f} | {r['test']['brier']:.3f} | {r['test']['threshold']:.3f} |"
             for r in results]
if hgt_summary:
    t = hgt_summary["test"]
    test_rows.append(f"| **HGT mean +/- std ({len(hgt_rows)} seeds)** | {t['pr_auc'][0]:.3f} +/- {t['pr_auc'][1]:.3f} | "
                     f"{t['roc_auc'][0]:.3f} +/- {t['roc_auc'][1]:.3f} | {t['precision'][0]:.3f} | {t['recall'][0]:.3f} | "
                     f"{t['f1'][0]:.3f} +/- {t['f1'][1]:.3f} | | |")
val_rows = [f"| {r['run']} | {r['val']['pr_auc']:.3f} | {r['val']['roc_auc']:.3f} | {r['val']['precision']:.3f} | "
            f"{r['val']['recall']:.3f} | {r['val']['f1']:.3f} |" for r in results]
cm_rows = [f"| {r['run']} | " + " | ".join(str(r["test"]["confusion_matrix"][k]) for k in ("tn", "fp", "fn", "tp")) + " |"
           for r in results]
param_rows = [f"| {r['run']} | `{json.dumps(r['params'])}` |" for r in results if r["model"] != "hgt"]

hgt_section = ""
if hgt_rows:
    search = json.loads((art / "hgt" / "search.json").read_text())
    s_rows = [f"| {s['hidden']} | {s['layers']} | {s['n_parameters']} | {s['val_pr_auc']:.3f} | {s['best_epoch']} / "
              f"{s['epochs_run']} | {s['seconds']} |" for s in search["search"]]
    seed_rows = [f"| {r['info']['seed']} | {r['info']['best_epoch']} / {r['info']['epochs_run']} | "
                 f"{r['info']['val_pr_auc']:.3f} | {r['test']['pr_auc']:.3f} |" for r in hgt_rows]
    o = hgt_rows[0]["params"]
    hgt_section = f"""
## Phase 4 - Heterogeneous Graph Transformer (HGT)
Per weekly snapshot (5 node types, 9 edge types incl. reverse edges):
1. **Type-specific encoders** `Linear(F_type -> hidden)` + GELU + dropout: node types have different feature
   sets (supplier 20, facilities 14, customer 10); HGT needs one hidden size.
2. **{search['selected']['layers']} x HGTConv** (hidden {search['selected']['hidden']}, {o['heads']} heads): per-type key/query/value
   projections and per-relation attention and message weights, so each relation (e.g. factory -> supplier
   vs alternative supplier -> supplier) is learned separately; attention weighs individual neighbours.
   Built-in gated skip connection keeps each node's own features. Reverse edges make every node type
   receive messages (without `rev_supplies` suppliers would only hear from alternative suppliers).
3. **Head**: MLP on the supplier embedding -> 1 logit.
* Edge attributes are not used (HGTConv has no edge-feature input); relation types carry edge meaning.
* Loss: BCE with `pos_weight` = {hgt_rows[0]['info']['pos_weight']:.3f} (training negatives / positives).
* Optimiser: AdamW (lr {o['lr']}, weight decay {o['weight_decay']}), gradient clipping 1.0, dropout {o['dropout']},
  one snapshot per step in seeded random order, up to {o['max_epochs']} epochs.
* Early stopping: validation PR-AUC, patience {o['patience']}; the best epoch's weights are restored and checkpointed.
* Message passing happens **inside one week's graph**, whose features are all known at week t.

Architecture search (seed {hgt_rows[0]['info']['seed']}, validation PR-AUC):

| hidden | layers | parameters | val PR-AUC | best / run epochs | seconds |
|---|---|---|---|---|---|
{chr(10).join(s_rows)}

Selected configuration retrained per seed:

| seed | best / run epochs | val PR-AUC | test PR-AUC |
|---|---|---|---|
{chr(10).join(seed_rows)}

![HGT training](figures/model_hgt_training.png)
"""

report = f"""# Experiment report - supplier disruption prediction (Phases 3-4)

*Generated by `scripts/evaluate.py` on {date.today().isoformat()}. All data is **synthetic** (generator seed
{meta['seed']}); these numbers describe the simulator, not any real supply chain.*

## Task
Predict, for every supplier at week *t*, whether a **new disruption starts in weeks t+1..t+{meta['label_horizon_weeks']}**.
One row = one (supplier, week); only rows whose label is known are used. All models are scored on the
**same {results[0]['test']['n']} test rows** (checked by `evaluate.py`).

## Data and chronological split
| split | weeks | dates (snapshot = Sunday) | rows | positives | positive rate |
|---|---|---|---|---|---|
{chr(10).join(split_rows)}

Purge gaps (weeks {meta['split']['train'][1] + 1}-{meta['split']['val'][0] - 1} and
{meta['split']['val'][1] + 1}-{meta['split']['test'][0] - 1}) ensure no label window (t+1..t+{meta['label_horizon_weeks']}) of
an earlier split overlaps a later split.

## Features (all available at the prediction cutoff, end of week t)
* **tabular** ({len(meta['feature_names']['supplier'])}): {', '.join(meta['feature_names']['supplier'])}.
  Lead-time / on-time features use only deliveries that had **arrived** by week t.
* **tabular+graph**: + static NetworkX structure ({', '.join(GRAPH_COLS)}).
* **graph** (HGT): the whole week-t heterogeneous graph: every node type's features plus typed edges.
* Continuous features are z-scored with mean/std from **training weeks only**.

## Leakage controls
1. Features for week t are computed from data dated <= t (generator prefix test; Phase 2 graph validator).
2. Labels, the event table and arrival-only fields (actual lead time, on-time flag) are never features.
3. Scalers, class weights and `pos_weight` use training rows only; `scripts/train.py` never loads the test split.
4. Hyperparameters, early stopping and decision thresholds use the validation split only.
5. Test metrics are computed once, with the stored validation threshold.

## Phase 3 - baselines
* Logistic Regression (L2), C in {[g['C'] for g in GRIDS['logreg']]}, class weights n / (2 count)
  {'= {0: %.3f, 1: %.3f}' % (base_prep['class_weights']['0'], base_prep['class_weights']['1']) if base_prep else ''}.
* XGBoost (hist), max_depth x learning_rate x min_child_weight grid, early stopping on validation PR-AUC,
  `scale_pos_weight` {f"= {base_prep['scale_pos_weight']:.3f}" if base_prep else ''}.

| run | selected hyperparameters |
|---|---|
{chr(10).join(param_rows)}
{hgt_section}
## Results - test (weeks {meta['split']['test'][0]}-{meta['split']['test'][1]}, evaluated once)
Random-ranking reference: PR-AUC = positive rate = **{prev:.3f}**, ROC-AUC = 0.5.
Brackets: 95% bootstrap interval over rows (1000 resamples).

| run | PR-AUC [95% CI] | ROC-AUC [95% CI] | precision | recall | F1 | Brier | threshold |
|---|---|---|---|---|---|---|---|
{chr(10).join(test_rows)}

### Test confusion matrices
| run | TN | FP | FN | TP |
|---|---|---|---|---|
{chr(10).join(cm_rows)}

## Results - validation (used for selection, therefore optimistic)
| run | PR-AUC | ROC-AUC | precision | recall | F1 |
|---|---|---|---|---|---|
{chr(10).join(val_rows)}

## Figures
![PR curves](figures/model_pr_curves.png)
![Confusion matrices](figures/model_confusion_matrices.png)
![Feature importance](figures/model_feature_importance.png)

## Caveats
* Synthetic data: results show how methods behave on a known simulator, not real-world performance.
* Small evaluation sets ({results[0]['val']['n']} validation / {results[0]['test']['n']} test rows,
  {results[0]['val']['positives']} / {results[0]['test']['positives']} positives): differences inside the intervals are not meaningful.
* Bootstrap resamples rows; rows of the same week are correlated, so intervals are somewhat optimistic.
* Class weighting / `pos_weight` inflates predicted probabilities: Brier scores are not calibrated.
* Weighted losses and thresholds were selected on a quiet validation period ({results[0]['val']['prevalence']:.1%} positive).

## Reproduce
```
uv sync
uv run python scripts/generate_data.py      # seed {meta['seed']} -> data/raw
uv run python scripts/build_graph.py        # -> data/processed, reports/graph_analytics.csv
uv run python scripts/train.py              # -> artifacts/baseline/*, artifacts/hgt/*
uv run python scripts/evaluate.py           # -> this report
```
Raw data SHA-256 (supplier_snapshots.csv): `{meta['raw_sha256']['supplier_snapshots.csv'][:16]}...`
"""
(Path(a.reports) / "experiment_report.md").write_text(report, encoding="utf-8")
for r in results:
    t = r["test"]
    print(f"{r['run']:<24} test PR-AUC {t['pr_auc']:.3f} [{t['ci95']['pr_auc'][0]:.3f}, {t['ci95']['pr_auc'][1]:.3f}]  "
          f"ROC-AUC {t['roc_auc']:.3f}  P {t['precision']:.2f} R {t['recall']:.2f} F1 {t['f1']:.2f}  (val PR-AUC {r['val']['pr_auc']:.3f})")
if hgt_summary:
    print(f"HGT mean +/- std test PR-AUC {hgt_summary['test']['pr_auc'][0]:.3f} +/- {hgt_summary['test']['pr_auc'][1]:.3f}")
print(f"random reference PR-AUC = {prev:.3f}\nreport -> {a.reports}/experiment_report.md")
