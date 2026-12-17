"""Evaluate the Phase 5 temporal models per prediction horizon and write the temporal report.

    python scripts/evaluate_temporal.py

Reads artifacts/temporal/<variant>/seed_<s>/model.pt (from scripts/train.py --models temporal).
Writes artifacts/metrics/temporal_metrics.json, artifacts/metrics/temporal_test_predictions.csv,
reports/temporal_report.md and reports/figures/temporal_*.png.
Every variant is scored on the same (week, supplier) test rows; at h = H these are checked to be exactly
the Phase 3/4 test rows. Thresholds come from the checkpoint (chosen on validation), never from test.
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

from supplygraph.graph import load_processed
from supplygraph.inference import load_model, predict_weeks
from supplygraph.metrics import bootstrap_ci, classification_metrics
from supplygraph.temporal import horizon_labels

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--artifacts", default="artifacts")
p.add_argument("--processed", default="data/processed")
p.add_argument("--raw", default="data/raw")
p.add_argument("--reports", default="reports")
a = p.parse_args()

snaps, meta = load_processed(a.processed)
art = Path(a.artifacts)
paths = sorted((art / "temporal").glob("*/seed_*/model.pt"))
if not paths:
    raise SystemExit(f"no temporal models under {art}/temporal: run scripts/train.py --models temporal first")

H = meta["label_horizon_weeks"]
runs, horizons = [], None
for path in paths:
    model, ckpt = load_model(path)
    if ckpt["raw_sha256"] != meta["raw_sha256"] or ckpt["split"] != meta["split"]:
        raise SystemExit(f"{path}: trained on different data or split than {a.processed}; retrain")
    if horizons not in (None, ckpt["horizons"]):
        raise SystemExit(f"{path}: horizons {ckpt['horizons']} differ from other runs {horizons}")
    horizons = ckpt["horizons"]
    runs.append({"variant": path.parent.parent.name, "seed": ckpt["info"]["seed"], "model": model, "ckpt": ckpt,
                 "history": pd.read_csv(path.parent / "history.csv")})
Y, M = horizon_labels(a.raw, meta, horizons)
weeks = {s: [g.week for g in snaps if g.split == s] for s in ("val", "test")}
if min(weeks["val"]) < max(r["ckpt"]["min_target_week"] for r in runs):
    raise SystemExit("validation starts before min_target_week: some variants lack history")


def rows(split, k):
    """y, mask and row keys at horizon index k for the known labels of a split (week order, then supplier)."""
    m = M[weeks[split]][..., k].numpy()
    keys = [(t, s) for i, t in enumerate(weeks[split]) for s, keep in zip(snaps[t]["supplier"].node_id, m[i]) if keep]
    return Y[weeks[split]][..., k].numpy()[m].astype(int), m, keys


# score ------------------------------------------------------------------------------------------------
_, _, keys_H = rows("test", horizons.index(H))
ref = art / "metrics" / "test_predictions.csv"
if ref.exists():
    ph = pd.read_csv(ref)
    first = ph[ph["run"] == ph["run"].iloc[0]]
    if list(zip(first["week"], first["supplier_id"])) != keys_H:
        raise SystemExit("temporal test rows at h=H differ from the Phase 3/4 test rows; comparison would be unfair")

results, preds = [], []
for r in runs:
    P = {s: predict_weeks(r["model"], snaps, weeks[s]) for s in ("val", "test")}
    row = {"variant": r["variant"], "seed": r["seed"], "info": r["ckpt"]["info"], "variant_cfg": r["ckpt"]["variant"],
           "horizons": {}}
    for k, h in enumerate(horizons):
        row["horizons"][h] = {}
        for s in ("val", "test"):
            y, m, keys = rows(s, k)
            prob = P[s][..., k][m]
            row["horizons"][h][s] = classification_metrics(y, prob, r["ckpt"]["thresholds"][k])
            if s == "test":
                row["horizons"][h]["test"]["ci95"] = bootstrap_ci(y, prob)
                preds.append(pd.DataFrame({"variant": r["variant"], "seed": r["seed"], "horizon": h,
                                           "week": [t for t, _ in keys], "supplier_id": [x for _, x in keys],
                                           "y_true": y, "p": prob}))
    results.append(row)

KEYS = ("pr_auc", "roc_auc", "precision", "recall", "f1")
variants = list(dict.fromkeys(r["variant"] for r in results))


def mean_std(v, h, s, k):
    x = [r["horizons"][h][s][k] for r in results if r["variant"] == v]
    return [float(np.mean(x)), float(np.std(x))]


summary = {v: {h: {s: {k: mean_std(v, h, s, k) for k in KEYS} for s in ("val", "test")} for h in horizons}
           for v in variants}
prevalence = {h: results[0]["horizons"][h]["test"]["prevalence"] for h in horizons}

paired = {}
if {"hgt_only", "hgt_gru"} <= set(variants):   # same seed, same data order: a paired comparison
    by = {(r["variant"], r["seed"]): r for r in results}
    seeds = sorted(s for v, s in by if v == "hgt_gru" and ("hgt_only", s) in by)
    for h in horizons:
        d = [by["hgt_gru", s]["horizons"][h]["test"]["pr_auc"] - by["hgt_only", s]["horizons"][h]["test"]["pr_auc"]
             for s in seeds]
        paired[h] = {"seeds": seeds, "diff": d, "mean": float(np.mean(d)), "std": float(np.std(d)),
                     "gru_better": int(sum(x > 0 for x in d))}

out = art / "metrics"
out.mkdir(parents=True, exist_ok=True)
(out / "temporal_metrics.json").write_text(json.dumps(
    {"horizons": horizons, "prevalence": prevalence, "runs": results, "mean_std": summary,
     "paired_hgt_gru_vs_hgt_only": paired}, indent=2))
pd.concat(preds).to_csv(out / "temporal_test_predictions.csv", index=False)

# figures ----------------------------------------------------------------------------------------------
figs = Path(a.reports) / "figures"
figs.mkdir(parents=True, exist_ok=True)
fig, ax = plt.subplots(figsize=(7.5, 4.5))
xs = np.arange(len(horizons))
for i, v in enumerate(variants):
    ax.errorbar(xs + (i - len(variants) / 2) * 0.06, [summary[v][h]["test"]["pr_auc"][0] for h in horizons],
                yerr=[summary[v][h]["test"]["pr_auc"][1] for h in horizons], marker="o", capsize=3, label=v,
                lw=2 if v in ("hgt_only", "hgt_gru") else 1)
ax.plot(xs, [prevalence[h] for h in horizons], "k:", label="random (= prevalence)")
ax.set(xticks=xs, xticklabels=[f"h={h}" for h in horizons], ylabel="test PR-AUC (mean +/- std over seeds)",
       title="Test PR-AUC by prediction horizon")
ax.legend(fontsize=7)
fig.savefig(figs / "temporal_pr_auc_by_horizon.png", dpi=130, bbox_inches="tight")

fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
for r in runs:
    if r["variant"] in ("hgt_only", "hgt_gru"):
        h, ls = r["history"], "-" if r["variant"] == "hgt_gru" else "--"
        axes[0].plot(h["epoch"], h["train_loss"], ls=ls, label=f"{r['variant']} s{r['seed']}")
        axes[1].plot(h["epoch"], h["val_pr_auc"], ls=ls, label=f"{r['variant']} s{r['seed']}")
axes[0].set(title="training loss (weighted BCE, all horizons)", xlabel="epoch")
axes[1].set(title=f"validation PR-AUC at h={H} (early-stopping target)", xlabel="epoch")
axes[1].legend(fontsize=7)
fig.savefig(figs / "temporal_training.png", dpi=130, bbox_inches="tight")

# report -----------------------------------------------------------------------------------------------
DESC = {"hgt_only": "HGT on week t only (Phase 4 architecture, multi-horizon head) - comparator",
        "hgt_gru": "HGT per week + raw supplier features -> GRU over 4 weeks - **main model**",
        "hgt_raw_w1": "HGT + raw features, week t only, no GRU - isolates the effect of history",
        "gru_no_graph": "raw supplier features -> GRU over 4 weeks, no graph - isolates the graph",
        "hgt_gru_no_raw": "HGT embeddings -> GRU over 4 weeks, no raw skip features",
        "hgt_gru_w8": "as hgt_gru with an 8-week window - longer history"}


def ms(x):
    return f"{x[0]:.3f} +/- {x[1]:.3f}"


def table(fmt):
    return "\n".join(f"| {v} | " + " | ".join(fmt(v, h) for h in horizons) + " |" for v in variants)


n_params = {r["variant"]: r["info"]["n_parameters"] for r in results}
var_rows = "\n".join(f"| {v} | {DESC.get(v, '')} | {n_params[v]} |" for v in variants)
hz_rows = table(lambda v, h: f"{ms(summary[v][h]['test']['pr_auc'])} ({summary[v][h]['test']['pr_auc'][0] / prevalence[h]:.2f}x)")
roc_rows = table(lambda v, h: ms(summary[v][h]["test"]["roc_auc"]))
f1_rows = table(lambda v, h: f"{summary[v][h]['test']['f1'][0]:.3f} (P {summary[v][h]['test']['precision'][0]:.2f} / "
                             f"R {summary[v][h]['test']['recall'][0]:.2f})")
val_rows = table(lambda v, h: ms(summary[v][h]["val"]["pr_auc"]))
seed_rows = "\n".join(
    f"| {r['variant']} | {r['seed']} | {r['info']['best_epoch']} / {r['info']['epochs_run']} | {r['info']['val_pr_auc']:.3f} | "
    + " | ".join(f"{r['horizons'][h]['test']['pr_auc']:.3f} [{r['horizons'][h]['test']['ci95']['pr_auc'][0]:.3f}, "
                 f"{r['horizons'][h]['test']['ci95']['pr_auc'][1]:.3f}]" for h in horizons) + " |" for r in results)
pair_rows = "\n".join(f"| h={h} | {', '.join(f'{x:+.3f}' for x in d['diff'])} | {d['mean']:+.3f} +/- {d['std']:.3f} | "
                      f"{d['gru_better']} / {len(d['seeds'])} |" for h, d in paired.items()) or "| - | not available | | |"
ref_rows = []
mp = art / "metrics" / "metrics.json"
if mp.exists():
    m4 = json.loads(mp.read_text())
    ref_rows = [f"| {r['run']} (Phase {'4' if r['model'] == 'hgt' else '3'}) | {r['test']['pr_auc']:.3f} |" for r in m4["runs"]]
    if m4.get("hgt_mean_std"):
        ref_rows.append(f"| Phase 4 HGT mean +/- std | {ms(m4['hgt_mean_std']['test']['pr_auc'])} |")
ref_rows += [f"| {v} (Phase 5, h={H}) | {ms(summary[v][H]['test']['pr_auc'])} |" for v in variants]
hh = " | ".join(f"h={h}" for h in horizons)
sep = "|---" * (len(horizons) + 1) + "|"
r0, c0, ck = results[0]["horizons"], results[0]["info"], runs[0]["ckpt"]
enc, prm = ck["encoder"], ck["params"]

report = f"""# Phase 5 report - temporal heterogeneous GNN (HGT + GRU)

*Generated by `scripts/evaluate_temporal.py` on {date.today().isoformat()}. All data is **synthetic** (generator seed
{meta['seed']}); these numbers describe the simulator, not any real supply chain.*

## Task
For every supplier at week *t*, predict for each horizon h in {horizons} whether a **new disruption starts in
weeks t+1..t+h**. h = {H} is exactly the Phase 3/4 label; the test rows at h = {H} are checked to be the same
{r0[H]['test']['n']} (week, supplier) rows used for the baselines and the Phase 4 HGT.

| | {hh} |
{sep}
| test positives / rows | {' | '.join(f"{r0[h]['test']['positives']} / {r0[h]['test']['n']}" for h in horizons)} |
| test prevalence (= random PR-AUC) | {' | '.join(f"{prevalence[h]:.3f}" for h in horizons)} |
| validation positives / rows | {' | '.join(f"{r0[h]['val']['positives']} / {r0[h]['val']['n']}" for h in horizons)} |

## Model
For target week t with window W:
1. A **shared HGT encoder** (Phase 4 architecture: type-specific linear encoders, {enc['layers']} x HGTConv, hidden
   {enc['hidden']}, {enc['heads']} heads) is applied to each snapshot t-W+1..t separately, with the same weights, giving one
   supplier embedding per week. Message passing stays inside one week's graph.
2. Each week's embedding is concatenated with the supplier's own normalised features for that week (a skip
   connection that keeps raw temporal signals such as lead time, fill rate and weeks since last disruption).
3. A **GRU** reads the W weekly vectors oldest-first; its final hidden state summarises the recent trajectory.
   GRU rather than LSTM or attention: sequences are short (4-8 steps) and data is small, so fewer parameters
   means less overfitting.
4. An MLP head outputs **one logit per horizon** (multi-task: horizons share the representation).

Encoder and GRU are **trained jointly, end to end** (the encoder is not pre-trained or frozen), so the HGT learns
embeddings that are useful for the sequence model.

### Variants (ablations)
| variant | what it is | parameters |
|---|---|---|
{var_rows}

## Training
* Target weeks: train {c0['train_weeks'][0]}-{c0['train_weeks'][1]} (from week {ck['min_target_week']}, so even the 8-week window has full history;
  **every variant uses the same target weeks**), validation {weeks['val'][0]}-{weeks['val'][-1]}, test {weeks['test'][0]}-{weeks['test'][-1]}.
* One step = one target week (all suppliers). Loss = BCE over all known (supplier, horizon) labels, with
  `pos_weight` per horizon from training labels only ({', '.join(f'h={h}: {w:.2f}' for h, w in zip(horizons, c0['pos_weight']))}).
* AdamW (lr {prm['lr']}, weight decay {prm['weight_decay']}), gradient clipping 1.0, up to {prm['max_epochs']} epochs, early stopping on
  validation PR-AUC at h = {H} (patience {prm['patience']}), best weights restored.
* Encoder size fixed to the Phase 4 selection (no new search): HGT-only and HGT+GRU get the same encoder, and
  the small validation set is not reused for more tuning.
* Decision threshold per horizon = max F1 on validation, stored in the checkpoint.
* Seeds {sorted({r['seed'] for r in results})}; results are mean +/- std over seeds.

## Leakage controls (tested in `tests/test_temporal.py`)
1. The window for week t is snapshots t-W+1..t: changing week t+1 or week t-W leaves the prediction unchanged;
   changing week t-1 changes it.
2. Windows that are not consecutive, chronological and fully inside the data are refused.
3. Horizons are limited to h <= {H}, so the existing purge gaps keep every label window inside its split.
4. Corrupting all test-week features and labels leaves the trained weights bit-identical.
5. `pos_weight`, early stopping and thresholds use train / validation only.
6. Training and inference are separate modules: `inference.py` imports no training code (tested).

## Results - test PR-AUC by horizon (mean +/- std over seeds; brackets: lift over random)
| variant | {hh} |
{sep}
{hz_rows}

### Test ROC-AUC by horizon
| variant | {hh} |
{sep}
{roc_rows}

### Test F1 at the validation threshold (mean over seeds)
| variant | {hh} |
{sep}
{f1_rows}

![PR-AUC by horizon](figures/temporal_pr_auc_by_horizon.png)

## HGT-only vs HGT+GRU (paired by seed: test PR-AUC of HGT+GRU minus HGT-only)
| horizon | per-seed differences | mean +/- std | seeds where GRU better |
|---|---|---|---|
{pair_rows}

## Comparison with Phases 3-4 at h = {H} (same test rows)
| run | test PR-AUC |
|---|---|
{chr(10).join(ref_rows)}

Phase 5 variants train from week {ck['min_target_week']} and on three horizons at once, so `hgt_only` is not numerically
identical to the Phase 4 HGT.

## Per-run details
| variant | seed | best / run epochs | val PR-AUC (h={H}) | {' | '.join(f'test PR-AUC h={h} [95% CI]' for h in horizons)} |
|---|---|---|---|{'---|' * len(horizons)}
{seed_rows}

## Validation PR-AUC (used for early stopping, therefore optimistic)
| variant | {hh} |
{sep}
{val_rows}

![Training curves](figures/temporal_training.png)

## Caveats
* Synthetic data: results show how methods behave on a known simulator, not real-world performance.
* Small evaluation sets: at h = {horizons[0]} the test set has only {r0[horizons[0]]['test']['positives']} positives. Differences inside the
  intervals or within one seed-std are not meaningful.
* Prevalence grows with h, so raw PR-AUC is not comparable across horizons; compare lift, or variants within a horizon.
* Bootstrap resamples rows; rows of the same week are correlated, so intervals are somewhat optimistic.
* Three seeds give a rough spread only.

## Reproduce
```
uv run python scripts/train.py --models temporal     # -> artifacts/temporal/<variant>/seed_<s>/
uv run python scripts/evaluate_temporal.py           # -> this report
uv run python scripts/predict.py --week 48           # inference only: risk table for one week
```
"""
(Path(a.reports) / "temporal_report.md").write_text(report, encoding="utf-8")
print(f"test PR-AUC by horizon (mean +/- std over {len({r['seed'] for r in results})} seeds); random = "
      + ", ".join(f"h{h} {prevalence[h]:.3f}" for h in horizons))
for v in variants:
    print(f"  {v:<15} " + "  ".join(f"h{h} {ms(summary[v][h]['test']['pr_auc'])}" for h in horizons))
for h, d in paired.items():
    print(f"  hgt_gru - hgt_only h{h}: {d['mean']:+.3f} +/- {d['std']:.3f} (GRU better in {d['gru_better']}/{len(d['seeds'])} seeds)")
print(f"report -> {a.reports}/temporal_report.md")
