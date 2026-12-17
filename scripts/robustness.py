"""Robustness study (note.md items 1, 3, 4, 7-11, 16-19).

Reads the main data and artifacts and never changes them; the only file it adds outside artifacts/robustness/ is
calibration.json beside the API model. The pre-registered main results stay the headline. Everything here is
reported alongside them in reports/robustness_report.md, so no model is (re)chosen by looking at test results.

Sections (each cached in artifacts/robustness/<name>.json; --force recomputes):
  baselines_rolling  rolling-origin model selection for the baselines (3 validation windows instead of 1)
  temporal_rolling   the same for the temporal variants, plus two regularised variants (item 18)
  region_ablation    baselines and HGT+GRU without the region one-hot features (item 11)
  block_bootstrap    test PR-AUC intervals resampling whole weeks instead of rows (item 8)
  calibration        Platt scaling of the API model on validation weeks; Brier/ECE on test (items 10, 17)
  low_stock          share of supplier outages that reach customers, default vs low safety stock (items 4, 19)
  scenarios          (not cached) summary of scripts/run_scenario.sh runs: strong signal, other data seeds (1, 3, 9)

  uv run python scripts/robustness.py          # ~20 min on CPU the first time, seconds afterwards
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as AP

from supplygraph.baseline import FEATURE_SETS, GRIDS, MODELS, dataset, fit, make_model, predict
from supplygraph.generator import load_config
from supplygraph.graph import build, load_processed
from supplygraph.inference import load_model
from supplygraph.metrics import bootstrap_ci
from supplygraph.simulation import load_network, simulate
from supplygraph.temporal import horizon_labels, target_weeks
from supplygraph.train_temporal import train_temporal, val_scores

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--raw", default="data/raw")
p.add_argument("--processed", default="data/processed")
p.add_argument("--config", default="configs/default.toml")
p.add_argument("--artifacts", default="artifacts")
p.add_argument("--analytics", default="reports/graph_analytics.csv")
p.add_argument("--low-stock-raw", default="data/scenarios/low_stock/raw")
p.add_argument("--reports", default="reports")
p.add_argument("--force", action="store_true", help="recompute cached sections")
args = p.parse_args()

cfg = load_config(args.config)
art = Path(args.artifacts)
out = art / "robustness"
out.mkdir(parents=True, exist_ok=True)
analytics = pd.read_csv(args.analytics)
tc = cfg["temporal"]
H, MINW, SEEDS = tc["horizons"], tc["min_target_week"], tc["seeds"]
K, HL = len(H) - 1, str(H[-1])                       # selection and reporting at the longest horizon
OPT = {k: tc[k] for k in ("lr", "weight_decay", "max_epochs", "patience")}
ENC, VARIANTS = dict(tc["encoder"]), dict(tc["variants"])
REG = {"hgt_gru_dropout05": (VARIANTS["hgt_gru"], {**ENC, "dropout": 0.5}),     # item 18: regularised variants
       "hgt_gru_hidden16": (VARIANTS["hgt_gru"], {**ENC, "hidden": 16})}
# Rolling origin: three validation windows, each purged like the main split. C is the main split itself.
FOLDS = {"A": {"train_weeks": [0, 18], "val_weeks": [21, 26], "test_weeks": [29, 34]},
         "B": {"train_weeks": [0, 24], "val_weeks": [27, 32], "test_weeks": [35, 40]},
         "C": cfg["split"]}

_folds: dict = {}


def fold(name: str):
    """Snapshots scaled with that fold's own training weeks (no leakage of later feature statistics)."""
    if name not in _folds:
        s, m = load_processed(args.processed) if name == "C" else build(args.raw, FOLDS[name])
        _folds[name] = (s, m, *horizon_labels(args.raw, m, H))
    return _folds[name]


def cached(name: str, fn):
    f = out / f"{name}.json"
    if f.exists() and not args.force:
        return json.loads(f.read_text())
    print(f"[{name}] computing ...", flush=True)
    r = fn()
    f.write_text(json.dumps(r, indent=2))
    return r


def fit_one(name, params, Xtr, ytr, Xva, yva):
    m = make_model(name, params, ytr, seed=0)
    if name == "xgboost":
        m.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)   # early stopping on that fold's validation weeks
    else:
        m.fit(Xtr, ytr)
    return m


def baselines_rolling():
    main = {r["run"]: r["test"]["pr_auc"] for r in json.loads((art / "metrics" / "metrics.json").read_text())["runs"]}
    res = {}
    for fs in FEATURE_SETS:
        data = {f: {sp: dataset(*fold(f)[:2], analytics, fs, sp)[:2] for sp in ("train", "val", "test")} for f in FOLDS}
        for name in MODELS:
            grid = []
            for params in GRIDS[name]:
                aps = {f: float(AP(data[f]["val"][1], predict(fit_one(name, params, *data[f]["train"], *data[f]["val"]),
                                                              data[f]["val"][0]))) for f in FOLDS}
                grid.append({"params": params, "val_pr_auc": aps, "mean": float(np.mean(list(aps.values())))})

            def test_ap(params):
                c = data["C"]
                return float(AP(c["test"][1], predict(fit_one(name, params, *c["train"], *c["val"]), c["test"][0])))

            single, rolling = max(grid, key=lambda g: g["val_pr_auc"]["C"]), max(grid, key=lambda g: g["mean"])
            run = f"{name}__{fs}"
            res[run] = {"grid": grid,
                        "single_window": {"params": single["params"], "test_pr_auc": test_ap(single["params"])},
                        "rolling_origin": {"params": rolling["params"], "test_pr_auc": test_ap(rolling["params"])}}
            # self-check: the single-window choice must reproduce the main pipeline's reported test number
            assert abs(res[run]["single_window"]["test_pr_auc"] - main[run]) < 1e-6, run
    return res


def temporal_rolling():
    tm = json.loads((art / "metrics" / "temporal_metrics.json").read_text())
    res = {}
    for v, (var, enc) in {**{v: (c, ENC) for v, c in VARIANTS.items()}, **REG}.items():
        val, tests = {}, []
        for f in ("A", "B"):
            s, _, Y, M = fold(f)
            val[f] = train_temporal(s, Y, M, H, enc, var, OPT, seed=0, min_week=MINW)[2]["val_pr_auc"]
        if v in VARIANTS:                  # main split: reuse the trained main run (same code, same seed)
            val["C"] = torch.load(art / "temporal" / v / "seed_0" / "model.pt", weights_only=True)["info"]["val_pr_auc"]
            test = tm["mean_std"][v][HL]["test"]["pr_auc"]
        else:
            s, _, Y, M = fold("C")
            for seed in SEEDS:
                model, _, info = train_temporal(s, Y, M, H, enc, var, OPT, seed=seed, min_week=MINW)
                val.setdefault("C", info["val_pr_auc"])
                tests.append(float(AP(*val_scores(model, s, Y, M, target_weeks(s, "test", MINW), K))))
            test = [float(np.mean(tests)), float(np.std(tests))]
        res[v] = {"val_pr_auc": val, "mean": float(np.mean(list(val.values()))), "test_pr_auc_mean_std": test}
    return res


def region_ablation():
    s, m, Y, M = fold("C")
    names = list(m["feature_names"]["supplier"])
    reg = [i for i, n in enumerate(names) if n.startswith("region_")]
    keep = [i for i in range(len(names)) if i not in reg]
    res = {"region_columns": [names[i] for i in reg]}
    d = {sp: dataset(s, m, analytics, "tabular", sp)[:2] for sp in ("train", "val", "test")}
    for name in MODELS:
        res[name] = {}
        for label, cols in (("with_region", list(range(len(names)))), ("without_region", keep)):
            model, _, log = fit(name, d["train"][0][:, cols], d["train"][1], d["val"][0][:, cols], d["val"][1])
            res[name][label] = {"val_pr_auc": max(x["val_pr_auc"] for x in log),
                                "test_pr_auc": float(AP(d["test"][1], predict(model, d["test"][0][:, cols])))}
    s0 = []
    for g in s:                            # z-scored one-hot -> 0 = the training mean: region information removed
        g2 = g.clone()
        g2["supplier"].x[:, reg] = 0.0
        s0.append(g2)
    vals, tests = [], []
    for seed in SEEDS:
        model, _, info = train_temporal(s0, Y, M, H, ENC, VARIANTS["hgt_gru"], OPT, seed=seed, min_week=MINW)
        vals.append(info["val_pr_auc"])
        tests.append(float(AP(*val_scores(model, s0, Y, M, target_weeks(s0, "test", MINW), K))))
    tm = json.loads((art / "metrics" / "temporal_metrics.json").read_text())["mean_std"]["hgt_gru"][HL]
    res["hgt_gru"] = {"with_region": {"val_pr_auc": tm["val"]["pr_auc"][0], "test_pr_auc": tm["test"]["pr_auc"]},
                      "without_region": {"val_pr_auc": float(np.mean(vals)), "test_pr_auc": [float(np.mean(tests)), float(np.std(tests))]}}
    return res


def block_bootstrap():
    rows = []

    def entry(run, d):
        y, pr, w = d["y_true"].to_numpy(), d["p"].to_numpy(), d["week"].to_numpy()
        return {"run": run, "n_weeks": int(len(np.unique(w))), "pr_auc": float(AP(y, pr)),
                "rows_ci": bootstrap_ci(y, pr)["pr_auc"], "weeks_ci": bootstrap_ci(y, pr, groups=w)["pr_auc"]}
    for run, d in pd.read_csv(art / "metrics" / "test_predictions.csv").groupby("run"):
        rows.append(entry(run, d))
    t = pd.read_csv(art / "metrics" / "temporal_test_predictions.csv")
    for v, d in t[(t["seed"] == 0) & (t["horizon"] == H[-1])].groupby("variant"):
        rows.append(entry(f"{v} (seed 0)", d))
    return rows


def ece(y, p, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1)
    return float(sum(abs(p[idx == b].mean() - y[idx == b].mean()) * (idx == b).mean() for b in range(bins) if (idx == b).any()))


def calibration():
    s, _, Y, M = fold("C")
    model, _ = load_model(art / "temporal" / "hgt_gru" / "seed_0" / "model.pt")
    vw, tw = target_weeks(s, "val", MINW), target_weeks(s, "test", MINW)
    logit = lambda x: np.log(np.clip(x, 1e-6, 1 - 1e-6) / (1 - np.clip(x, 1e-6, 1 - 1e-6)))
    res = {"model": "hgt_gru seed 0", "method": "platt", "fitted_on_weeks": [vw[0], vw[-1]], "horizons": H,
           "a": [], "b": [], "test": {}}
    for k, h in enumerate(H):
        yv, pv = val_scores(model, s, Y, M, vw, k)
        yt, pt = val_scores(model, s, Y, M, tw, k)
        lr = LogisticRegression(alpha=1e-6, max_iter=1000).fit(logit(pv)[:, None], yv)   # Platt scaling on validation only
        a, b = float(lr.coef_[0, 0]), float(lr.intercept_[0])
        pc = 1 / (1 + np.exp(-(a * logit(pt) + b)))
        res["a"].append(a)
        res["b"].append(b)
        res["test"][str(h)] = {"prevalence": float(yt.mean()), "mean_p_raw": float(pt.mean()), "mean_p_calibrated": float(pc.mean()),
                               "brier_raw": float(np.mean((pt - yt) ** 2)), "brier_calibrated": float(np.mean((pc - yt) ** 2)),
                               "ece_raw": ece(yt, pt), "ece_calibrated": ece(yt, pc),
                               "pr_auc_raw": float(AP(yt, pt)), "pr_auc_calibrated": float(AP(yt, pc))}
    return res


def low_stock():
    res = {}
    for label, raw in (("default", args.raw), ("low_stock", args.low_stock_raw)):
        if not Path(raw).exists():
            continue
        net = load_network(raw)
        week = int(net["inventory_snapshots"]["week"].max())
        fac = cust = 0
        sups = net["suppliers"]["supplier_id"].tolist()
        for sid in sups:                   # 4-week complete outage of each supplier, default 56-day horizon
            sm = simulate(net, sid, week, 1.0, 28, cfg["simulation"])["summary"]
            fac += sm["impact_facility_unserved_units_reachable"] > 1e-6
            cust += sm["impact_customer_unmet_units"] > 1e-6
        res[label] = {"week": week, "suppliers": len(sups), "outage_days": 28, "horizon_days": cfg["simulation"]["horizon_days"],
                      "suppliers_causing_facility_shortfall": int(fac), "suppliers_causing_customer_loss": int(cust)}
    return res


def scenarios():
    rows = {}
    for name, d in [("main (seed 42)", art / "metrics"), *[(x.parent.name, x) for x in sorted((art / "scenarios").glob("*/metrics"))]]:
        if not (d / "temporal_metrics.json").exists():
            continue
        m = json.loads((d / "metrics.json").read_text())
        t = json.loads((d / "temporal_metrics.json").read_text())
        rows[name] = {"prevalence": t["prevalence"][HL],
                      **{r["run"]: r["test"]["pr_auc"] for r in m["runs"] if r["feature_set"] == "tabular"},
                      **{v: t["mean_std"][v][HL]["test"]["pr_auc"][0] for v in ("hgt_only", "hgt_gru", "gru_no_graph")}}
    return rows


R = {n: cached(n, f) for n, f in [("baselines_rolling", baselines_rolling), ("temporal_rolling", temporal_rolling),
                                  ("region_ablation", region_ablation), ("block_bootstrap", block_bootstrap),
                                  ("calibration", calibration), ("low_stock", low_stock)]}
R["scenarios"] = scenarios()

cal = R["calibration"]
(art / "temporal" / "hgt_gru" / "seed_0" / "calibration.json").write_text(json.dumps(
    {"method": "platt", "fitted_on_weeks": cal["fitted_on_weeks"], "horizons": cal["horizons"], "a": cal["a"], "b": cal["b"],
     "meaning": "calibrated = sigmoid(a * logit(raw) + b), fitted on validation weeks only; ranks and alert flags unchanged"}, indent=2))

# ---------------------------------------------------------------------------------------------------- report
f3 = lambda x: f"{x:.3f}"
ms = lambda x: f"{x[0]:.3f} ± {x[1]:.3f}"
L = ["# Robustness report", "",
     "Generated by `scripts/robustness.py`. Synthetic data only. The headline results in `experiment_report.md` and",
     "`temporal_report.md` were fixed before this study and are **not** replaced by anything below: these are extra",
     "checks of how stable those results are. Test PR-AUC at the longest horizon (3 weeks) unless stated.", ""]

L += ["## 1. Rolling-origin model selection (note items 7, 16)", "",
      "Validation windows: A = weeks 21-26 (train 0-18), B = 27-32 (train 0-24), C = 35-40 (train 0-32, the main split).",
      "Single-window = the main pipeline's choice (window C only). Rolling-origin = best mean over A, B, C.", "",
      "### Baselines", "", "| Run | Single-window choice | Test PR-AUC | Rolling-origin choice | Test PR-AUC |", "|---|---|---|---|---|"]
for run, r in R["baselines_rolling"].items():
    L.append(f"| {run} | `{json.dumps(r['single_window']['params'])}` | {f3(r['single_window']['test_pr_auc'])} | "
             f"`{json.dumps(r['rolling_origin']['params'])}` | {f3(r['rolling_origin']['test_pr_auc'])} |")
tr = R["temporal_rolling"]
by_c, by_mean = max(tr, key=lambda v: tr[v]["val_pr_auc"]["C"]), max(tr, key=lambda v: tr[v]["mean"])
L += ["", "### Temporal variants (seed 0 for selection, test = mean ± std over 3 seeds)", "",
      "| Variant | Val A | Val B | Val C | Mean | Test PR-AUC |", "|---|---|---|---|---|---|"]
for v, r in sorted(tr.items(), key=lambda kv: -kv[1]["mean"]):
    L.append(f"| {v} | {f3(r['val_pr_auc']['A'])} | {f3(r['val_pr_auc']['B'])} | {f3(r['val_pr_auc']['C'])} | "
             f"{f3(r['mean'])} | {ms(r['test_pr_auc_mean_std'])} |")
L += ["", f"Single-window validation would pick **{by_c}**; rolling-origin picks **{by_mean}**.", ""]

ra = R["region_ablation"]
L += ["## 2. Region ablation (note item 11)", "", f"Removed: {', '.join(ra['region_columns'])}.", "",
      "| Model | Val PR-AUC with | Val without | Test PR-AUC with | Test without |", "|---|---|---|---|---|"]
for name in (*MODELS, "hgt_gru"):
    w, o = ra[name]["with_region"], ra[name]["without_region"]
    fmt = lambda x: ms(x) if isinstance(x, list) else f3(x)
    L.append(f"| {name} | {f3(w['val_pr_auc'])} | {f3(o['val_pr_auc'])} | {fmt(w['test_pr_auc'])} | {fmt(o['test_pr_auc'])} |")

L += ["", "## 3. Week-block bootstrap (note item 8)", "",
      "Rows of the same week are correlated, so resampling whole test weeks is the safer method in principle. "
      "With only 6 test weeks it is coarse: here the week intervals are not wider than the row intervals, so "
      "neither should be read as precise. Both say the same thing: model differences of 0.01-0.03 are inside the noise.", "",
      "| Run | Test PR-AUC | 95% CI, rows | 95% CI, weeks |", "|---|---|---|---|"]
for r in R["block_bootstrap"]:
    L.append(f"| {r['run']} | {f3(r['pr_auc'])} | [{f3(r['rows_ci'][0])}, {f3(r['rows_ci'][1])}] | "
             f"[{f3(r['weeks_ci'][0])}, {f3(r['weeks_ci'][1])}] |")

L += ["", "## 4. Calibration of the dashboard model (note items 10, 17)", "",
      f"Platt scaling of {cal['model']}, fitted on validation weeks {cal['fitted_on_weeks'][0]}-{cal['fitted_on_weeks'][1]} only, "
      "applied to test. Monotonic, so rankings, PR-AUC and alert flags do not change.", "",
      "| Horizon | Test positive rate | Mean p raw | Mean p calibrated | Brier raw | Brier calibrated | ECE raw | ECE calibrated |",
      "|---|---|---|---|---|---|---|---|"]
for h, r in cal["test"].items():
    L.append(f"| ≤ {h} wk | {f3(r['prevalence'])} | {f3(r['mean_p_raw'])} | {f3(r['mean_p_calibrated'])} | {f3(r['brier_raw'])} | "
             f"{f3(r['brier_calibrated'])} | {f3(r['ece_raw'])} | {f3(r['ece_calibrated'])} |")

ls = R["low_stock"]
L += ["", "## 5. Low safety stock (note items 4, 19)", "",
      "Every supplier in turn loses all capacity for 28 days at the last week; 56-day horizon; deterministic simulation.", "",
      "| Data | Suppliers whose outage causes a facility shortfall | ... causes customer loss |", "|---|---|---|"]
for label, r in ls.items():
    L.append(f"| {label} | {r['suppliers_causing_facility_shortfall']} of {r['suppliers']} | {r['suppliers_causing_customer_loss']} of {r['suppliers']} |")

sc = R["scenarios"]
cols = ["logreg__tabular", "xgboost__tabular", "hgt_only", "hgt_gru", "gru_no_graph"]
L += ["", "## 6. Other datasets (note items 1, 3, 9)", "",
      "Same pipeline (`scripts/run_scenario.sh`), different data. strong_signal = precursor_strength 2.0; seed_N = same",
      "config, another random seed. Temporal models: mean of 3 seeds.", "",
      "| Dataset | Random (positive rate) | " + " | ".join(cols) + " |", "|---|---|" + "---|" * len(cols)]
for name, r in sc.items():
    L.append(f"| {name} | {f3(r['prevalence'])} | " + " | ".join(f3(r[c]) if c in r else "—" for c in cols) + " |")
L.append("")
(Path(args.reports) / "robustness_report.md").write_text("\n".join(L), encoding="utf-8")
print("wrote", Path(args.reports) / "robustness_report.md")
