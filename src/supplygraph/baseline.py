"""Phase 3 baselines: Logistic Regression and XGBoost on one row per (supplier, week).

Inputs are the supplier's own node features from the Phase 2 snapshots (already leakage-checked and
z-scored on train weeks), optionally plus static NetworkX structure features ("tabular+graph").
These models see no neighbours' features: they are the reference the GNNs must beat.

Imbalance: class weights / scale_pos_weight are computed from TRAINING labels only.
Selection: hyperparameters by validation PR-AUC; decision threshold = best F1 on validation.
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from xgboost import XGBClassifier

MODELS = ("logreg", "xgboost")
FEATURE_SETS = ("tabular", "tabular+graph")
GRAPH_COLS = ["out_degree", "downstream_customers", "log_demand_exposure", "n_alternatives"]
GRIDS = {
    "logreg": [{"C": c} for c in (0.0003, 0.001, 0.003, 0.01, 0.1, 1.0)],
    "xgboost": [{"max_depth": d, "learning_rate": lr, "min_child_weight": mcw}
                for d in (2, 3, 4) for lr in (0.02, 0.1) for mcw in (1, 10)],
}


def graph_features(analytics: pd.DataFrame, supplier_ids: list[str]) -> tuple[np.ndarray, dict]:
    """Static structural features per supplier, z-scored. The network does not change over time, so
    these hold the same values in every week and carry no future information."""
    a = analytics[analytics["node_type"] == "supplier"].set_index("node_id").reindex(supplier_ids)
    if a["out_degree"].isna().any():
        raise ValueError("graph analytics missing some suppliers: rerun scripts/build_graph.py")
    a["log_demand_exposure"] = np.log1p(a["demand_exposure_units"])
    f = a[GRAPH_COLS].astype(float)
    mu, sd = f.mean(), f.std(ddof=0).replace(0, 1.0)
    return ((f - mu) / sd).to_numpy(np.float32), {"columns": GRAPH_COLS, "mean": mu.tolist(), "std": sd.tolist()}


def make_xy(snaps, split: str, extra: np.ndarray | None = None):
    """Rows for one split: supplier-weeks whose label is known. Returns X, y, keys [(week, supplier_id)]."""
    X, y, keys = [], [], []
    for g in snaps:
        if g.split != split:
            continue
        m = g["supplier"].label_mask.numpy()
        x = g["supplier"].x.numpy()
        if extra is not None:
            x = np.hstack([x, extra])
        X.append(x[m])
        y.append(g["supplier"].y.numpy()[m])
        keys += [(g.week, s) for s, keep in zip(g["supplier"].node_id, m) if keep]
    if not X:
        raise ValueError(f"no snapshots tagged {split!r}")
    return np.vstack(X), np.concatenate(y).astype(int), keys


def dataset(snaps, meta: dict, analytics: pd.DataFrame, feature_set: str, split: str):
    """X, y, keys, feature_names, graph_scaler for a feature set and split."""
    if feature_set not in FEATURE_SETS:
        raise ValueError(f"feature_set must be one of {FEATURE_SETS}")
    names, extra, gscaler = list(meta["feature_names"]["supplier"]), None, None
    if feature_set == "tabular+graph":
        extra, gscaler = graph_features(analytics, meta["node_ids"]["supplier"])
        names += GRAPH_COLS
    X, y, keys = make_xy(snaps, split, extra)
    return X, y, keys, names, gscaler


def class_weights(y_train: np.ndarray) -> tuple[dict, float]:
    """Balanced weights n / (2 * count) and XGBoost's scale_pos_weight = negatives / positives."""
    n, pos = len(y_train), int(y_train.sum())
    if pos == 0 or pos == n:
        raise ValueError("training labels contain a single class")
    return {0: n / (2 * (n - pos)), 1: n / (2 * pos)}, (n - pos) / pos


def make_model(name: str, params: dict, y_train: np.ndarray, seed: int):
    w, spw = class_weights(y_train)
    if name == "logreg":
        # grid is kept in C (the familiar scale); sklearn >= 1.10 takes alpha = 1/C, same model
        return LogisticRegression(alpha=1 / params["C"], class_weight=w, max_iter=5000, random_state=seed)
    if name == "xgboost":
        # n_jobs=1 + exact seed keeps results bit-identical between runs
        return XGBClassifier(n_estimators=500, early_stopping_rounds=30, eval_metric="aucpr", scale_pos_weight=spw,
                             tree_method="hist", n_jobs=1, random_state=seed, **params)
    raise ValueError(f"model must be one of {MODELS}")


def fit(name: str, X_tr, y_tr, X_va, y_va, seed: int = 0):
    """Grid search scored by validation PR-AUC. Returns (best model, best params, search log)."""
    best, log = None, []
    for params in GRIDS[name]:
        m = make_model(name, params, y_tr, seed)
        if name == "xgboost":
            m.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
            params = {**params, "n_estimators": int(m.best_iteration) + 1}
        else:
            m.fit(X_tr, y_tr)
        ap = float(average_precision_score(y_va, predict(m, X_va)))
        log.append({**params, "val_pr_auc": ap})
        if best is None or ap > best[0]:
            best = (ap, m, params)
    return best[1], best[2], log


def predict(model, X: np.ndarray) -> np.ndarray:
    return model.predict_proba(X)[:, 1]


def save_run(run_dir: str | Path, model, name: str, prep: dict) -> Path:
    run = Path(run_dir)
    run.mkdir(parents=True, exist_ok=True)
    if name == "xgboost":
        model.save_model(run / "model.json")
    else:
        joblib.dump(model, run / "model.joblib")
    (run / "preprocessing.json").write_text(json.dumps(prep, indent=2))
    return run


def load_run(run_dir: str | Path):
    run = Path(run_dir)
    prep = json.loads((run / "preprocessing.json").read_text())
    if prep["model"] == "xgboost":
        model = XGBClassifier()
        model.load_model(run / "model.json")
    else:
        model = joblib.load(run / "model.joblib")   # only load artifacts this project wrote
    return model, prep
