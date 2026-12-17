"""Phase 3 tests: baseline datasets, leakage guards, imbalance handling, reproducibility and metrics."""
import numpy as np
import pytest

from supplygraph.analytics import node_metrics
from supplygraph.baseline import class_weights, dataset, fit, graph_features, load_run, predict, save_run
from supplygraph.graph import build
from supplygraph.metrics import best_f1_threshold, bootstrap_ci, classification_metrics


@pytest.fixture(scope="module")
def graph(small_cfg, small_raw, small_data):
    snaps, meta = build(small_raw, small_cfg["split"])
    return snaps, meta, node_metrics(small_data["edges.csv"], small_data["customers.csv"])


def test_rows_come_only_from_their_split(graph):
    snaps, meta, an = graph
    for split in ("train", "val", "test"):
        X, y, keys, names, _ = dataset(snaps, meta, an, "tabular+graph", split)
        lo, hi = meta["split"][split]
        assert all(lo <= w <= hi for w, _ in keys)
        assert len(X) == len(y) == len(keys) == sum(int(g["supplier"].label_mask.sum()) for g in snaps if g.split == split)
        assert X.shape[1] == len(names)


def test_train_and_val_data_ignore_test_period(graph):
    """Corrupting every test-week feature and label must not change what training sees."""
    snaps, meta, an = graph
    before = [dataset(snaps, meta, an, "tabular", s)[:2] for s in ("train", "val")]
    corrupted = [g.clone() for g in snaps]
    for g in corrupted:
        if g.split == "test":
            g["supplier"].x[:] = 99.0
            g["supplier"].y = 1 - g["supplier"].y
    after = [dataset(corrupted, meta, an, "tabular", s)[:2] for s in ("train", "val")]
    for (xb, yb), (xa, ya) in zip(before, after):
        assert np.array_equal(xb, xa) and np.array_equal(yb, ya)


def test_class_weights_from_training_labels():
    y = np.array([0] * 90 + [1] * 10)
    w, spw = class_weights(y)
    assert w[0] == pytest.approx(100 / 180) and w[1] == pytest.approx(100 / 20) and spw == pytest.approx(9.0)
    with pytest.raises(ValueError):
        class_weights(np.zeros(5))


def test_graph_features_static_and_checked(graph):
    snaps, meta, an = graph
    gx, sc = graph_features(an, meta["node_ids"]["supplier"])
    assert gx.shape == (len(meta["node_ids"]["supplier"]), 4) and np.allclose(gx.mean(0), 0, atol=1e-5)
    with pytest.raises(ValueError, match="missing some suppliers"):
        graph_features(an[an["node_id"] != meta["node_ids"]["supplier"][0]], meta["node_ids"]["supplier"])


@pytest.mark.parametrize("name", ["logreg", "xgboost"])
def test_fit_is_reproducible_and_roundtrips(graph, name, tmp_path):
    snaps, meta, an = graph
    X_tr, y_tr, *_ = dataset(snaps, meta, an, "tabular", "train")
    X_va, y_va, *_ = dataset(snaps, meta, an, "tabular", "val")
    m1, params, log = fit(name, X_tr, y_tr, X_va, y_va, seed=0)
    m2, *_ = fit(name, X_tr, y_tr, X_va, y_va, seed=0)
    assert np.array_equal(predict(m1, X_va), predict(m2, X_va))
    save_run(tmp_path, m1, name, {"model": name, "params": params})
    m3, prep = load_run(tmp_path)
    assert np.allclose(predict(m1, X_va), predict(m3, X_va), atol=1e-6) and prep["params"] == params
    assert {k for k in log[0]} >= {"val_pr_auc"}


def test_classification_metrics_on_toy_example():
    y = np.array([1, 1, 0, 0, 0, 1])
    p = np.array([0.9, 0.4, 0.6, 0.1, 0.2, 0.8])
    m = classification_metrics(y, p, threshold=0.5)
    assert m["confusion_matrix"] == {"tn": 2, "fp": 1, "fn": 1, "tp": 2}
    assert m["precision"] == pytest.approx(2 / 3) and m["recall"] == pytest.approx(2 / 3) and m["f1"] == pytest.approx(2 / 3)
    assert 0 < m["pr_auc"] <= 1 and m["roc_auc"] == pytest.approx(8 / 9)
    assert best_f1_threshold(y, p) == pytest.approx(0.4)   # predicting all three positives: F1 = 0.857


def test_bootstrap_interval_contains_point_estimate():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 300)
    p = np.clip(y * 0.3 + rng.random(300) * 0.7, 0, 1)
    ci = bootstrap_ci(y, p, n_boot=300)
    m = classification_metrics(y, p, 0.5)
    assert ci["pr_auc"][0] <= m["pr_auc"] <= ci["pr_auc"][1] and ci["roc_auc"][0] <= m["roc_auc"] <= ci["roc_auc"][1]


def test_week_block_bootstrap():
    rng = np.random.default_rng(2)
    y = rng.integers(0, 2, 240)
    p = np.clip(y * 0.3 + rng.random(240) * 0.7, 0, 1)
    # one row per block == the row bootstrap, draw for draw
    assert bootstrap_ci(y, p, n_boot=200, groups=np.arange(240)) == bootstrap_ci(y, p, n_boot=200)
    weeks = np.repeat(np.arange(6), 40)
    ci = bootstrap_ci(y, p, n_boot=300, groups=weeks)
    m = classification_metrics(y, p, 0.5)
    assert ci["pr_auc"][0] <= m["pr_auc"] <= ci["pr_auc"][1]
    with pytest.raises(ValueError):
        bootstrap_ci(y, p, groups=weeks[:-1])
