"""Phase 5 tests: horizon labels, temporal ordering / no leakage, training isolation, checkpoints, inference."""
import ast
from pathlib import Path

import numpy as np
import pytest
import torch

from supplygraph.graph import build
from supplygraph.hgt import predict_split, set_seed, train_hgt
from supplygraph.inference import load_model, predict_weeks, risk_table
from supplygraph.temporal import TemporalHGT, horizon_labels, target_weeks, window
from supplygraph.train_temporal import horizon_pos_weight, save_checkpoint, train_temporal

ENC = {"hidden": 16, "heads": 2, "layers": 1, "dropout": 0.1}
GRU = {"window": 3, "graph": True, "raw": True, "gru": True}
OPT = {"lr": 0.005, "weight_decay": 0.0, "max_epochs": 3, "patience": 2}
HORIZONS = [1, 2, 3]
MIN_WEEK = 3


@pytest.fixture(scope="module")
def graph(small_cfg, small_raw):
    snaps, meta = build(small_raw, small_cfg["split"])
    Y, M = horizon_labels(small_raw, meta, HORIZONS)
    return snaps, meta, Y, M


@pytest.fixture(scope="module")
def trained(graph):
    snaps, _, Y, M = graph
    return train_temporal(snaps, Y, M, HORIZONS, ENC, GRU, OPT, seed=0, min_week=MIN_WEEK)


def _model(snaps, variant=GRU):
    set_seed(0)
    m = TemporalHGT(snaps[0].metadata(), {t: snaps[0][t].x.shape[1] for t in snaps[0].node_types}, ENC, variant, 3)
    return m.eval()


def test_horizon_labels_match_snapshot_label_and_nest(graph):
    snaps, meta, Y, M = graph
    k = HORIZONS.index(meta["label_horizon_weeks"])
    for g in snaps:   # h = H is exactly the Phase 2 label, with the same known/unknown mask
        assert torch.equal(M[g.week, :, k], g["supplier"].label_mask)
        assert torch.equal(Y[g.week, :, k][M[g.week, :, k]], g["supplier"].y[g["supplier"].label_mask])
    both = M[..., 0] & M[..., 1] & M[..., 2]
    assert (Y[..., 0][both] <= Y[..., 1][both]).all() and (Y[..., 1][both] <= Y[..., 2][both]).all()
    with pytest.raises(ValueError):
        horizon_labels("unused", meta, [meta["label_horizon_weeks"] + 1])


def test_prediction_uses_only_the_window(graph):
    """Week t's output changes if week t-1 changes, but not if week t+1 or week t-W changes."""
    snaps, *_ = graph
    model, t = _model(snaps), 8
    base = predict_weeks(model, snaps, [t])
    for w, should_change in [(t + 1, False), (t - GRU["window"], False), (t - 1, True)]:
        s = [g.clone() for g in snaps]
        for typ in s[w].node_types:
            s[w][typ].x += 3.0
        assert (not np.allclose(predict_weeks(model, s, [t]), base)) == should_change, w


def test_window_guards(graph):
    snaps, *_ = graph
    model = _model(snaps)
    with pytest.raises(ValueError):
        window(snaps, 1, 3)                    # not enough history
    with pytest.raises(ValueError):
        model([snaps[4], snaps[3], snaps[5]])   # out of order
    with pytest.raises(ValueError):
        _model(snaps, {**GRU, "gru": False})    # window > 1 without a GRU
    with pytest.raises(ValueError):
        _model(snaps, {**GRU, "graph": False, "raw": False})


def test_pos_weight_per_horizon_from_training_weeks(graph):
    snaps, _, Y, M = graph
    weeks = target_weeks(snaps, "train", MIN_WEEK)
    pw = horizon_pos_weight(Y, M, weeks)
    for k in range(3):
        y = Y[weeks][..., k][M[weeks][..., k]]
        assert pw[k] == pytest.approx(float((y == 0).sum() / (y == 1).sum()))


def test_training_ignores_test_period_and_is_reproducible(graph, trained):
    snaps, _, Y, M = graph
    corrupted = [g.clone() for g in snaps]
    Y2 = Y.clone()
    for g in corrupted:
        if g.split == "test":
            for typ in g.node_types:
                g[typ].x[:] = 99.0
            Y2[g.week] = 1 - Y2[g.week]
    model2, hist2, _ = train_temporal(corrupted, Y2, M, HORIZONS, ENC, GRU, OPT, seed=0, min_week=MIN_WEEK)
    model1, hist1, _ = trained
    assert hist1 == hist2
    assert all(torch.equal(v, model2.state_dict()[k]) for k, v in model1.state_dict().items())


def test_hgt_only_variant_scores_the_phase4_test_rows(graph):
    """window 1, graph only, no GRU: same test rows and labels (h = H) as the Phase 4 HGT."""
    snaps, _, Y, M = graph
    model = _model(snaps, {"window": 1, "graph": True, "raw": False, "gru": False})
    weeks = [g.week for g in snaps if g.split == "test"]
    assert predict_weeks(model, snaps, weeks).shape == (len(weeks), snaps[0]["supplier"].num_nodes, 3)
    hgt_model, *_ = train_hgt(snaps, ENC, {**OPT, "max_epochs": 1}, seed=0)
    y4, _, keys4 = predict_split(hgt_model, snaps, "test")
    m = M[weeks][..., 2].numpy()
    keys5 = [(t, s) for i, t in enumerate(weeks) for s, keep in zip(snaps[t]["supplier"].node_id, m[i]) if keep]
    assert keys5 == keys4 and np.array_equal(Y[weeks][..., 2].numpy()[m].astype(int), y4)


def test_checkpoint_roundtrip_and_risk_table(graph, trained, tmp_path):
    snaps, *_ = graph
    model, _, info = trained
    path = save_checkpoint(tmp_path / "m.pt", model, snaps[0], ENC, GRU, HORIZONS, info["thresholds"],
                           {"info": info, "versions": {"torch": str(torch.__version__)}})
    loaded, ckpt = load_model(path)
    weeks = [g.week for g in snaps if g.split == "test"]
    assert np.array_equal(predict_weeks(model, snaps, weeks), predict_weeks(loaded, snaps, weeks))
    tab = risk_table(loaded, ckpt, snaps, weeks[0])
    assert len(tab) == snaps[0]["supplier"].num_nodes and tab["supplier_id"].is_unique
    assert list(tab.columns) == ["supplier_id", "week", "snapshot_date", "risk_h1", "flag_h1", "risk_h2", "flag_h2",
                                 "risk_h3", "flag_h3"]
    assert tab["risk_h3"].is_monotonic_decreasing
    with pytest.raises(ValueError):
        risk_table(loaded, ckpt, snaps, 0)   # week 0 has no 3-week history


def test_inference_module_does_not_import_training_code():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "src" / "supplygraph" / "inference.py").read_text())
    names = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    names |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any("train" in n or "sklearn" in n for n in names), names


def test_trace_reproduces_the_model_and_measures_neighbour_influence(graph, trained, tmp_path):
    from supplygraph.inference import trace_supplier
    snaps, *_ = graph
    model, _, info = trained
    path = save_checkpoint(tmp_path / "m.pt", model, snaps[0], ENC, GRU, HORIZONS, info["thresholds"],
                           {"model": "hgt_gru", "info": info, "versions": {"torch": str(torch.__version__)}})
    loaded, ckpt = load_model(path)
    week = MIN_WEEK + 2
    tab = risk_table(loaded, ckpt, snaps, week).set_index("supplier_id")
    sid = tab.index[0]
    t = trace_supplier(loaded, ckpt, snaps, week, sid)
    assert [s["week"] for s in t["steps"]] == list(range(week - GRU["window"] + 1, week + 1))   # chronological window
    assert all(len(s["memory"]) == ENC["hidden"] and len(s["input"]) == snaps[0]["supplier"].x.shape[1] for s in t["steps"])
    assert t["probability"] == pytest.approx({f"h{h}": float(tab.at[sid, f"risk_h{h}"]) for h in HORIZONS}, abs=1e-4)
    i = list(snaps[week]["supplier"].node_id).index(sid)
    into = sum(int((snaps[week][et].edge_index[1] == i).sum()) for et in snaps[week].edge_types if et[2] == "supplier")
    assert 0 < len(t["neighbours"]) <= into
    for n in t["neighbours"]:
        assert n["influence"] == pytest.approx(t["probability"]["h3"] - n["probability_without"], abs=2e-4)
    with pytest.raises(KeyError):
        trace_supplier(loaded, ckpt, snaps, week, "SUP_9999")
