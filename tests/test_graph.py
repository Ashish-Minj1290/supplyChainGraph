"""Phase 2 tests: HeteroData structure, leakage guards (split, scaler, labels) and graph analytics."""
import shutil

import numpy as np
import pandas as pd
import pytest
import torch

from supplygraph.analytics import dependency, node_metrics
from supplygraph.graph import ALT, NODE_TYPES, build, check_split, load_processed, save, validate_snapshots


@pytest.fixture(scope="module")
def built(small_cfg, small_raw):
    return build(small_raw, small_cfg["split"])


def _rebuild_with(small_raw, small_cfg, tmp_path, edit, file="supplier_snapshots.csv"):
    """Copy the raw folder, apply edit(df) to one CSV, rebuild."""
    raw = shutil.copytree(small_raw, tmp_path / "raw")
    df = pd.read_csv(raw / file)
    edit(df)
    df.to_csv(raw / file, index=False)
    return build(raw, small_cfg["split"])


def _failed(snaps, meta, raw):
    return [n for n, ok, _ in validate_snapshots(snaps, meta, raw) if not ok]


def test_graph_validation_passes(built, small_raw):
    assert _failed(*built, small_raw) == []


def test_save_load_roundtrip(built, small_raw, tmp_path):
    save(*built, tmp_path)
    snaps, meta = load_processed(tmp_path)
    assert _failed(snaps, meta, small_raw) == []
    assert torch.equal(snaps[3]["supplier"].x, built[0][3]["supplier"].x)


def test_validator_catches_swapped_node_rows(built, small_raw):
    snaps, meta = [g.clone() for g in built[0]], built[1]
    snaps[2]["supplier"].x[[0, 1]] = snaps[2]["supplier"].x[[1, 0]]   # rows no longer match node_id
    assert "supplier: ID->row mapping (financial_health_score round-trips to raw CSV)" in _failed(snaps, meta, small_raw)


def test_validator_catches_bad_edge_index(built, small_raw):
    snaps, meta = [g.clone() for g in built[0]], built[1]
    key = ("factory", "ships_to", "warehouse")
    snaps[0][key].edge_index[1, 0] = snaps[0]["warehouse"].num_nodes   # out of range
    assert f"ships_to: edge_index long [2, E], in range, same every week" in _failed(snaps, meta, small_raw)


def test_validator_catches_misaligned_edge_attr(built, small_raw):
    snaps, meta = [g.clone() for g in built[0]], built[1]
    key = ("supplier", "supplies", "factory")
    snaps[1][key].edge_attr = snaps[1][key].edge_attr.flip(0)
    failed = _failed(snaps, meta, small_raw)
    assert "supplies: edge_attr row i belongs to edge i (share round-trips)" in failed
    assert "rev_supplies: reverse of supplies with same edge_attr" in failed


def test_edge_features(small_data, built):
    snaps, meta = built
    g = snaps[0]
    for s, r, d in [et for et in g.edge_types if not et[1].startswith("rev_")]:
        assert g[s, r, d].edge_attr.shape == (g[s, r, d].edge_index.shape[1], len(meta["edge_feature_names"][r]))
    assert meta["edge_feature_names"][ALT] == ["same_region", "shares_factory"]
    assert "actual_lead_days" not in meta["edge_feature_names"]["supplies"]   # known only on arrival


def test_ids_and_timestamps_on_graph(small_data, built):
    snaps, meta = built
    dates = small_data["supplier_snapshots.csv"].groupby("week")["snapshot_date"].first().tolist()
    assert [g.snapshot_date for g in snaps] == dates
    assert snaps[5]["factory"].node_id == small_data["factories.csv"]["factory_id"].tolist()


def test_edge_scaler_fitted_on_train_weeks_only(small_raw, small_cfg, built, tmp_path):
    _, meta = built

    def corrupt_future(d):
        d.loc[d["order_week"] >= small_cfg["split"]["test_weeks"][0], "qty_ordered"] *= 100

    _, meta2 = _rebuild_with(small_raw, small_cfg, tmp_path, corrupt_future, file="deliveries.csv")
    assert all(meta2["scalers"][f"edge:{r}"] == meta["scalers"][f"edge:{r}"]
               for r in ("supplies", "ships_to", "distributes_to", "delivers_to"))


def test_structure(small_cfg, small_data, built):
    snaps, meta = built
    assert len(snaps) == small_cfg["n_weeks"]
    edges = small_data["edges.csv"]
    g = snaps[0]
    for k in NODE_TYPES:
        assert g[k].x.shape == (len(meta["node_ids"][k]), len(meta["feature_names"][k]))
    for rel in ("supplies", "ships_to", "distributes_to", "delivers_to"):
        (key,) = [et for et in g.edge_types if et[1] == rel]
        assert g[key].edge_index.shape[1] == (edges["relation"] == rel).sum()
        assert g[(key[2], f"rev_{rel}", key[0])].edge_index.shape[1] == g[key].edge_index.shape[1]
    assert all(not torch.isnan(s[k].x).any() for s in snaps for k in NODE_TYPES)


def test_ids_and_labels_aligned(small_data, built):
    snaps, meta = built
    snap = small_data["supplier_snapshots.csv"]
    w, i = 4, 7
    sid = meta["node_ids"]["supplier"][i]
    row = snap[(snap["week"] == w) & (snap["supplier_id"] == sid)].iloc[0]
    assert snaps[w]["supplier"].y[i].item() == row["label_disruption_within_h"]
    last = snaps[-1]["supplier"]
    assert not last.label_mask.any()


def test_split_assignment(small_cfg, built):
    snaps, _ = built
    s = small_cfg["split"]
    assert [g.week for g in snaps if g.split == "val"] == list(range(s["val_weeks"][0], s["val_weeks"][1] + 1))
    assert snaps[7].split == "none"   # purge gap week


@pytest.mark.parametrize("split, msg", [
    ({"train_weeks": [0, 6], "val_weeks": [8, 10], "test_weeks": [13, 14]}, "val_weeks must start >= 9"),
    ({"train_weeks": [0, 6], "val_weeks": [9, 10], "test_weeks": [12, 14]}, "test_weeks must start >= 13"),
    ({"train_weeks": [0, 6], "val_weeks": [9, 10], "test_weeks": [13, 15]}, "test_weeks must end <= 14"),
])
def test_split_rejects_leaky_windows(split, msg):
    with pytest.raises(ValueError, match=msg):
        check_split(split, n_weeks=18, horizon=3)


def test_labels_never_reach_features(small_raw, small_cfg, built, tmp_path):
    snaps, meta = built
    assert not any("label" in f for names in meta["feature_names"].values() for f in names)
    flipped, _ = _rebuild_with(small_raw, small_cfg, tmp_path, lambda s: s.__setitem__(
        "label_disruption_within_h", 1 - s["label_disruption_within_h"]))
    for a, b in zip(snaps, flipped):
        assert torch.equal(a["supplier"].x, b["supplier"].x)


def test_scaler_fitted_on_train_weeks_only(small_raw, small_cfg, built, tmp_path):
    snaps, meta = built
    test_weeks = range(small_cfg["split"]["test_weeks"][0], small_cfg["n_weeks"])

    def corrupt_future(s):
        s.loc[s["week"].isin(test_weeks), "financial_health_score"] = 0.0

    changed, meta2 = _rebuild_with(small_raw, small_cfg, tmp_path, corrupt_future)
    assert meta2["scalers"] == meta["scalers"]
    train = [g for g in snaps if g.split == "train"]
    assert all(torch.equal(a["supplier"].x, changed[a.week]["supplier"].x) for a in train)
    assert not torch.equal(snaps[test_weeks[0]]["supplier"].x, changed[test_weeks[0]]["supplier"].x)
    x = torch.cat([g["supplier"].x for g in train])[:, :len(meta["scalers"]["supplier"]["columns"])]
    assert torch.allclose(x.mean(0), torch.zeros(x.shape[1]), atol=1e-4)


def test_dependency_rows_sum_to_one(small_data):
    for dep in dependency(small_data["edges.csv"]).values():
        assert np.allclose(dep.sum(axis=1), 1.0, atol=1e-3)   # CSV shares are rounded to 4 decimals


def test_single_point_of_failure_on_toy_graph():
    e = pd.DataFrame([
        ("SUP_0000", "supplier", "supplies", "FAC_0000", "factory", 1.0),
        ("SUP_0001", "supplier", "supplies", "FAC_0000", "factory", 0.0),
        ("FAC_0000", "factory", "ships_to", "WH_0000", "warehouse", 1.0),
        ("WH_0000", "warehouse", "distributes_to", "DIS_0000", "distributor", 1.0),   # share is per destination
        ("WH_0000", "warehouse", "distributes_to", "DIS_0001", "distributor", 1.0),
        ("DIS_0000", "distributor", "delivers_to", "CUS_0000", "customer", 1.0),
        ("DIS_0001", "distributor", "delivers_to", "CUS_0001", "customer", 0.5),
        ("DIS_0000", "distributor", "delivers_to", "CUS_0001", "customer", 0.5),
    ], columns=["src_id", "src_type", "relation", "dst_id", "dst_type", "share"])
    cust = pd.DataFrame({"customer_id": ["CUS_0000", "CUS_0001"], "base_weekly_demand": [10.0, 20.0]})
    m = node_metrics(e, cust).set_index("node_id")
    assert m.loc["FAC_0000", "customers_cut_if_removed"] == 2      # only factory: cuts everyone
    assert m.loc["SUP_0000", "customers_cut_if_removed"] == 0      # SUP_0001 still connected
    assert m.loc["DIS_0000", "customers_cut_if_removed"] == 1      # CUS_0000 has a single distributor
    assert m.loc["DIS_0000", "demand_exposure_units"] == pytest.approx(10 + 0.5 * 20)
    assert m.loc["FAC_0000", "demand_exposure_units"] == pytest.approx(30)
