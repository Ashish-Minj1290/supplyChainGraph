"""Phase 1 tests: determinism, no look-ahead, config validation and the validator itself."""
import copy

import pandas as pd
import pytest

from supplygraph.generator import check_config, generate, save
from supplygraph.validate import validate


def test_same_seed_is_identical(small_cfg, small_data):
    again = generate(copy.deepcopy(small_cfg))
    for name, df in small_data.items():
        pd.testing.assert_frame_equal(df, again[name], obj=name)


def test_different_seed_differs(small_cfg, small_data):
    other = generate({**copy.deepcopy(small_cfg), "seed": small_cfg["seed"] + 1})
    assert not other["supplier_snapshots.csv"].equals(small_data["supplier_snapshots.csv"])


def test_no_lookahead_prefix_is_identical(small_cfg, small_data):
    """Simulating fewer weeks must not change any recorded week: proves week-t data ignores the future."""
    cut = 10
    short = generate({**copy.deepcopy(small_cfg), "n_weeks": cut})
    H = small_cfg["label_horizon_weeks"]
    for name, week_col in [("supplier_snapshots.csv", "week"), ("inventory_snapshots.csv", "week"),
                           ("deliveries.csv", "order_week")]:
        full = small_data[name][small_data[name][week_col] < cut].reset_index(drop=True)
        mine = short[name]
        if name == "supplier_snapshots.csv":  # labels need H future weeks, so the last H differ by design
            keep = full["week"] <= cut - 1 - H
            pd.testing.assert_frame_equal(full[keep], mine[keep], obj=name)
            full, mine = full.drop(columns="label_disruption_within_h"), mine.drop(columns="label_disruption_within_h")
        pd.testing.assert_frame_equal(full, mine, obj=name)


def test_scheduled_event_present(small_data):
    ev = small_data["disruption_events.csv"]
    row = ev[(ev["supplier_id"] == "SUP_0003") & (ev["start_week"] <= 5) & (ev["end_week"] >= 5)]
    assert len(row) == 1


def test_label_definition(small_cfg, small_data):
    snap, ev = small_data["supplier_snapshots.csv"], small_data["disruption_events.csv"]
    H = small_cfg["label_horizon_weeks"]
    e = ev[ev["start_week"] >= 1].iloc[0]
    t = e["start_week"] - 1
    assert snap.query("supplier_id == @e.supplier_id and week == @t")["label_disruption_within_h"].item() == 1
    assert snap.loc[snap["week"] > small_cfg["n_weeks"] - 1 - H, "label_disruption_within_h"].isna().all()


def test_validator_passes_then_catches_tampering(small_cfg, small_data, tmp_path):
    save(small_data, small_cfg, tmp_path)
    assert [n for n, ok, _ in validate(tmp_path) if not ok] == []
    snap = pd.read_csv(tmp_path / "supplier_snapshots.csv")
    snap.loc[0, "label_disruption_within_h"] = 1 - snap.loc[0, "label_disruption_within_h"]
    snap.to_csv(tmp_path / "supplier_snapshots.csv", index=False)
    assert "labels re-derived from events match" in [n for n, ok, _ in validate(tmp_path) if not ok]


@pytest.mark.parametrize("patch, msg", [
    (lambda c: c.update(label_horizon_weeks=0), "label_horizon_weeks"),
    (lambda c: c["entities"].update(suppliers=2), "suppliers must be >= 3"),
    (lambda c: c["disruption"].update(severity=[0.5, 1.5]), "severity"),
    (lambda c: c["disruption"].update(scheduled=[{"supplier_id": "SUP_9999", "week": 1, "duration_weeks": 1, "severity": 0.5}]), "unknown supplier_id"),
    (lambda c: c.pop("seed"), "missing config key"),
])
def test_bad_config_rejected(small_cfg, patch, msg):
    cfg = copy.deepcopy(small_cfg)
    patch(cfg)
    with pytest.raises(ValueError, match=msg):
        check_config(cfg)
