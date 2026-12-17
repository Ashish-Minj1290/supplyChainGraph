"""Phase 6 tests: deterministic simulation on a hand-checkable toy network and on generated data.

Toy network (every lead time 1 day, customer demand 7 units/week = 1/day):
    S1 --0.5--> F1 --> W1 --> D1 --> C1        S3 = registered alternative of S1 (supplies nothing yet)
    S2 --0.5--> F1
F1 holds 10 units, W1 and D1 hold 5. S1 and S2 have capacity 7/week = 1/day unless set otherwise.
"""
import ast
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from supplygraph.generator import load_config
from supplygraph.simulation import dependency_on, prepare, rank_alternatives, simulate

CFG = load_config(Path(__file__).resolve().parents[1] / "configs" / "default.toml")["simulation"]
CFG0 = {**CFG, "onboarding_days": 0}


def toy(active_s3=0, cap_s2=7.0, cap_s3=7.0):
    E = [("S1", "supplier", "supplies", "F1", "factory", 0.5), ("S2", "supplier", "supplies", "F1", "factory", 0.5),
         ("F1", "factory", "ships_to", "W1", "warehouse", 1.0), ("W1", "warehouse", "distributes_to", "D1", "distributor", 1.0),
         ("D1", "distributor", "delivers_to", "C1", "customer", 1.0)]
    edges = pd.DataFrame(E, columns=["src_id", "src_type", "relation", "dst_id", "dst_type", "share"])
    edges["base_lead_time_days"] = 1.0
    edges = pd.concat([edges, pd.DataFrame([{"src_id": "S3", "src_type": "supplier", "relation": "alternative_supplier_for",
                                             "dst_id": "S1", "dst_type": "supplier"}])], ignore_index=True)
    sups = ["S1", "S2", "S3"]
    return {
        "suppliers": pd.DataFrame({"supplier_id": sups, "region": "North", "capacity_units_per_week": [7.0, cap_s2, cap_s3],
                                   "base_lead_time_days": 1.0, "base_defect_rate": 0.0}),
        "factories": pd.DataFrame({"factory_id": ["F1"], "region": ["North"]}),
        "customers": pd.DataFrame({"customer_id": ["C1"]}),
        "edges": edges,
        "supplier_snapshots": pd.DataFrame({"week": 0, "supplier_id": sups, "active_disruption": [0, 0, active_s3],
                                            "recent_lead_time_days": 1.0}),
        "inventory_snapshots": pd.DataFrame({"week": 0, "entity_id": ["F1", "W1", "D1"], "on_hand_end_units": [10.0, 5.0, 5.0]}),
        "deliveries": pd.DataFrame({"relation": ["delivers_to"], "order_week": [0], "dst_id": ["C1"], "qty_ordered": [7.0]}),
    }


def node(r, n):
    return r["nodes"].set_index("node_id").loc[n]


def test_demand_flows_upstream_and_dependency_shares():
    p = prepare(toy(), 0)
    d = dict(zip(p["nodes"], p["demand"]))
    assert d["C1"] == d["D1"] == d["W1"] == d["F1"] == pytest.approx(1.0)
    assert d["S1"] == d["S2"] == pytest.approx(0.5)
    dep = dict(zip(p["nodes"], dependency_on(p, "S1")))
    assert dep["F1"] == dep["W1"] == dep["C1"] == pytest.approx(0.5) and dep["S2"] == 0


def test_normal_scenario_is_steady():
    r = simulate(toy(), "S1", 0, 1.0, 30, CFG0, horizon_days=30)
    assert r["summary"]["normal"]["customer_unmet_units"] == 0
    for n in ("F1", "W1", "D1"):
        assert np.allclose(r["trajectories"]["normal"][:, r["node_index"][n]], node(r, n)["on_hand_units"])


def test_complete_disruption_stockout_day_matches_hand_calculation():
    """F1 loses 0.5/day from day 2 (1 day of goods in transit): 10 units last 20 more days -> out on day 21."""
    r = simulate(toy(), "S1", 0, 1.0, 60, CFG0, horizon_days=60)
    f = node(r, "F1")
    assert f["analytic_days_to_stockout"] == pytest.approx(20.0)
    assert f["stockout_day_disrupted"] == 21
    assert np.isnan(f["stockout_day_normal"])
    assert r["reachable"] == {"factory": ["F1"], "warehouse": ["W1"], "distributor": ["D1"], "customer": ["C1"]}
    # after F1 runs dry it passes on 0.5/day; W1 and D1 (5 units each) each absorb 10 more days
    assert r["summary"]["disrupted"]["customer_unmet_units"] > 0
    assert node(r, "C1")["stockout_day_disrupted"] > 21


def test_partial_disruption_uses_capacity_headroom():
    """S1 makes 0.5/day at capacity 1/day: losing 50% costs nothing, losing 75% leaves 0.25/day (half the flow)."""
    r = simulate(toy(), "S1", 0, 0.5, 60, CFG0, horizon_days=60)
    assert r["supplier"]["supply_lost_share"] == 0 and r["summary"]["disrupted"] == r["summary"]["normal"]
    r = simulate(toy(), "S1", 0, 0.75, 60, CFG0, horizon_days=60)
    assert r["supplier"]["supply_lost_share"] == pytest.approx(0.5) and r["inputs"]["kind"] == "partial"
    assert node(r, "F1")["analytic_days_to_stockout"] == pytest.approx(40.0)   # 10 / (1 x 0.5 x 0.5)
    assert node(r, "F1")["stockout_day_disrupted"] == 41


def test_short_disruption_absorbed_by_stock():
    r = simulate(toy(), "S1", 0, 1.0, 10, CFG0, horizon_days=40)   # loses 5 units, F1 holds 10
    assert r["summary"]["disrupted"]["stocked_nodes_stocking_out_reachable"] == 0
    assert node(r, "F1")["min_inventory_disrupted"] == pytest.approx(5.0)


def test_alternatives_respect_capacity_and_reduce_shortfall():
    r = simulate(toy(cap_s3=2.0), "S1", 0, 1.0, 40, CFG0, horizon_days=40)
    alts = r["alternatives"].set_index("candidate_id")
    # lost 3.5/week; S2 has 7 - 3.5 = 3.5 spare, S3 (no current load) 2.0 spare
    assert alts.loc["S2", "spare_capacity_units_per_week"] == pytest.approx(3.5)
    assert alts.loc["S3", "spare_capacity_units_per_week"] == pytest.approx(2.0)
    assert alts.loc["S3", "compatibility"] == "qualified_alternative"
    assert alts["allocated_units_per_week"].sum() == pytest.approx(3.5)        # never more than was lost
    assert (alts["allocated_units_per_week"] <= alts["spare_capacity_units_per_week"] + 1e-9).all()
    s = r["summary"]
    assert s["mitigated"]["facility_unserved_units_reachable"] < s["disrupted"]["facility_unserved_units_reachable"]
    assert s["mitigated"]["customer_unmet_units"] <= s["disrupted"]["customer_unmet_units"]


def test_disrupted_alternative_offers_no_capacity():
    net = toy(active_s3=1)
    alts = rank_alternatives(net, prepare(net, 0), "S1", 1.0, CFG0).set_index("candidate_id")
    assert alts.loc["S3", "spare_capacity_units_per_week"] == 0 and alts.loc["S3", "allocated_units_per_week"] == 0


def test_onboarding_delays_a_new_alternative():
    """S2 has no spare capacity, so only S3 (registered, not yet supplying F1) can help."""
    early = simulate(toy(cap_s2=3.5, cap_s3=3.5), "S1", 0, 1.0, 40, CFG0, horizon_days=50)
    late = simulate(toy(cap_s2=3.5, cap_s3=3.5), "S1", 0, 1.0, 40, {**CFG, "onboarding_days": 30}, horizon_days=50)
    assert early["summary"]["mitigated"]["facility_unserved_units_reachable"] == 0
    assert late["summary"]["mitigated"]["facility_unserved_units_reachable"] > 0


@pytest.mark.parametrize("kw, msg", [({"supplier": "NOPE"}, "unknown supplier"), ({"severity": 0.0}, "severity"),
                                     ({"severity": 1.2}, "severity"), ({"duration_days": 0}, "duration"),
                                     ({"week": 5}, "week")])
def test_input_validation(kw, msg):
    args = {"supplier": "S1", "week": 0, "severity": 1.0, "duration_days": 10} | kw
    with pytest.raises(ValueError, match=msg):
        simulate(toy(), cfg=CFG0, horizon_days=20, **args)


def test_generated_network_conserves_flow_and_is_deterministic(small_data):
    net = {k.removesuffix(".csv"): v for k, v in small_data.items()}
    p = prepare(net, 5)
    tiers = {t: p["demand"][p["type"] == t].sum() for t in ("customer", "distributor", "warehouse", "factory", "supplier")}
    assert all(v == pytest.approx(tiers["customer"], rel=1e-3) for v in tiers.values())   # shares sum to 1 per node
    a = simulate(net, "SUP_0003", 5, 1.0, 14, CFG)
    b = simulate(net, "SUP_0003", 5, 1.0, 14, CFG)
    pd.testing.assert_frame_equal(a["nodes"], b["nodes"])
    assert a["summary"] == b["summary"]
    dep = a["nodes"]["dependency_share"]
    assert ((dep > 0) & (dep <= 1 + 1e-9)).all()


def test_simulation_module_uses_no_learned_model():
    tree = ast.parse((Path(__file__).resolve().parents[1] / "src" / "supplygraph" / "simulation.py").read_text())
    names = {n.module for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
    names |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
    assert not any(x in n for n in names for x in ("torch", "inference", "hgt", "temporal", "sklearn")), names
