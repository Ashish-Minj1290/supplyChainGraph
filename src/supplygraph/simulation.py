"""Phase 6: deterministic supply-chain disruption simulation (what-if engine). No learning, no randomness.

Given a supplier, a snapshot week t, a severity (share of capacity lost; 1.0 = complete) and a duration, the
engine simulates the network day by day from the end of week t in three scenarios with the SAME model:
  normal     - nothing happens (baseline; can already show shortages in peak weeks)
  disrupted  - the supplier's capacity drops by `severity` for `duration_days`
  mitigated  - disrupted + spare capacity of ranked alternative suppliers re-routed to the affected factories

Flow model (per day d, every edge e = u -> v with order share s_e and lead time L_e days):
  * demand: customer orders of week t (deliveries table) / 7, pushed upstream through the order shares,
    so every node's normal daily demand equals what it ships when nothing is short;
  * every node keeps ordering s_e x its normal daily demand from each supplier u (no re-routing and no
    stock rebuilding: the disrupted scenario shows the impact if nobody reacts; reacting = mitigated);
  * a node ships what it has: if requests exceed availability (stock + today's arrivals, or daily capacity
    for suppliers) every downstream partner gets the same fill fraction;
  * shipments arrive L_e days later; goods already in transit at day 0 keep arriving (pipeline);
  * customer demand not delivered is lost (unmet demand). Factories, warehouses and distributors have no
    capacity data in the generator, so only supplier capacity and inventory constrain flow.
"""
from __future__ import annotations

import math
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from supplygraph.analytics import TIERS, flow_graph

ALT = "alternative_supplier_for"
STOCKED = ("factory", "warehouse", "distributor")
SCENARIOS = ("normal", "disrupted", "mitigated")
ASSUMPTIONS = [
    "demand = customer orders of the snapshot week, constant over the horizon",
    "orders follow the fixed order shares; nobody re-routes unless alternatives are applied (mitigated)",
    "shortages are shared pro rata among downstream partners; undelivered customer demand is lost",
    "drained stock is not rebuilt after the supplier recovers",
    "only supplier capacity and inventory constrain flow (no factory/warehouse capacity data)",
    "goods in transit at the start keep arriving; transit time = edge base lead time",
    "alternatives use only spare capacity (capacity - normal demand) and ship only during the disruption",
    "registered alternatives not yet supplying the factory need onboarding_days extra (configs/default.toml)",
    "cost_index is an ASSUMED relative landed-cost index (no prices in the data), see configs/default.toml",
]
FILES = ("suppliers", "factories", "customers", "edges", "supplier_snapshots", "inventory_snapshots", "deliveries")


def load_network(raw_dir: str | Path) -> dict[str, pd.DataFrame]:
    return {f: pd.read_csv(Path(raw_dir) / f"{f}.csv") for f in FILES}


def prepare(net: dict, week: int) -> dict:
    """Arrays for the flow model at the end of `week` (data dated <= week only)."""
    weeks = net["inventory_snapshots"]["week"]
    if not weeks.min() <= week <= weeks.max():
        raise ValueError(f"week must be in {weeks.min()}..{weeks.max()}")
    e = net["edges"]
    flow = e[e["relation"] != ALT].reset_index(drop=True)
    g = flow_graph(e)
    nodes = sorted(g.nodes, key=lambda n: (TIERS.index(g.nodes[n]["type"]), n))
    idx = {n: i for i, n in enumerate(nodes)}
    typ = np.array([g.nodes[n]["type"] for n in nodes])
    src, dst = flow["src_id"].map(idx).to_numpy(), flow["dst_id"].map(idx).to_numpy()
    share = flow["share"].to_numpy(float)
    lead = np.maximum(1, np.rint(flow["base_lead_time_days"].to_numpy())).astype(int)

    d = net["deliveries"]
    orders = d[(d["relation"] == "delivers_to") & (d["order_week"] == week)].groupby("dst_id")["qty_ordered"].sum()
    demand = np.zeros(len(nodes))
    for c, q in orders.items():
        demand[idx[c]] = q / 7
    for tier in reversed(TIERS[:-1]):   # distributor, warehouse, factory, supplier: demand = sum of orders received
        m = typ[src] == tier
        np.add.at(demand, src[m], share[m] * demand[dst[m]])

    inv = np.zeros(len(nodes))
    snap = net["inventory_snapshots"]
    snap = snap[snap["week"] == week].set_index("entity_id")["on_hand_end_units"]
    stocked = np.isin(typ, STOCKED)
    missing = [n for n in np.array(nodes)[stocked] if n not in snap.index]
    if missing:
        raise ValueError(f"no inventory at week {week} for {missing[:3]}")
    inv[stocked] = snap.reindex(np.array(nodes)[stocked]).to_numpy()
    cap = np.zeros(len(nodes))
    sup = net["suppliers"].set_index("supplier_id")["capacity_units_per_week"]
    cap[typ == "supplier"] = sup.reindex(np.array(nodes)[typ == "supplier"]).to_numpy() / 7
    return {"week": week, "nodes": nodes, "idx": idx, "type": typ, "src": src, "dst": dst, "share": share,
            "lead": lead, "demand": demand, "inv0": inv, "cap": cap, "graph": g}


def run(p: dict, cap: np.ndarray, alt_in: np.ndarray) -> dict:
    """Simulate len(cap) days. cap: [days, nodes] supplier capacity per day; alt_in: [days, nodes] extra arrivals."""
    days, n, E = len(cap), len(p["nodes"]), len(p["src"])
    src, dst, share, lead, demand = (p[k] for k in ("src", "dst", "share", "lead", "demand"))
    stocked, is_sup, is_cust = np.isin(p["type"], STOCKED), p["type"] == "supplier", p["type"] == "customer"
    L = lead.max()
    ship = np.zeros((days + L, E))
    ship[:L] = share * demand[dst]            # steady pipeline already in transit at day 0
    order = share * demand[dst]
    req = np.bincount(src, order, minlength=n)
    inv = p["inv0"].copy()
    inv_hist, unmet, unserved = [inv.copy()], np.zeros((days, n)), np.zeros((days, n))
    for d in range(days):
        k = d + L
        inbound = np.bincount(dst, ship[k - lead, np.arange(E)], minlength=n) + alt_in[d]
        avail = np.where(is_sup, cap[d], inv + inbound)
        fill = np.where(req > 0, np.minimum(1.0, avail / np.maximum(req, 1e-12)), 1.0)
        ship[k] = order * fill[src]
        sent = np.bincount(src, ship[k], minlength=n)
        inv = np.where(stocked, avail - sent, 0.0)
        unserved[d] = (req - sent) * stocked     # orders this node could not serve
        unmet[d] = np.where(is_cust, np.maximum(0.0, demand - inbound), 0.0)
        inv_hist.append(inv.copy())
    return {"inventory": np.array(inv_hist), "unmet": unmet, "unserved": unserved}


def dependency_on(p: dict, supplier: str) -> np.ndarray:
    """Fraction of each node's supply that flows from `supplier` (product of order shares along all paths)."""
    frac = np.zeros(len(p["nodes"]))
    frac[p["idx"][supplier]] = 1.0
    for tier in TIERS[:-1]:
        m = p["type"][p["src"]] == tier
        np.add.at(frac, p["dst"][m], p["share"][m] * frac[p["src"][m]])
    return frac


def supply_lost_share(p: dict, supplier: str, severity: float) -> float:
    """Share of the supplier's normal demand it can no longer ship: capacity headroom absorbs part of a partial cut."""
    i = p["idx"][supplier]
    d, c = p["demand"][i], p["cap"][i]
    return float((min(d, c) - min(d, c * (1 - severity))) / d) if d > 0 else 0.0


def rank_alternatives(net: dict, p: dict, supplier: str, lost_share: float, cfg: dict) -> pd.DataFrame:
    """Candidate replacement suppliers per affected factory, scored, with greedy allocation of spare capacity.
    lost_share = share of the supplier's normal output that the disruption removes (see supply_lost_share).
    Candidates: registered alternatives of the supplier, and other current suppliers of the same factory.
    Spare capacity = capacity - simulated normal demand at week t; suppliers disrupted at week t offer none."""
    week, idx, demand = p["week"], p["idx"], p["demand"]
    e = net["edges"]
    alt = e[e["relation"] == ALT]
    qualified = set(alt.loc[alt["dst_id"] == supplier, "src_id"]) | set(alt.loc[alt["src_id"] == supplier, "dst_id"])
    supplies = e[e["relation"] == "supplies"]
    sup = net["suppliers"].set_index("supplier_id")
    snap = net["supplier_snapshots"]
    snap = snap[snap["week"] == week].set_index("supplier_id")
    fac_region = net["factories"].set_index("factory_id")["region"]
    c, w, comp = cfg["cost"], cfg["weights"], cfg["compatibility"]

    def cost(s, f, lead):
        return 1 + c["cross_region_premium"] * (sup.at[s, "region"] != fac_region[f]) \
            + c["holding_per_week"] * lead / 7 + sup.at[s, "base_defect_rate"]

    rows = []
    for f, sh in supplies.loc[supplies["src_id"] == supplier, ["dst_id", "share"]].itertuples(index=False):
        lost = sh * demand[idx[f]] * 7 * lost_share                      # units/week the factory loses
        primary_cost = cost(supplier, f, sup.at[supplier, "base_lead_time_days"])
        current = set(supplies.loc[supplies["dst_id"] == f, "src_id"]) - {supplier}
        for s in sorted(qualified | current):
            active = bool(snap.at[s, "active_disruption"])
            load = demand[idx[s]] * 7 if s in idx else 0.0        # a supplier with no flow edges has no load
            spare = 0.0 if active else max(0.0, sup.at[s, "capacity_units_per_week"] - load)
            lead = max(sup.at[s, "base_lead_time_days"], snap.at[s, "recent_lead_time_days"])
            kind = "qualified_alternative" if s in qualified else "existing_supplier_of_factory"
            rows.append({"factory_id": f, "lost_units_per_week": lost, "candidate_id": s, "compatibility": kind,
                         "already_supplies_factory": s in current, "disrupted_at_week": active,
                         "spare_capacity_units_per_week": spare, "lead_time_days": lead,
                         "cost_index": cost(s, f, lead), "cost_vs_primary": cost(s, f, lead) / primary_cost})
    cols = ["factory_id", "lost_units_per_week", "candidate_id", "compatibility", "already_supplies_factory",
            "disrupted_at_week", "spare_capacity_units_per_week", "lead_time_days", "cost_index", "cost_vs_primary",
            "score", "allocated_units_per_week"]
    if not rows:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(rows)
    grp = df.groupby("factory_id")
    df["score"] = (w["coverage"] * np.minimum(df["spare_capacity_units_per_week"] / df["lost_units_per_week"].clip(lower=1e-9), 1)
                   + w["compatibility"] * df["compatibility"].map(comp)
                   + w["lead_time"] * grp["lead_time_days"].transform("min") / df["lead_time_days"]
                   + w["cost"] * grp["cost_index"].transform("min") / df["cost_index"])
    df = df.sort_values(["score", "factory_id", "candidate_id"], ascending=[False, True, True], ignore_index=True)
    left_f = df.groupby("factory_id")["lost_units_per_week"].first().to_dict()
    left_s = df.groupby("candidate_id")["spare_capacity_units_per_week"].first().to_dict()
    alloc = []
    for f, s in zip(df["factory_id"], df["candidate_id"]):   # greedy by score; spare capacity shared across factories
        a = min(left_f[f], left_s[s])
        left_f[f] -= a
        left_s[s] -= a
        alloc.append(a)
    df["allocated_units_per_week"] = alloc
    return df[cols]


def simulate(net: dict, supplier: str, week: int, severity: float, duration_days: int, cfg: dict,
             horizon_days: int | None = None) -> dict:
    """Run the three scenarios and return node-level and summary results (all deterministic)."""
    horizon = horizon_days or cfg["horizon_days"]
    if supplier not in set(net["suppliers"]["supplier_id"]):
        raise ValueError(f"unknown supplier {supplier!r}")
    if not 0 < severity <= 1:
        raise ValueError("severity must be in (0, 1] (share of capacity lost; 1 = complete)")
    if not 1 <= duration_days <= horizon:
        raise ValueError(f"duration_days must be in 1..{horizon}")
    p = prepare(net, week)
    n, i_s = len(p["nodes"]), p["idx"][supplier]
    base_cap = np.tile(p["cap"], (horizon, 1))
    cut = base_cap.copy()
    cut[:duration_days, i_s] *= 1 - severity
    lost = supply_lost_share(p, supplier, severity)
    alts = rank_alternatives(net, p, supplier, lost, cfg)
    alt_in = np.zeros((horizon, n))
    for f, units, lead, already in alts.loc[alts["allocated_units_per_week"] > 0,
                                            ["factory_id", "allocated_units_per_week", "lead_time_days",
                                             "already_supplies_factory"]].itertuples(index=False):
        start = math.ceil(lead) + (0 if already else cfg["onboarding_days"])
        alt_in[start:duration_days + start, p["idx"][f]] += units / 7   # ships only while the disruption lasts
    zero = np.zeros((horizon, n))
    runs = {"normal": run(p, base_cap, zero),
            "disrupted": run(p, cut, zero),
            "mitigated": run(p, cut, alt_in)}

    dep = dependency_on(p, supplier)
    reach = sorted(nx.descendants(p["graph"], supplier), key=p["idx"].get)
    ri = np.array([p["idx"][x] for x in reach], dtype=int)
    typ, demand, inv0 = p["type"][ri], p["demand"][ri], p["inv0"][ri]
    stocked = np.isin(typ, STOCKED)
    nodes = pd.DataFrame({"node_id": reach, "node_type": typ, "dependency_share": dep[ri],
                          "exposure_units_per_week": dep[ri] * demand * 7, "on_hand_units": inv0,
                          "daily_consumption_units": demand})
    with np.errstate(divide="ignore", invalid="ignore"):
        nodes["static_days_of_cover"] = np.where(stocked & (demand > 0), inv0 / demand, np.nan)
        # analytic estimate: stock / lost part of daily supply, as if the loss reached the node at once
        nodes["analytic_days_to_stockout"] = np.where(stocked & (dep[ri] * lost > 0), inv0 / (demand * dep[ri] * lost), np.nan)
    summary = {}
    tiny = 1e-6 * np.maximum(demand, 1e-9)
    for name, r in runs.items():
        inv, short = r["inventory"][1:, ri], np.where(stocked, r["unserved"][:, ri], r["unmet"][:, ri])
        hit = ((inv <= tiny) & stocked) | ((short > tiny) & ~stocked)
        nodes[f"stockout_day_{name}"] = np.where(hit.any(0), hit.argmax(0) + 1, np.nan)
        nodes[f"min_inventory_{name}"] = np.where(stocked, inv.min(0), np.nan)
        nodes[f"unmet_units_{name}"] = short.sum(0)
        days_out = nodes[f"stockout_day_{name}"]
        summary[name] = {
            "customer_unmet_units": round(float(r["unmet"].sum()), 3),
            "customer_unmet_units_reachable": round(float(nodes.loc[~stocked, f"unmet_units_{name}"].sum()), 3),
            "facility_unserved_units_reachable": round(float(nodes.loc[stocked, f"unmet_units_{name}"].sum()), 3),
            "customers_with_unmet_demand_reachable": int((nodes.loc[~stocked, f"unmet_units_{name}"] > 1e-6).sum()),
            "stocked_nodes_stocking_out_reachable": int(days_out[stocked].notna().sum()),
            "first_stockout_day_reachable": None if days_out.isna().all() else int(days_out.min()),
        }
    total = float(p["demand"][p["type"] == "customer"].sum() * horizon)
    for name in SCENARIOS:
        summary[name]["customer_service_level"] = 1 - summary[name]["customer_unmet_units"] / total
    for k in ("customer_unmet_units", "facility_unserved_units_reachable"):
        summary[f"impact_{k}"] = round(summary["disrupted"][k] - summary["normal"][k], 3)
        summary[f"recovered_{k}"] = round(summary["disrupted"][k] - summary["mitigated"][k], 3)
    sup_d, sup_c = p["demand"][i_s] * 7, p["cap"][i_s] * 7
    return {
        "inputs": {"supplier_id": supplier, "week": week, "severity": severity, "duration_days": duration_days,
                   "horizon_days": horizon, "kind": "complete" if severity == 1 else "partial"},
        "supplier": {"demand_units_per_week": sup_d, "capacity_units_per_week": sup_c,
                     "capacity_during_disruption_units_per_week": sup_c * (1 - severity),
                     "supply_lost_share": lost,
                     "utilisation_normal": sup_d / sup_c if sup_c else None},
        "reachable": {t: [x for x, k in zip(reach, typ) if k == t] for t in TIERS[1:]},
        "summary": summary, "nodes": nodes, "alternatives": alts,
        "trajectories": {name: r["inventory"] for name, r in runs.items()}, "node_index": p["idx"],
    }
