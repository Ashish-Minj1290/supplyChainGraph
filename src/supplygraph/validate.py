"""Validation of the raw synthetic dataset. Every check returns (name, passed, detail)."""
from __future__ import annotations

import json
import re
from pathlib import Path

import networkx as nx
import numpy as np
import pandas as pd

from supplygraph import schema
from supplygraph.generator import PREFIX, make_labels

TOL = 1e-3


def load(raw_dir: str | Path) -> tuple[dict[str, pd.DataFrame], dict]:
    raw = Path(raw_dir)
    missing = [f for f in [*schema.FILES, "manifest.json", "data_dictionary.csv"] if not (raw / f).exists()]
    if missing:
        raise FileNotFoundError(f"missing files in {raw}: {missing}")
    return {f: pd.read_csv(raw / f) for f in schema.FILES}, json.loads((raw / "manifest.json").read_text())


def validate(raw_dir: str | Path) -> list[tuple[str, bool, str]]:
    t, man = load(raw_dir)
    T, H = man["n_weeks"], man["label_horizon_weeks"]
    sup, edges, snap = t["suppliers.csv"], t["edges.csv"], t["supplier_snapshots.csv"]
    inv, dlv, ev = t["inventory_snapshots.csv"], t["deliveries.csv"], t["disruption_events.csv"]
    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))

    # schema
    bad = {f: sorted(set(df.columns) ^ set(schema.columns(f))) for f, df in t.items()}
    check("columns match data dictionary", not any(bad.values()), str({k: v for k, v in bad.items() if v}))
    dd = pd.read_csv(Path(raw_dir) / "data_dictionary.csv")
    check("data_dictionary.csv complete", len(dd) == len(schema.DATA_DICTIONARY), f"{len(dd)} rows")

    # ids
    node_ids = {}
    for kind, prefix in PREFIX.items():
        f = {"supplier": "suppliers", "factory": "factories", "warehouse": "warehouses",
             "distributor": "distributors", "customer": "customers"}[kind] + ".csv"
        col = t[f][f"{kind}_id"]
        node_ids[kind] = set(col)
        fmt = col.str.fullmatch(rf"{prefix}_\d{{4}}").all()
        check(f"{kind} ids unique and well-formed", col.is_unique and fmt, f"{len(col)} ids")
    for f, col in [("edges.csv", "edge_id"), ("deliveries.csv", "delivery_id"), ("disruption_events.csv", "event_id")]:
        check(f"{col} unique", t[f][col].is_unique)

    # graph structure
    ref_ok = all(set(g["src_id"]) <= node_ids[s] and set(g["dst_id"]) <= node_ids[d]
                 for (s, d), g in edges.groupby(["src_type", "dst_type"]))
    check("edge endpoints exist with declared types", ref_ok)
    flow = edges[edges["relation"] != "alternative_supplier_for"]
    expected_rel = {("supplier", "factory"): "supplies", ("factory", "warehouse"): "ships_to",
                    ("warehouse", "distributor"): "distributes_to", ("distributor", "customer"): "delivers_to"}
    check("relation matches endpoint types",
          all(expected_rel.get((s, d)) == r for s, d, r in flow[["src_type", "dst_type", "relation"]].itertuples(index=False)))
    alt = edges[edges["relation"] == "alternative_supplier_for"]
    check("alternative_supplier_for is supplier->supplier, no self-loops",
          (alt["src_type"].eq("supplier") & alt["dst_type"].eq("supplier") & alt["src_id"].ne(alt["dst_id"])).all(),
          f"{len(alt)} edges")
    g = nx.DiGraph(list(zip(flow["src_id"], flow["dst_id"])))
    check("flow graph is acyclic (DAG)", nx.is_directed_acyclic_graph(g))
    has_in, has_out = set(flow["dst_id"]), set(flow["src_id"])
    orphans = [i for k in ("factory", "warehouse", "distributor", "customer") for i in node_ids[k] - has_in]
    orphans += [i for k in ("supplier", "factory", "warehouse", "distributor") for i in node_ids[k] - has_out]
    check("every node connected upstream and downstream", not orphans, f"{len(orphans)} orphans")
    share_sum = flow.groupby(["relation", "dst_id"])["share"].sum()
    check("order shares sum to 1 per destination", np.allclose(share_sum, 1, atol=TOL))

    # time axis
    weeks = sorted(snap["week"].unique())
    check("snapshot weeks are 0..n_weeks-1", weeks == list(range(T)), f"{len(weeks)} snapshots")
    check("one row per supplier per week", len(snap) == T * len(sup) and not snap.duplicated(["week", "supplier_id"]).any())
    dates = pd.to_datetime(snap.groupby("week")["snapshot_date"].first())
    check("snapshot dates 7 days apart", (dates.diff().dropna() == pd.Timedelta(days=7)).all(),
          f"{dates.iloc[0].date()} .. {dates.iloc[-1].date()}")
    check("inventory rows: one per facility per week",
          len(inv) == T * sum(len(node_ids[k]) for k in ("factory", "warehouse", "distributor"))
          and not inv.duplicated(["week", "entity_id"]).any())

    # missing values
    label = "label_disruption_within_h"
    feat_nulls = snap.drop(columns=[label]).isna().sum().sum() + inv.isna().sum().sum() + dlv.isna().sum().sum()
    check("no missing values outside allowed columns",
          feat_nulls == 0 and flow[["share", "base_lead_time_days"]].notna().all().all(), f"{feat_nulls} nulls")
    tail = snap["week"] > T - 1 - H
    check(f"labels empty exactly in last {H} weeks", snap.loc[tail, label].isna().all() and snap.loc[~tail, label].notna().all())

    # value ranges
    rates = [snap[c] for c in ("financial_health_score", "fill_rate", "recent_on_time_rate", "defect_rate")] + [inv["fill_rate"]]
    check("rates within [0, 1]", all(r.between(0, 1).all() for r in rates))
    qty = [*inv.filter(like="_units").items(), *dlv[["qty_ordered", "qty_shipped", "actual_lead_days"]].items()]
    neg = [name for name, col in qty if (col < -TOL).any()]
    check("quantities non-negative", not neg, str(neg) if neg else "")
    check("shipped <= ordered", (dlv["qty_shipped"] <= dlv["qty_ordered"] + TOL).all()
          and (inv["shipped_units"] <= inv["demand_units"] + TOL).all())

    # physical consistency
    bal = inv["on_hand_start_units"] + inv["inbound_units"] - inv["shipped_units"] - inv["on_hand_end_units"]
    check("inventory balance: start + inbound - shipped = end", bal.abs().max() < 0.01, f"max error {bal.abs().max():.4g}")
    inv_s = inv.sort_values(["entity_id", "week"])
    prev_end = inv_s.groupby("entity_id")["on_hand_end_units"].shift()
    check("next week starts where last week ended", ((inv_s["on_hand_start_units"] - prev_end).abs().dropna() < 0.01).all())
    # deliveries ordered during burn-in are not recorded, so compare from week 10 (max lead 70 days)
    arrived = dlv.groupby(["dst_id", "arrival_week"])["qty_shipped"].sum()
    late = inv[inv["week"] >= 10].set_index(["entity_id", "week"])["inbound_units"]
    diff = (late - arrived.reindex(late.index, fill_value=0)).abs()
    check("inbound equals deliveries arriving that week (weeks >= 10)", diff.max() < 0.05, f"max error {diff.max():.4g}")
    check("arrival_week consistent with actual lead time",
          (dlv["arrival_week"] == dlv["order_week"] + dlv["actual_lead_days"] // 7).all())

    # disruptions and labels
    active = set()
    for s, a, b in ev[["supplier_id", "start_week", "end_week"]].itertuples(index=False):
        active.update((s, w) for w in range(max(a, 0), min(b, T - 1) + 1))
    derived = [int((s, w) in active) for s, w in zip(snap["supplier_id"], snap["week"])]
    check("active_disruption matches event table", (snap["active_disruption"] == derived).all())
    ev_s = ev.sort_values(["supplier_id", "start_week"])
    prev_end_ev = ev_s.groupby("supplier_id")["end_week"].shift()
    check("events of one supplier do not overlap", (prev_end_ev.isna() | (prev_end_ev < ev_s["start_week"])).all())
    relabel = make_labels(ev, snap, T, H)
    check("labels re-derived from events match", relabel.equals(snap[label].astype("Int8")))
    rate = snap[label].mean()
    check("label positive rate in plausible range [1%, 40%]", 0.01 <= rate <= 0.40, f"{rate:.2%}")
    sched = man["config"]["disruption"].get("scheduled", [])
    found = all(((ev["supplier_id"] == e["supplier_id"]) & (ev["start_week"] <= e["week"]) & (ev["end_week"] >= e["week"])).any()
                for e in sched if e["week"] < T)
    check("scheduled events present (or supplier already disrupted)", found, f"{len(sched)} scheduled")
    return results
