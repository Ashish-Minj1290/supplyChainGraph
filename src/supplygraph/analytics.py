"""Phase 2: NetworkX structural analytics on the (static) supply network.

Per node:
  betweenness              share of shortest supplier->customer paths passing through the node
  downstream_customers     customers reachable downstream (who COULD be affected)
  demand_exposure_units    customer weekly demand that depends on the node, following order shares along
                           every path (dependency of customer c on node n = sum over paths of product of shares)
  customers_cut_if_removed customers left with no path from any supplier if the node fails (single point of failure)
  n_alternatives           registered alternative suppliers (suppliers only)
"""
from __future__ import annotations

import networkx as nx
import numpy as np
import pandas as pd

TIERS = ("supplier", "factory", "warehouse", "distributor", "customer")
SOURCE = "__ALL_SUPPLIERS__"


def flow_graph(edges: pd.DataFrame) -> nx.DiGraph:
    flow = edges[edges["relation"] != "alternative_supplier_for"]
    g = nx.DiGraph()
    g.add_nodes_from((i, {"type": k}) for i, k in zip(flow["src_id"], flow["src_type"]))
    g.add_nodes_from((i, {"type": k}) for i, k in zip(flow["dst_id"], flow["dst_type"]))
    g.add_edges_from(zip(flow["src_id"], flow["dst_id"]))
    return g


def dependency(edges: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """{tier: customers x nodes matrix}; entry = fraction of the customer's supply flowing through the node.
    Rows sum to 1 for every tier because order shares sum to 1 per destination."""
    flow = edges[edges["relation"] != "alternative_supplier_for"]
    dep = None
    out = {}
    for up, down in reversed(list(zip(TIERS, TIERS[1:]))):
        m = flow[flow["src_type"] == up].pivot_table(index="dst_id", columns="src_id", values="share",
                                                     aggfunc="sum", fill_value=0.0)
        dep = m if dep is None else dep.reindex(columns=m.index, fill_value=0.0) @ m
        out[up] = dep
    return out


def node_metrics(edges: pd.DataFrame, customers: pd.DataFrame) -> pd.DataFrame:
    g = flow_graph(edges)
    customer_ids = [n for n, k in g.nodes(data="type") if k == "customer"]
    demand = customers.set_index("customer_id")["base_weekly_demand"]

    exposure = {}
    for dep in dependency(edges).values():
        exposure.update((dep.T @ demand.reindex(dep.index)).to_dict())
    exposure.update(demand.to_dict())

    feed = g.copy()
    feed.add_edges_from((SOURCE, n) for n, k in g.nodes(data="type") if k == "supplier")
    cut = {}
    for n, k in g.nodes(data="type"):
        if k == "customer":
            continue
        h = feed.copy()
        h.remove_node(n)
        reach = nx.descendants(h, SOURCE)
        cut[n] = sum(c not in reach for c in customer_ids)

    between = nx.betweenness_centrality(g)
    alt = edges[edges["relation"] == "alternative_supplier_for"]["dst_id"].value_counts()
    rows = [{
        "node_id": n, "node_type": k, "in_degree": g.in_degree(n), "out_degree": g.out_degree(n),
        "betweenness": between[n],
        "downstream_customers": sum(g.nodes[d]["type"] == "customer" for d in nx.descendants(g, n)),
        "demand_exposure_units": exposure.get(n, 0.0),
        "customers_cut_if_removed": cut.get(n, 0),
        "n_alternatives": int(alt.get(n, 0)) if k == "supplier" else pd.NA,
    } for n, k in g.nodes(data="type")]
    df = pd.DataFrame(rows)
    df["tier"] = df["node_type"].map({k: i for i, k in enumerate(TIERS)})
    return df.sort_values(["tier", "node_id"]).drop(columns="tier").reset_index(drop=True).round(4)
