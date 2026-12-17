"""Exploratory statistics and figures for the raw dataset.

    python scripts/explore_data.py [--data data/raw] [--out reports]

Writes reports/eda_summary.json and reports/figures/*.png. Descriptive only: it looks at all
weeks, so no modelling choice (features, thresholds) should be tuned from these numbers.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import pandas as pd

from supplygraph.validate import load

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--data", default="data/raw")
p.add_argument("--out", default="reports")
a = p.parse_args()
t, man = load(a.data)
figs = Path(a.out) / "figures"
figs.mkdir(parents=True, exist_ok=True)
snap, inv, ev, edges = (t[f] for f in ("supplier_snapshots.csv", "inventory_snapshots.csv",
                                        "disruption_events.csv", "edges.csv"))
LABEL = "label_disruption_within_h"
FEATS = ["financial_health_score", "capacity_load", "fill_rate", "recent_lead_time_days",
         "recent_on_time_rate", "defect_rate", "weeks_since_last_disruption", "past_disruption_count"]
lab = snap.dropna(subset=[LABEL])

summary = {
    "rows": {f: len(df) for f, df in t.items()},
    "edges_by_relation": edges["relation"].value_counts().to_dict(),
    "label_horizon_weeks": man["label_horizon_weeks"],
    "labelled_rows": len(lab),
    "label_positive_rate": round(lab[LABEL].mean(), 4),
    "events_in_window": int((ev["start_week"] >= 0).sum()),
    "events_by_cause": ev.loc[ev["start_week"] >= 0, "cause"].value_counts().to_dict(),
    "suppliers_ever_disrupted": int(ev["supplier_id"].nunique()),
    "supplier_weeks_disrupted_pct": round(100 * snap["active_disruption"].mean(), 2),
    "feature_mean_by_label": lab.groupby(LABEL)[FEATS].mean().round(3).T.to_dict(),
    "feature_corr_with_label": lab[FEATS].corrwith(lab[LABEL].astype(float)).round(3).to_dict(),
    "facility_stockout_weeks_pct": round(100 * (inv["fill_rate"] < 0.999).mean(), 2),
    "median_days_of_cover_by_type": inv.groupby("entity_type")["days_of_cover"].median().round(2).to_dict(),
}
(Path(a.out) / "eda_summary.json").write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=2))

# 1. network, laid out by tier; red suppliers were disrupted at least once
layer = {"supplier": 0, "factory": 1, "warehouse": 2, "distributor": 3, "customer": 4}
flow = edges[edges["relation"] != "alternative_supplier_for"]
g = nx.DiGraph()
for _, r in flow.iterrows():
    g.add_node(r["src_id"], layer=layer[r["src_type"]])
    g.add_node(r["dst_id"], layer=layer[r["dst_type"]])
    g.add_edge(r["src_id"], r["dst_id"])
pos = nx.multipartite_layout(g, subset_key="layer")
hit = set(ev["supplier_id"])
colors = ["#d62728" if n in hit else ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd", "#8c564b"][g.nodes[n]["layer"]] for n in g]
fig, ax = plt.subplots(figsize=(12, 9))
nx.draw_networkx_edges(g, pos, ax=ax, alpha=0.08, arrows=False, width=0.5)
nx.draw_networkx_nodes(g, pos, ax=ax, node_size=8, node_color=colors)
for name, x in zip(layer, sorted({p[0] for p in pos.values()})):
    ax.text(x, 1.02, name, ha="center", transform=ax.get_xaxis_transform())
ax.set_title("Supply network (flow edges). Red = supplier disrupted at least once", pad=28)
ax.axis("off")
fig.savefig(figs / "network.png", dpi=130, bbox_inches="tight")

# 2. disruptions over time
wk = snap.groupby("week").agg(active=("active_disruption", "sum"), pos_rate=(LABEL, "mean"))
starts = ev[ev["start_week"] >= 0].groupby("start_week").size().reindex(wk.index, fill_value=0)
fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(wk.index, starts, color="#ff7f0e", label="new disruptions")
ax.plot(wk.index, wk["active"], color="#d62728", marker="o", label="suppliers disrupted")
ax.set_xlabel("week")
ax.set_ylabel("suppliers")
ax2 = ax.twinx()
ax2.plot(wk.index, wk["pos_rate"], color="#1f77b4", ls="--", label="label positive rate")
ax2.set_ylabel("positive rate")
fig.legend(loc="upper left", bbox_to_anchor=(0.08, 0.92))
ax.set_title(f"Disruptions per week (label horizon H={man['label_horizon_weeks']})")
fig.savefig(figs / "disruptions_over_time.png", dpi=130, bbox_inches="tight")

# 3. observable features split by future label
fig, axes = plt.subplots(2, 4, figsize=(14, 6))
for ax, f in zip(axes.flat, FEATS):
    ax.boxplot([lab.loc[lab[LABEL] == v, f] for v in (0, 1)], tick_labels=["no", "yes"], showfliers=False)
    ax.set_title(f, fontsize=9)
fig.suptitle("Features at week t vs. 'disruption starts within H weeks' label")
fig.tight_layout()
fig.savefig(figs / "features_by_label.png", dpi=130, bbox_inches="tight")

# 4. inventory health
fig, axes = plt.subplots(1, 2, figsize=(12, 4))
inv.groupby(["week", "entity_type"])["days_of_cover"].median().unstack().plot(ax=axes[0])
axes[0].set_title("Median days of cover")
(inv.assign(stockout=inv["fill_rate"] < 0.999).groupby(["week", "entity_type"])["stockout"].mean()
    .unstack().plot(ax=axes[1]))
axes[1].set_title("Share of facilities short of demand")
fig.savefig(figs / "inventory.png", dpi=130, bbox_inches="tight")
print(f"\nfigures -> {figs}")
