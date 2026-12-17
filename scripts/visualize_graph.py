"""Visualise the heterogeneous graph from the saved tensors (not the CSVs), so the pictures also confirm
that node_id / edge_index / edge_attr mappings are right.

    python scripts/visualize_graph.py [--week 12] [--supplier SUP_0007]

Writes to reports/figures/:
  graph_schema.png                     node types, edge types, sizes and feature counts
  snapshot_week_XX.png                 the whole week-XX graph, suppliers coloured by disruption state
  downstream_<supplier>_week_XX.png    everything downstream of one supplier, coloured by fill rate
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
from matplotlib.lines import Line2D

from supplygraph.graph import ALT, NODE_TYPES, load_processed, unscale

COLORS = {"supplier": "#1f77b4", "factory": "#ff7f0e", "warehouse": "#2ca02c", "distributor": "#9467bd",
          "customer": "#8c564b"}
FLOW = ("supplies", "ships_to", "distributes_to", "delivers_to")

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--processed", default="data/processed")
p.add_argument("--week", type=int, default=12)
p.add_argument("--supplier", default="SUP_0007")
p.add_argument("--out", default="reports/figures")
a = p.parse_args()
snaps, meta = load_processed(a.processed)
if not 0 <= a.week < len(snaps):
    raise SystemExit(f"--week must be in 0..{len(snaps) - 1}")
if a.supplier not in meta["node_ids"]["supplier"]:
    raise SystemExit(f"unknown supplier {a.supplier!r}")
g = snaps[a.week]
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
tag = f"week {g.week} ({g.snapshot_date}, {g.split})"

# 1. schema -----------------------------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(14, 5))
xs = {k: 3.2 * i for i, k in enumerate(NODE_TYPES)}
for k in NODE_TYPES:
    ax.text(xs[k], 0, f"{k}\n{g[k].num_nodes} nodes\n{g[k].x.shape[1]} features", ha="center", va="center",
            fontsize=10, bbox=dict(boxstyle="round,pad=0.6", fc=COLORS[k], alpha=0.3))
for s, r, d in g.edge_types:
    e, f = g[s, r, d].edge_index.shape[1], g[s, r, d].edge_attr.shape[1]
    if r == ALT:
        ax.annotate("", xy=(xs[s] + 0.5, 0.55), xytext=(xs[s] - 0.5, 0.55),
                    arrowprops=dict(arrowstyle="<->", connectionstyle="arc3,rad=-0.9"))
        ax.text(xs[s], 1.25, f"{r} (undirected)\nE={e}, {f} edge features", ha="center", fontsize=8)
    elif r.startswith("rev_"):
        ax.annotate("", xy=(xs[d] + 0.9, -0.45), xytext=(xs[s] - 0.9, -0.45),
                    arrowprops=dict(arrowstyle="->", ls="--", color="gray", connectionstyle="arc3,rad=0.35"))
        ax.text((xs[s] + xs[d]) / 2, -1.05, r, ha="center", fontsize=8, color="gray")
    else:
        ax.annotate("", xy=(xs[d] - 0.95, 0.2), xytext=(xs[s] + 0.95, 0.2), arrowprops=dict(arrowstyle="->", lw=1.5))
        ax.text((xs[s] + xs[d]) / 2, 0.35, f"{r}\nE={e}, {f} edge feat.", ha="center", fontsize=8)
ax.set_xlim(-1.5, xs["customer"] + 1.5)
ax.set_ylim(-1.4, 1.8)
ax.axis("off")
ax.set_title("HeteroData schema per weekly snapshot (dashed = reverse edges for upstream message passing)")
fig.savefig(out / "graph_schema.png", dpi=130, bbox_inches="tight")

# graph rebuilt from tensors ------------------------------------------------------------------------
G = nx.DiGraph()
for k in NODE_TYPES:
    G.add_nodes_from((i, {"type": k, "layer": NODE_TYPES.index(k)}) for i in g[k].node_id)
for s, r, d in g.edge_types:
    if r in FLOW:
        share = unscale(g, meta, s, "share", (s, r, d))
        ei = g[s, r, d].edge_index.numpy()
        G.add_edges_from((g[s].node_id[i], g[d].node_id[j], {"share": w}) for i, j, w in zip(*ei, share))
active = dict(zip(g["supplier"].node_id, unscale(g, meta, "supplier", "active_disruption") > 0.5))
future = dict(zip(g["supplier"].node_id, (g["supplier"].y * g["supplier"].label_mask).numpy() > 0))

# 2. whole snapshot ---------------------------------------------------------------------------------
pos = nx.multipartite_layout(G, subset_key="layer")
fig, ax = plt.subplots(figsize=(13, 9))
nx.draw_networkx_edges(G, pos, ax=ax, arrows=False, alpha=0.12,
                       width=[0.2 + 1.5 * G.edges[e]["share"] for e in G.edges])
colors = ["#d62728" if active.get(n) else COLORS[G.nodes[n]["type"]] for n in G]
nx.draw_networkx_nodes(G, pos, ax=ax, node_size=10, node_color=colors)
ring = [n for n, v in future.items() if v]
nx.draw_networkx_nodes(G, pos, nodelist=ring, ax=ax, node_size=40, node_color="none", edgecolors="black", linewidths=0.8)
ax.legend(handles=[Line2D([], [], marker="o", ls="", color=c, label=k) for k, c in COLORS.items()]
          + [Line2D([], [], marker="o", ls="", color="#d62728", label="supplier disrupted now"),
             Line2D([], [], marker="o", ls="", mfc="none", mec="black", label="label = 1 (disruption ahead)")],
          loc="lower center", ncol=4, fontsize=8, bbox_to_anchor=(0.5, -0.08))
ax.set_title(f"Snapshot {tag}: {sum(active.values())} suppliers disrupted, {len(ring)} with label 1. "
             "Edge width = order share")
ax.axis("off")
fig.savefig(out / f"snapshot_week_{g.week:02d}.png", dpi=130, bbox_inches="tight")

# 3. downstream of one supplier ---------------------------------------------------------------------
sub = G.subgraph({a.supplier} | nx.descendants(G, a.supplier))
fill = {}
for k in NODE_TYPES[1:]:
    fill.update(zip(g[k].node_id, unscale(g, meta, k, "fill_rate")))
cover = {}
for k in ("factory", "warehouse", "distributor"):
    cover.update(zip(g[k].node_id, np.expm1(unscale(g, meta, k, "log_days_of_cover"))))
pos = nx.multipartite_layout(sub, subset_key="layer")
fig, ax = plt.subplots(figsize=(13, 8))
nx.draw_networkx_edges(sub, pos, ax=ax, arrows=True, arrowsize=6, alpha=0.3,
                       width=[0.3 + 2 * sub.edges[e]["share"] for e in sub.edges])
others = [n for n in sub if n != a.supplier]
nodes = nx.draw_networkx_nodes(sub, pos, nodelist=others, ax=ax, node_size=60, cmap="RdYlGn", vmin=0.5, vmax=1.0,
                               node_color=[fill[n] for n in others])
nx.draw_networkx_nodes(sub, pos, nodelist=[a.supplier], ax=ax, node_size=160, node_shape="s",
                       node_color="#d62728" if active[a.supplier] else COLORS["supplier"])
nx.draw_networkx_labels(sub, pos, ax=ax, font_size=7, labels={
    n: f"{n}\n{cover[n]:.0f} days" if n in cover else n for n in sub if sub.nodes[n]["type"] != "customer"})
fig.colorbar(nodes, ax=ax, label="fill rate this week", shrink=0.6)
n_cust = sum(sub.nodes[n]["type"] == "customer" for n in sub)
ax.set_title(f"Downstream of {a.supplier} ({'DISRUPTED' if active[a.supplier] else 'normal'}), {tag}: "
             f"{len(sub) - 1} nodes, {n_cust} customers. Labels show days of cover")
ax.axis("off")
fig.savefig(out / f"downstream_{a.supplier}_week_{g.week:02d}.png", dpi=130, bbox_inches="tight")
print(f"figures -> {out}: graph_schema.png, snapshot_week_{g.week:02d}.png, downstream_{a.supplier}_week_{g.week:02d}.png")
