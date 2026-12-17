"""Build HeteroData snapshots and NetworkX analytics from the raw CSVs.

    python scripts/build_graph.py [--raw data/raw] [--out data/processed] [--config configs/default.toml]
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

from supplygraph.analytics import node_metrics
from supplygraph.generator import load_config
from supplygraph.graph import build, save, validate_snapshots
from supplygraph.validate import load

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--raw", default="data/raw")
p.add_argument("--out", default="data/processed")
p.add_argument("--config", default="configs/default.toml")
p.add_argument("--reports", default="reports")
a = p.parse_args()

snapshots, meta = build(a.raw, load_config(a.config)["split"])
print(f"Week 0 snapshot ({snapshots[0].snapshot_date}):\n{snapshots[0]}\n")
for k, names in meta["feature_names"].items():
    print(f"  {k:<11} {len(names):>2} node features: {', '.join(names)}")
for r, names in meta["edge_feature_names"].items():
    print(f"  {r:<24} edge features: {', '.join(names)}")

print("\nGraph validation:")
results = validate_snapshots(snapshots, meta, a.raw)
for name, ok, detail in results:
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))
failed = sum(not ok for _, ok, _ in results)
print(f"  {len(results) - failed}/{len(results)} checks passed")
if failed:
    sys.exit("Not saving: graph validation failed")
save(snapshots, meta, a.out)
print(f"\n{len(snapshots)} snapshots -> {a.out}/snapshots.pt, metadata.json")

print("\nSplit (label windows purged):")
for name, (lo, hi) in meta["split"].items():
    sn = [g for g in snapshots if g.split == name]
    y = [g["supplier"].y[g["supplier"].label_mask] for g in sn]
    n, pos = sum(len(v) for v in y), sum(int(v.sum()) for v in y)
    print(f"  {name:<5} weeks {lo:>2}-{hi:<2}  {n:>5} labelled supplier-weeks  {pos:>4} positive ({pos / n:.1%})")

t, _ = load(a.raw)
m = node_metrics(t["edges.csv"], t["customers.csv"])
Path(a.reports).mkdir(exist_ok=True)
m.to_csv(Path(a.reports) / "graph_analytics.csv", index=False)
pd.set_option("display.width", 140)
print(f"\nGraph analytics -> {a.reports}/graph_analytics.csv")
print(m.groupby("node_type", sort=False)[["in_degree", "out_degree", "betweenness", "demand_exposure_units"]]
      .mean().round(3))
print("\nTop 5 suppliers by demand exposure:")
print(m[m["node_type"] == "supplier"].nlargest(5, "demand_exposure_units")
      [["node_id", "out_degree", "downstream_customers", "demand_exposure_units", "n_alternatives"]].to_string(index=False))
spof = m[m["customers_cut_if_removed"] > 0].sort_values("customers_cut_if_removed", ascending=False)
print(f"\nSingle points of failure: {len(spof)} nodes (top 5)")
print(spof.head(5)[["node_id", "node_type", "customers_cut_if_removed", "demand_exposure_units"]].to_string(index=False))
print(f"\nSuppliers with no registered alternative: {(m['n_alternatives'] == 0).sum()}")
