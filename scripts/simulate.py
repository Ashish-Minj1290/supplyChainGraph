"""What-if: disrupt one supplier and compare normal, disrupted and mitigated (alternative suppliers) scenarios.

    python scripts/simulate.py --supplier SUP_0028 [--week 51] [--severity 1.0] [--duration-days 56] [--horizon-days 84]

Two clearly separated outputs:
  DETERMINISTIC SIMULATION  - flow arithmetic on the network (src/supplygraph/simulation.py): no learning,
                              no randomness; same inputs give the same numbers. It assumes the disruption happens.
  GNN PREDICTION            - probability from the trained temporal GNN (inference only) that this supplier
                              starts a disruption within h weeks of the snapshot. It is NOT used by the simulation.
Writes reports/simulation/<supplier>_w<week>_s<severity>_d<days>.{json,nodes.csv,alternatives.csv,png}.
"""
import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from supplygraph.generator import load_config
from supplygraph.simulation import ASSUMPTIONS, SCENARIOS, STOCKED, load_network, simulate

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--supplier", required=True)
p.add_argument("--week", type=int, help="snapshot week the simulation starts from (default: last)")
p.add_argument("--severity", type=float, default=1.0, help="share of capacity lost: 1.0 = complete, <1 = partial")
p.add_argument("--duration-days", type=int)
p.add_argument("--horizon-days", type=int)
p.add_argument("--raw", default="data/raw")
p.add_argument("--processed", default="data/processed")
p.add_argument("--model", default="artifacts/temporal/hgt_gru/seed_0/model.pt", help="GNN for the risk block")
p.add_argument("--config", default="configs/default.toml")
p.add_argument("--out", default="reports/simulation")
a = p.parse_args()

cfg = load_config(a.config)["simulation"]
net = load_network(a.raw)
week = int(net["inventory_snapshots"]["week"].max()) if a.week is None else a.week
try:
    r = simulate(net, a.supplier, week, a.severity, a.duration_days or cfg["duration_days"], cfg, a.horizon_days)
except ValueError as e:
    raise SystemExit(f"invalid input: {e}")
inp = r["inputs"]

# GNN probability (separate; skipped with a reason if unavailable) -----------------------------------------
gnn = {"available": False}
if Path(a.model).exists():
    from supplygraph.graph import load_processed
    from supplygraph.inference import describe_supplier, load_model, risk_table
    snaps, meta = load_processed(a.processed)
    model, ckpt = load_model(a.model)
    if ckpt["raw_sha256"] != meta["raw_sha256"]:
        gnn["reason"] = "model was trained on different data"
    else:
        try:
            gnn = {"available": True, **describe_supplier(risk_table(model, ckpt, snaps, week), ckpt, a.supplier)}
        except ValueError as e:
            gnn["reason"] = str(e)
else:
    gnn["reason"] = f"{a.model} not found (run scripts/train.py --models temporal)"

# save --------------------------------------------------------------------------------------------------
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
stem = out / f"{a.supplier}_w{week}_s{inp['severity']:g}_d{inp['duration_days']}"
r["nodes"].round(4).to_csv(f"{stem}.nodes.csv", index=False)
r["alternatives"].round(4).to_csv(f"{stem}.alternatives.csv", index=False)
alloc = r["alternatives"][r["alternatives"]["allocated_units_per_week"] > 0]
doc = {"inputs": inp,
       "deterministic_simulation": {
           "kind": "deterministic network flow simulation - assumes the disruption happens",
           "supplier": r["supplier"], "reachable_downstream": r["reachable"], "summary": r["summary"],
           "files": {"nodes": f"{stem}.nodes.csv", "alternatives": f"{stem}.alternatives.csv"},
           "assumptions": ASSUMPTIONS},
       "gnn_prediction": gnn}
Path(f"{stem}.json").write_text(json.dumps(doc, indent=2, default=float))

# figure ------------------------------------------------------------------------------------------------
n = r["nodes"]
top = n[n["node_type"].isin(STOCKED)].nlargest(4, "dependency_share")
fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), gridspec_kw={"width_ratios": [2, 1]})
days = np.arange(inp["horizon_days"] + 1)
for color, (_, nd) in zip(plt.cm.tab10.colors, top.iterrows()):
    i = r["node_index"][nd["node_id"]]
    for sc, ls in zip(SCENARIOS, (":", "-", "--")):
        axes[0].plot(days, r["trajectories"][sc][:, i], ls=ls, color=color,
                     label=f"{nd['node_id']} ({nd['dependency_share']:.0%} dep.) {sc}")
axes[0].axvspan(0, inp["duration_days"], color="red", alpha=0.06, label="disruption")
axes[0].set(xlabel="days after snapshot", ylabel="on-hand units", title="Inventory of most dependent facilities")
axes[0].legend(fontsize=6, ncol=2)
s = r["summary"]
x = np.arange(len(SCENARIOS))
axes[1].bar(x - 0.2, [s[sc]["facility_unserved_units_reachable"] for sc in SCENARIOS], 0.4, label="facility orders unserved")
axes[1].bar(x + 0.2, [s[sc]["customer_unmet_units"] for sc in SCENARIOS], 0.4, label="customer demand unmet")
axes[1].set(xticks=x, xticklabels=SCENARIOS, ylabel="units over horizon", title="Shortfall by scenario")
axes[1].legend(fontsize=7)
fig.suptitle(f"DETERMINISTIC SIMULATION: {a.supplier} loses {inp['severity']:.0%} capacity for {inp['duration_days']} days "
             f"from week {week}", fontsize=10)
fig.savefig(f"{stem}.png", dpi=130, bbox_inches="tight")

# print -------------------------------------------------------------------------------------------------
sp = r["supplier"]
print("=== DETERMINISTIC SIMULATION (assumes the disruption happens) ===")
print(f"{a.supplier}: {inp['kind']} disruption, {inp['severity']:.0%} of {sp['capacity_units_per_week']:.0f} units/week capacity lost "
      f"for {inp['duration_days']} days, from week {week}; normal demand {sp['demand_units_per_week']:.0f}/week "
      f"(utilisation {sp['utilisation_normal']:.0%}) -> {sp['supply_lost_share']:.0%} of its supply lost; "
      f"horizon {inp['horizon_days']} days")
print("reachable downstream: " + ", ".join(f"{k} {len(v)}" for k, v in r["reachable"].items()))
cols = ["node_id", "dependency_share", "on_hand_units", "daily_consumption_units", "static_days_of_cover",
        "analytic_days_to_stockout", "stockout_day_disrupted", "unmet_units_disrupted", "stockout_day_mitigated",
        "unmet_units_mitigated"]
print(n[n["node_type"].isin(STOCKED)].nlargest(8, "dependency_share")[cols].round(2).to_string(index=False))
print(f"{'scenario':<10} {'facility unserved':>18} {'customer unmet':>15} {'service level':>14} {'facilities out':>15} {'first stockout day':>19}")
for sc in SCENARIOS:
    v = s[sc]
    print(f"{sc:<10} {v['facility_unserved_units_reachable']:>18.1f} {v['customer_unmet_units']:>15.1f} "
          f"{v['customer_service_level']:>14.2%} {v['stocked_nodes_stocking_out_reachable']:>15} {str(v['first_stockout_day_reachable']):>19}")
print(f"alternatives: {len(r['alternatives'])} candidate rows, {len(alloc)} used, "
      f"{alloc['allocated_units_per_week'].sum():.0f} of {r['alternatives'].groupby('factory_id')['lost_units_per_week'].first().sum():.0f} lost units/week re-sourced")
if len(alloc):
    print(alloc[["factory_id", "candidate_id", "compatibility", "spare_capacity_units_per_week", "lead_time_days",
                 "cost_vs_primary", "score", "allocated_units_per_week"]].round(2).to_string(index=False))
print("\n=== GNN PREDICTION (learned probability; NOT an input to the simulation) ===")
if gnn["available"]:
    print(f"{gnn['model']} at week {week}: " + ", ".join(f"P(start within {h[1:]}w) = {v:.3f}" for h, v in gnn["risk"].items())
          + f"; rank {gnn['rank_among_suppliers']}/{gnn['n_suppliers']} at the longest horizon")
else:
    print(f"not available: {gnn['reason']}")
print(f"-> {stem}.json / .nodes.csv / .alternatives.csv / .png")
