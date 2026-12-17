"""Phase 9 end-to-end check against a RUNNING stack (API + database + optional Vite frontend).

Calls every API endpoint, compares answers with the files and models on disk, stores one simulation run and
reads it back, checks input validation, and (with --frontend) that the dashboard and its /api proxy respond.

    uv run uvicorn supplygraph.api.app:app --port 8000          # with DATABASE_URL for PostgreSQL
    cd frontend && npm run dev                                   # optional
    uv run python scripts/e2e_check.py --frontend http://127.0.0.1:5173

Writes one row to the simulation_runs table; nothing else.
"""
from __future__ import annotations

import argparse
import json
import sys

import httpx
import pandas as pd

from supplygraph.graph import load_processed
from supplygraph.inference import load_model, risk_table

p = argparse.ArgumentParser()
p.add_argument("--api", default="http://127.0.0.1:8000")
p.add_argument("--frontend", default=None, help="Vite URL, e.g. http://127.0.0.1:5173")
p.add_argument("--model", default="artifacts/temporal/hgt_gru/seed_0/model.pt")
a = p.parse_args()

api = httpx.Client(base_url=a.api, timeout=120)
results: list[bool] = []


def check(name: str, ok: bool, detail: str = "") -> None:
    results.append(bool(ok))
    print(f"  [{'PASS' if ok else 'FAIL'}] {name}" + (f"  ({detail})" if detail else ""))


def get(path: str, **params):
    r = api.get(path, params=params)
    r.raise_for_status()
    return r.json()


try:
    health = get("/health")
except httpx.HTTPError as e:
    sys.exit(f"API not reachable at {a.api}: {e}")
check("GET /health", health["status"] == "ok" and health["model_loaded"], f"model={health['model']}, db={health['database']}")

edges = pd.read_csv("data/raw/edges.csv")
inv_raw = pd.read_csv("data/raw/inventory_snapshots.csv")
weeks = get("/weeks")
check("GET /weeks", len(weeks) == 52 and weeks[-1]["week"] == 51, f"{len(weeks)} weeks")

summ = get("/graph/summary")
check("GET /graph/summary", summ["node_counts"] == {"supplier": 200, "factory": 30, "warehouse": 40, "distributor": 50, "customer": 200},
      json.dumps(summ["node_counts"]))
net = get("/graph/network", include_alternatives=True)
net_flow = get("/graph/network", include_alternatives=False)
n_alt = int((edges.relation == "alternative_supplier_for").sum())
check("GET /graph/network", len(net["nodes"]) == 520 and len(net["edges"]) == len(edges) and len(net_flow["edges"]) == len(edges) - n_alt,
      f"{len(net['nodes'])} nodes, {len(net['edges'])} edges ({n_alt} alternative)")
node = get("/graph/nodes/FAC_0027")
check("GET /graph/nodes/{id}", node.get("node_id", node.get("id")) == "FAC_0027" or "FAC_0027" in json.dumps(node)[:200])
down = get("/graph/downstream/SUP_0028")
check("GET /graph/downstream/{id}", any(n["id"].startswith("CUS_") for n in down["nodes"]), f"{len(down['nodes'])} nodes")

# GNN risk: the API must give exactly what the model on disk gives
snaps, _ = load_processed("data/processed")
model, ckpt = load_model(a.model)
local = risk_table(model, ckpt, snaps, 48)
remote = get("/risk", week=48, horizon=3, top=200)
api_ids = [r["supplier_id"] for r in remote["rows"]]
api_p = {r["supplier_id"]: r["risk"]["h3"] for r in remote["rows"]}
same = api_ids[:20] == local.supplier_id.head(20).tolist() and all(abs(api_p[s] - v) < 1e-4 for s, v in zip(local.supplier_id, local.risk_h3))
check("GET /risk = local inference on the same checkpoint", same, f"top: {api_ids[0]} {api_p[api_ids[0]]:.4f}")
one = get(f"/risk/{api_ids[0]}", week=48)
leak = [k for row in one["observed_history"] for k in row if "label" in k]
check("GET /risk/{id} returns no label columns", one["gnn_prediction"]["rank_among_suppliers"] == 1 and not leak)
trend = get(f"/risk/{api_ids[0]}/trend", to_week=48)
check("GET /risk/{id}/trend", len(json.dumps(trend)) > 100, f"{len(trend.get('points', trend.get('rows', [])))} points")

an = get("/analytics/nodes", node_type="supplier", sort_by="demand_exposure_units", limit=5)
check("GET /analytics/nodes", len(an["rows"] if isinstance(an, dict) else an) == 5)
check("GET /analytics/summary", bool(get("/analytics/summary")))

inv = get("/inventory", week=51, limit=1000)
rows = inv["rows"] if isinstance(inv, dict) else inv
doc = [r["days_of_cover"] for r in rows]
check("GET /inventory matches raw week-51 stock", len(rows) == int((inv_raw.week == 51).sum()) and doc == sorted(doc),
      f"{len(rows)} facilities, lowest {rows[0]['entity_id']} {doc[0]:.1f} days")
hist = get(f"/inventory/{rows[0]['entity_id']}", to_week=51)
check("GET /inventory/{id}", len(json.dumps(hist)) > 100)

# simulation: store, list, read back
body = {"supplier_id": "SUP_0028", "week": 51, "severity": 1.0, "duration_days": 56, "horizon_days": 84}   # demo scenario
r = api.post("/simulations", json=body)
sim = r.json()
dis = sim["deterministic_simulation"]["summary"]["disrupted"]
check("POST /simulations (201), demo scenario has impact", r.status_code == 201 and dis["facility_unserved_units_reachable"] > 0,
      f"run {sim.get('id')}: disrupted facility unserved {dis['facility_unserved_units_reachable']}, first stockout day {dis['first_stockout_day_reachable']}")
check("simulation keeps GNN prediction separate", "gnn_prediction" in sim and "risk" not in sim["deterministic_simulation"])
back = get(f"/simulations/{sim['id']}")
check("GET /simulations/{id} == POST response", back == sim)
check("GET /simulations lists the run", any(x["id"] == sim["id"] for x in get("/simulations", limit=50)))

# validation and error handling
bad = {
    "unknown supplier": ("post", "/simulations", {"supplier_id": "SUP_9999"}),
    "severity > 1": ("post", "/simulations", {"supplier_id": "SUP_0028", "severity": 1.5}),
    "unexpected field": ("post", "/simulations", {"supplier_id": "SUP_0028", "foo": 1}),
    "malformed id": ("get", "/risk/ABC", None),
    "week out of range": ("get", "/risk?week=99", None),
    "unknown node": ("get", "/graph/nodes/XYZ_1", None),
}
for name, (m, path, payload) in bad.items():
    rr = api.post(path, json=payload) if m == "post" else api.get(path)
    check(f"rejects {name}", 400 <= rr.status_code < 500, f"{rr.status_code}: {str(rr.json().get('detail'))[:70]}")

mm = get("/metrics/models")
check("GET /metrics/models = artifacts/metrics/metrics.json",
      json.dumps(mm, sort_keys=True).find(json.dumps(json.load(open("artifacts/metrics/metrics.json"))["runs"][0]["test"]["pr_auc"])) >= 0)
tm = get("/metrics/temporal")
check("GET /metrics/temporal", "paired_hgt_gru_vs_hgt_only" in json.dumps(tm))
docs = api.get("/openapi.json").json()
check("Swagger /openapi.json documents all routes", len(docs["paths"]) >= 17, f"{len(docs['paths'])} paths")

if a.frontend:
    fe = httpx.Client(base_url=a.frontend, timeout=60)
    html = fe.get("/").text
    check("frontend serves the dashboard", "SupplyGraph Intelligence" in html)
    check("frontend /api proxy reaches the API", fe.get("/api/health").json()["status"] == "ok")

print(f"\n{sum(results)}/{len(results)} end-to-end checks passed")
sys.exit(0 if all(results) else 1)
