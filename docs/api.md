# API documentation

FastAPI service in `src/supplygraph/api/`. Interactive Swagger UI: **http://127.0.0.1:8000/docs**
(OpenAPI JSON at `/openapi.json`, ReDoc at `/redoc`).

```
docker compose up -d db
DATABASE_URL=postgresql+psycopg://supplygraph:supplygraph-dev@localhost:5432/supplygraph \
  uv run uvicorn supplygraph.api.app:app --port 8000
```

Without `DATABASE_URL` the API stores simulation runs in `artifacts/api.sqlite`.

## Principles

* **Inference only.** Data, graph snapshots, analytics and the checkpoint are loaded once at start-up. No
  endpoint trains or changes a model.
* **Safe loading.** Checkpoints are read with `torch.load(weights_only=True)`. The API refuses a checkpoint whose
  recorded raw-data hashes differ from the loaded data; model endpoints then answer 503 and the rest still work.
* **Provenance in every answer.** Model outputs carry `kind: "gnn_prediction"` and a `meaning` string;
  simulation answers put `deterministic_simulation` and `gnn_prediction` in separate blocks.
* **No labels leave the API.** Supplier history returns only observed columns from the data dictionary.

## Configuration (environment variables)

| variable | default |
|---|---|
| `DATABASE_URL` | `sqlite:///artifacts/api.sqlite` |
| `SUPPLYGRAPH_MODEL` | `artifacts/temporal/hgt_gru/seed_0/model.pt` |
| `SUPPLYGRAPH_RAW_DIR` / `SUPPLYGRAPH_PROCESSED_DIR` / `SUPPLYGRAPH_ARTIFACTS_DIR` | `data/raw` / `data/processed` / `artifacts` |
| `SUPPLYGRAPH_CONFIG` | `configs/default.toml` |

## Endpoints

`?` = optional query parameter. Weeks are 0-51; the default is the latest week.

| method | path | query | description |
|---|---|---|---|
| GET | `/health` | | status, data hash, model loaded, database kind |
| GET | `/weeks` | | snapshot weeks with date, split and `scoreable_by_model` (false for weeks before the model's first full window) |
| GET | `/graph/summary` | | node and edge counts, date range |
| GET | `/graph/network` | include_alternatives? | all nodes and edges for drawing the network |
| GET | `/graph/nodes/{node_id}` | | static attributes, NetworkX metrics, upstream and downstream partners |
| GET | `/graph/downstream/{node_id}` | | everything reachable downstream, with the connecting flow edges |
| GET | `/risk` | week?, horizon?, top? | supplier risk ranking (GNN), sorted by the chosen horizon |
| GET | `/risk/{supplier_id}` | week?, history_weeks? | one supplier: GNN risk and rank, plus observed features of preceding weeks |
| GET | `/risk/{supplier_id}/trend` | from_week?, to_week? | GNN risk over a range of weeks (each week uses only snapshots up to it) |
| GET | `/gnn/trace/{supplier_id}` | week? | One real forward pass for one supplier: input features, per-type encoding, HGT output, GRU memory per week, probabilities, and each in-neighbour's occlusion influence (messages removed, model re-run). Same probabilities as `/risk` |
| GET | `/analytics/nodes` | node_type?, sort_by?, limit? | NetworkX metrics per node |
| GET | `/analytics/summary` | | most exposed suppliers, single points of failure, suppliers without alternatives |
| GET | `/inventory` | week?, entity_type?, max_days_of_cover?, limit? | observed stock, days of cover, status, upstream GNN risk |
| GET | `/inventory/{entity_id}` | from_week?, to_week? | stock history of one facility |
| POST | `/simulations` | | run normal / disrupted / mitigated scenarios and store the run (201) |
| GET | `/simulations` | supplier_id?, limit?, offset? | stored runs, newest first |
| GET | `/simulations/{run_id}` | | one stored run (identical to the POST response) |
| GET | `/metrics/models` | | Phase 3-4 validation and test metrics (offline evaluation) |
| GET | `/metrics/temporal` | | Phase 5 metrics by horizon, mean ± std over seeds, paired comparison |

Status thresholds for inventory: **critical** ≤ 7 days of cover, **watch** ≤ 14 days.

## Errors

| status | when | example `detail` |
|---|---|---|
| 404 | unknown id or run | `unknown node 'SUP_9999'` |
| 422 | invalid input (Pydantic or domain check) | `week must be in 0..51`, or a list of field errors |
| 503 | model not loaded or trained on other data | `GNN model unavailable: ...` |
| 500 | unexpected error (logged on the server) | `internal error` |

## Examples (real responses, trimmed)

### `GET /health`
```json
{"status": "ok", "weeks": 52, "suppliers": 200,
 "data_sha256": "b89ed483136e39a19314f425c28822fb01c518452bb17808bb8c84be8174eebd",
 "model_loaded": true, "model": "hgt_gru seed 0", "model_error": null, "database": "postgresql"}
```

### `GET /risk?week=48&top=1`
```json
{"kind": "gnn_prediction", "week": 48, "snapshot_date": "2025-12-14", "model": "hgt_gru seed 0",
 "horizons": [1, 2, 3],
 "thresholds": {"h1": 0.5512, "h2": 0.5903, "h3": 0.5618},
 "meaning": "estimated probability that the supplier STARTS a disruption within h weeks after the snapshot (learned from synthetic data; weak signal ...). Raw values are not calibrated: compare ranks. 'calibrated', where present, is Platt-scaled on validation weeks. Not an input to the deterministic simulation.",
 "rows": [
   {"supplier_id": "SUP_0191", "rank": 1, "risk": {"h1": 0.5719, "h2": 0.6092, "h3": 0.5861}, "flag": {"h1": 1, "h2": 1, "h3": 1},
    "calibrated": {"h1": 0.0692, "h2": 0.1451, "h3": 0.1935}}]}
```

### `GET /inventory?week=51&limit=1`
```json
{"week": 51, "snapshot_date": "2026-01-04", "status_rule": "critical <= 7.0 days of cover, watch <= 14.0",
 "note": "upstream_gnn_risk is model-derived (uncalibrated GNN probabilities weighted by supply dependency); compare facilities with upstream_risk_percentile",
 "counts": {"ok": 105, "watch": 15},
 "rows": [{"entity_id": "FAC_0018", "entity_type": "factory", "on_hand_end_units": 467.45,
           "avg_daily_demand_units": 58.18, "days_of_cover": 8.04, "fill_rate": 1.0,
           "status": "watch", "upstream_gnn_risk": 0.5401, "upstream_risk_percentile": 87.9}]}
```

### `POST /simulations`
Request (`supplier_id` must match `SUP_\d{4}`; `0 < severity ≤ 1`; durations 1-365 days; unknown fields are
rejected):
```json
{"supplier_id": "SUP_0028", "week": 51, "severity": 1.0, "duration_days": 56, "horizon_days": 84}
```
Response (201), top-level keys `id, created_at, inputs, deterministic_simulation, gnn_prediction`:
```json
{"id": 1,
 "inputs": {"supplier_id": "SUP_0028", "week": 51, "severity": 1.0, "duration_days": 56, "horizon_days": 84, "kind": "complete"},
 "deterministic_simulation": {
   "kind": "deterministic_simulation",
   "supplier": {"demand_units_per_week": 1076.1, "capacity_units_per_week": 1252.24,
                "capacity_during_disruption_units_per_week": 0.0, "supply_lost_share": 1.0, "utilisation_normal": 0.859},
   "reachable_downstream": {"factory": ["..."], "warehouse": ["..."], "distributor": ["..."], "customer": ["..."]},
   "summary": {
     "normal":    {"facility_unserved_units_reachable": 0.0, "customer_unmet_units": 0.0, "first_stockout_day_reachable": null, "...": "..."},
     "disrupted": {"facility_unserved_units_reachable": 1464.69, "customer_unmet_units": 0.0, "stocked_nodes_stocking_out_reachable": 1, "first_stockout_day_reachable": 60, "customer_service_level": 1.0},
     "mitigated": {"facility_unserved_units_reachable": 92.935, "first_stockout_day_reachable": 69, "...": "..."},
     "impact_facility_unserved_units_reachable": 1464.69, "recovered_facility_unserved_units_reachable": 1371.755},
   "nodes": [{"node_id": "FAC_0027", "node_type": "factory", "dependency_share": 0.3629,
              "exposure_units_per_week": 1075.3, "on_hand_units": 7137.8, "daily_consumption_units": 423.3,
              "static_days_of_cover": 16.86, "analytic_days_to_stockout": 46.47,
              "stockout_day_disrupted": 60.0, "unmet_units_disrupted": 1464.69,
              "stockout_day_mitigated": 69.0, "unmet_units_mitigated": 92.93, "...": "..."}],
   "alternatives": [{"factory_id": "FAC_0028", "candidate_id": "SUP_0084", "compatibility": "qualified_alternative",
                     "spare_capacity_units_per_week": 3.50, "lead_time_days": 6.0, "cost_vs_primary": 0.98,
                     "score": 1.0, "allocated_units_per_week": 0.78, "...": "..."}],
   "inventory_trajectories": {"normal": {"FAC_0027": ["... one value per day ..."]}, "disrupted": {}, "mitigated": {}},
   "assumptions": ["demand = customer orders of the snapshot week, constant over the horizon", "... 9 in total ..."]},
 "gnn_prediction": {"available": true, "model": "hgt_gru seed 0", "week": 51,
                    "risk": {"h1": 0.5459, "h2": 0.5647, "h3": 0.5414}, "flag": {"h1": 0, "h2": 0, "h3": 0},
                    "rank_among_suppliers": 58, "n_suppliers": 200, "meaning": "..."}}
```

### Validation error
```
POST /simulations {"supplier_id": "SUP_0028", "severity": 1.5}
422 {"detail": [{"type": "less_than_equal", "loc": ["body", "severity"],
                 "msg": "Input should be less than or equal to 1", "input": 1.5, "ctx": {"le": 1.0}}]}
```

## Testing the API

* `uv run pytest tests/test_api.py -q`: 25 integration tests on a small generated dataset with a really trained
  tiny checkpoint and SQLite (nothing mocked).
* `uv run python scripts/e2e_check.py --frontend http://127.0.0.1:5173`: 28 checks against the running stack.
