# Architecture

SupplyGraph is an offline machine-learning pipeline (Python scripts that write files) plus an online serving
stack (FastAPI + PostgreSQL + React) that only **reads** those files. Training never happens behind the API.

## 1. Overview

```mermaid
flowchart LR
  subgraph offline["Offline pipeline (scripts/)"]
    CFG[configs/default.toml<br/>seed 42] --> GEN[generate_data.py<br/>Phase 1]
    GEN --> RAW[(data/raw<br/>10 CSV + manifest)]
    RAW --> VAL[validate_data.py]
    RAW --> BG[build_graph.py<br/>Phase 2]
    BG --> PROC[(data/processed<br/>52 HeteroData snapshots)]
    BG --> AN[(reports/graph_analytics.csv<br/>NetworkX)]
    PROC --> TR[train.py<br/>Phases 3-5]
    AN --> TR
    TR --> ART[(artifacts/<br/>baseline, hgt, temporal)]
    ART --> EV[evaluate.py<br/>evaluate_temporal.py]
    EV --> MET[(artifacts/metrics<br/>reports/*.md)]
  end
  subgraph online["Serving stack"]
    API[FastAPI<br/>src/supplygraph/api] --> DB[(PostgreSQL<br/>simulation_runs)]
    WEB[React + Vite dashboard<br/>frontend/] -- /api proxy --> API
  end
  RAW --> API
  PROC --> API
  AN --> API
  ART -- inference only --> API
  MET --> API
```

## 2. Python package `src/supplygraph/`

| module | phase | responsibility |
|---|---|---|
| `generator.py` | 1 | seeded network + weekly simulation + disruption events + labels; writes CSVs and manifest |
| `schema.py` | 1 | data dictionary: every column's type, role and description |
| `validate.py` | 1 | 34 integrity checks on raw data (keys, types, DAG structure, inventory balance, label re-derivation) |
| `graph.py` | 2 | features, train-only scaling, `HeteroData` snapshots, 50-check tensor validator, save/load |
| `analytics.py` | 2 | NetworkX metrics: exposure, downstream reach, betweenness, single points of failure, dependency matrix |
| `metrics.py` | 3 | classification metrics, threshold choice, bootstrap confidence intervals |
| `baseline.py` | 3 | Logistic Regression and XGBoost: datasets, grids, class weights, save/load |
| `hgt.py` | 4 | `HGTClassifier`, training loop with early stopping, checkpoints |
| `temporal.py` | 5 | `TemporalHGT` (shared HGT encoder + GRU + multi-horizon head), windows, horizon labels |
| `train_temporal.py` | 5 | temporal training (imported only by `scripts/train.py`) |
| `inference.py` | 5 | load a checkpoint and score a week; **no training imports** (enforced by a test) |
| `simulation.py` | 6 | deterministic day-by-day flow simulation, three scenarios, alternative ranking |
| `api/state.py` | 7 | loads everything once at start-up, checks data hashes, caches risk per week |
| `api/app.py` | 7 | 17 routes, error handlers, CORS for the dev server |
| `api/schemas.py` | 7 | Pydantic request/response models with validation |
| `api/db.py` | 7 | SQLAlchemy model and helpers for stored simulation runs |

## 3. Scripts `scripts/`

| script | reads | writes |
|---|---|---|
| `generate_data.py` | config | `data/raw/` |
| `validate_data.py` | `data/raw/` | console (exit 1 on failure) |
| `explore_data.py` | `data/raw/` | `reports/eda_summary.json`, figures |
| `build_graph.py` | `data/raw/` | `data/processed/`, `reports/graph_analytics.csv` (refuses to save if validation fails) |
| `visualize_graph.py` | processed graphs | schema / snapshot / downstream figures |
| `train.py` | processed graphs, analytics | `artifacts/baseline`, `artifacts/hgt`, `artifacts/temporal` (never test labels) |
| `evaluate.py` | artifacts | `artifacts/metrics/metrics.json`, `reports/experiment_report.md` |
| `evaluate_temporal.py` | artifacts | `artifacts/metrics/temporal_metrics.json`, `reports/temporal_report.md` |
| `predict.py` | one checkpoint | risk table for one week (inference only) |
| `simulate.py` | raw data | `reports/simulation/` |
| `audit.py` | everything | console: 39 consistency and leakage checks |
| `e2e_check.py` | running API (+ frontend) | console: 28 end-to-end checks; stores one simulation run |

## 4. Artifacts

```
artifacts/
  baseline/<model>__<features>/   model.joblib | model.json, preprocessing.json (features, scaler, params, threshold, data hashes)
  hgt/search.json, hgt/seed_<s>/  model.pt (state dict + metadata + threshold + data hashes + versions), history.csv
  temporal/<variant>/seed_<s>/    model.pt, history.csv
  metrics/                        metrics.json, temporal_metrics.json, test_predictions.csv, temporal_test_predictions.csv
```

Checkpoints hold only tensors and plain containers and are loaded with `torch.load(weights_only=True)`.
Every checkpoint stores the SHA-256 of the raw files it was trained on; evaluation and the API refuse a
mismatch.

## 5. API layer

* `create_app(settings)` builds the app; settings come from environment variables (`SUPPLYGRAPH_RAW_DIR`,
  `SUPPLYGRAPH_PROCESSED_DIR`, `SUPPLYGRAPH_ARTIFACTS_DIR`, `SUPPLYGRAPH_CONFIG`, `SUPPLYGRAPH_MODEL`,
  `DATABASE_URL`).
* `State` is created once in the lifespan handler. If the checkpoint is missing or trained on other data, the
  API still starts: model endpoints answer 503 and everything else works.
* Error mapping: validation errors 422, unknown entities 404, model unavailable 503, unexpected 500 (logged,
  generic message).
* Simulation responses contain two separate blocks: `deterministic_simulation` and `gnn_prediction`.

## 6. Frontend `frontend/`

| file | role |
|---|---|
| `src/api.ts` | typed client for every endpoint; maps network failures, proxy 502/504 and FastAPI 422 details to readable errors |
| `src/hooks.ts` | `useApi` hook: loading / error / data / reload, ignores stale responses |
| `src/theme.ts` | node-type colours, status colours (always with icon and label), scenario styles |
| `src/components/ui.tsx` | Card with provenance badge, loading / empty / error states, tables, badges |
| `src/components/NetworkGraph.tsx` | React Flow graph with tiered layout (barycentre ordering, wrapped tall tiers) |
| `src/pages/*.tsx` | Overview, Network, Supplier risk, Inventory, Simulation, Model evaluation |

Vite proxies `/api` to the FastAPI server, so the browser talks to one origin in development.

## 7. Key design decisions

| decision | reason |
|---|---|
| Synthetic data with hidden causes | no public multi-tier dataset with labels; hidden causes keep the task honest |
| Weekly snapshots, fixed structure | each graph is "as of" one date: simple, testable leakage control |
| HGT over R-GCN/HAN/GCN | typed nodes and relations plus neighbour attention, no hand-made meta-paths |
| GRU over LSTM/attention | short sequences, small data: fewer parameters |
| PR-AUC as main metric | imbalanced labels |
| Simulation separate from GNN | probability vs impact are different questions; mixing them hides assumptions |
| Inference module without training imports | API cannot accidentally train; smaller attack and bug surface |
| PostgreSQL only for simulation runs | the only data created at run time; everything else is reproducible files |
