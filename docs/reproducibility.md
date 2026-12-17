# Reproducibility

Everything in this project can be rebuilt from `configs/default.toml` and the code. `data/` is git-ignored for that
reason; the trained models in `artifacts/` are committed for convenience and can be rebuilt the same way.

## 1. Environment

| component | version used | notes |
|---|---|---|
| OS | Windows 11 (also expected to work on Linux/macOS) | |
| Python | 3.12 (via `uv`) | `requires-python >=3.11,<3.13`; PyTorch Geometric did not support 3.14 at the time |
| uv | 0.13 | creates `.venv` from `pyproject.toml` + `uv.lock` (exact pinned versions) |
| PyTorch | 2.15.0+cpu | CPU wheels from the PyTorch index (set in `pyproject.toml`) |
| PyTorch Geometric | 2.8.1 | |
| scikit-learn / XGBoost | 1.10.0 / 3.4.1 | |
| Node.js / npm | 24.21 / 11.19 | frontend only; exact versions in `frontend/package-lock.json` |
| Docker | any recent | for PostgreSQL 17 (`docker-compose.yml`) |

Each checkpoint stores the Python and library versions it was trained with, and the SHA-256 of every raw file.

## 2. Full rebuild

```
uv sync                                          # install exact versions from uv.lock
uv run python scripts/generate_data.py           # Phase 1: data/raw (seed 42)
uv run python scripts/validate_data.py           # 34 checks
uv run python scripts/explore_data.py            # EDA summary + figures
uv run python scripts/build_graph.py             # Phase 2: data/processed + graph analytics (50 checks)
uv run python scripts/visualize_graph.py         # graph figures
uv run python scripts/train.py                   # Phases 3-5: baselines, HGT search + 3 seeds, 6 temporal variants x 3 seeds
uv run python scripts/evaluate.py                # Phases 3-4 metrics + reports/experiment_report.md
uv run python scripts/evaluate_temporal.py       # Phase 5 metrics + reports/temporal_report.md
uv run python scripts/audit.py                   # 39 consistency and leakage checks
uv run pytest -q                                 # 98 tests
```

Robustness study (optional, about 1 hour on CPU; does not change the headline results):

```
bash scripts/run_scenario.sh strong_signal configs/scenario_strong_signal.toml
bash scripts/run_scenario.sh seed_7 configs/default.toml 7
bash scripts/run_scenario.sh seed_123 configs/default.toml 123
uv run python scripts/robustness.py          # cached per section in artifacts/robustness; --force recomputes
```

`robustness.py` also writes `artifacts/temporal/hgt_gru/seed_0/calibration.json`, which the API uses for the
`calibrated` risk values. The low-stock section generates `data/scenarios/low_stock` itself if it is missing.

`train.py` accepts `--models baseline hgt temporal` to run parts. On the author's laptop (CPU only), the
temporal models took about 6 minutes; the full test suite about 30 seconds.

## 3. What is deterministic

* **Data:** one `numpy` generator seeded from the config. Regenerating seed 42 gives byte-identical files
  (verified in Phase 9: 10/10 SHA-256 matches). `manifest.json` records the hashes.
* **Training:** `set_seed` fixes Python, NumPy and PyTorch seeds and turns on
  `torch.use_deterministic_algorithms`; snapshot order uses a seeded generator; CPU execution. Retraining reproduced identical weights and metrics in Phases 3, 4 and 5.
* **Evaluation:** the bootstrap uses a fixed seed.
* **Audit:** `scripts/audit.py` re-runs every checkpoint on the processed data and checks the outputs equal the
  saved test predictions (tolerance 1e-5) and that the metric files equal metrics recomputed from them.

On a different CPU or library version, floating-point results may differ in the last digits; the audit will then
report which checkpoints no longer match.

## 4. Changing the experiment

* Another dataset: `uv run python scripts/generate_data.py --seed 7 --out data/raw_seed7`, then point the later
  scripts at it (`build_graph.py --raw ... --out ...`, then `--raw`/`--processed`/`--out` on `train.py`
  and `--processed`/`--artifacts` on the evaluation scripts; each script has `--help`).
* Any config change (sizes, horizon, split, disruption weights) gives a different but reproducible dataset.
  `check_split` refuses splits without a purge gap of at least the label horizon.
* Trained artifacts are tied to the data hash: evaluation and the API refuse checkpoints trained on other data,
  so stale models cannot be served by mistake.

## 5. Serving stack

```
docker compose up -d db                                   # PostgreSQL 17 on 127.0.0.1:5432
DATABASE_URL=postgresql+psycopg://supplygraph:supplygraph-dev@localhost:5432/supplygraph \
  uv run uvicorn supplygraph.api.app:app --port 8000
cd frontend && npm ci && npm run dev                      # http://localhost:5173
uv run python scripts/e2e_check.py --frontend http://127.0.0.1:5173    # 28 checks
```

The database password in `docker-compose.yml` is a local development placeholder (`POSTGRES_PASSWORD` can
override it). Do not expose this setup to a network.

## 6. Static online demo

`uv run python scripts/export_demo.py` runs the real FastAPI app in-process (temporary SQLite database) and saves the responses the dashboard requests for the latest scoreable week to `frontend/public/demo/`. `npm run build:demo` builds the frontend with `VITE_DEMO=1`, which reads those files instead of calling `/api`. The export is deterministic for a given data set and checkpoint, apart from the simulation run timestamps. `vercel.json` sets the build for Vercel.

## 7. Hosted deployment

The backend runs on Render from `render.yaml` (Docker, free plan). `docker build -t supplygraph-api .` and `docker run --memory 512m -p 8001:8000 supplygraph-api` reproduce it locally. The Vercel frontend is built with `npm run build:live` (`VITE_API_URL` in `frontend/.env.live`). `CORS_ORIGINS` on the backend must list the frontend's address.
