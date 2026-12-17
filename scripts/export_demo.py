"""Export real API responses to static JSON for the online demo (Vercel / any static host).

Static hosts cannot run PyTorch, so this runs the real FastAPI app in-process with the trained model and saves
the responses the dashboard requests, for the latest snapshot week. The demo build of the frontend
(`npm run build:demo`) reads these files instead of calling the API. Nothing here is mocked.

    uv run python scripts/export_demo.py            # -> frontend/public/demo/
"""
from __future__ import annotations

import json
import re
import shutil
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

from supplygraph.api.app import create_app
from supplygraph.api.state import Settings

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "frontend" / "public" / "demo"
PLAY_WEEKS = 12          # GNN live "Play weeks" covers the last 12 weeks
N_SIM = 20               # precomputed simulations: the most exposed suppliers at default settings


def key(path: str) -> str:
    """Same rule as demoKey() in frontend/src/api.ts: path + query -> safe file name."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", path.lstrip("/")) + ".json"


def main() -> None:
    db = Path(tempfile.mkdtemp()) / "demo.sqlite"
    shutil.rmtree(OUT, ignore_errors=True)
    OUT.mkdir(parents=True)
    with TestClient(create_app(Settings(database_url=f"sqlite:///{db.as_posix()}"))) as c:
        def get(path: str) -> dict | list:
            r = c.get(path)
            assert r.status_code == 200, (path, r.status_code, r.text[:200])
            (OUT / key(path)).write_text(r.text, encoding="utf-8")
            return r.json()

        weeks = get("/weeks")
        week = max(w["week"] for w in weeks if w["scoreable_by_model"])
        # the demo serves one snapshot week; the header selector then offers only that week
        (OUT / key("/weeks")).write_text(json.dumps([w for w in weeks if w["week"] == week]), encoding="utf-8")
        for p in ("/health", "/graph/summary", "/analytics/summary", "/metrics/models", "/metrics/temporal",
                  "/graph/network?include_alternatives=false", "/graph/network?include_alternatives=true",
                  "/analytics/nodes?node_type=supplier&sort_by=demand_exposure_units&limit=1000",
                  f"/risk?week={week}&top=200", f"/inventory?week={week}&limit=8", f"/inventory?week={week}&limit=1000"):
            get(p)
        for h in (1, 2, 3):
            get(f"/risk?week={week}&horizon={h}&top=200")
        for t in ("factory", "warehouse", "distributor"):
            get(f"/inventory?week={week}&entity_type={t}&limit=1000")

        net = get("/graph/network?include_alternatives=false")
        for n in net["nodes"]:
            get(f"/graph/nodes/{n['id']}")
            if not n["id"].startswith("CUS"):             # customers have nothing downstream (API answers 422)
                get(f"/graph/downstream/{n['id']}")
        for r in get(f"/inventory?week={week}&limit=1000")["rows"]:
            get(f"/inventory/{r['entity_id']}?to_week={week}")
        suppliers = [r["supplier_id"] for r in get(f"/risk?week={week}&top=200")["rows"]]
        first = min(w["week"] for w in weeks if w["scoreable_by_model"])
        for s in suppliers:
            get(f"/risk/{s}?week={week}&history_weeks=8")
            get(f"/risk/{s}/trend?to_week={week}")
            for w in range(max(first, week - PLAY_WEEKS + 1), week + 1):
                get(f"/gnn/trace/{s}?week={w}")

        exposed = [r["node_id"] for r in get("/analytics/nodes?node_type=supplier&sort_by=demand_exposure_units&limit=1000")[:N_SIM]]
        runs = [{"supplier_id": s, "week": week, "severity": 1.0} for s in reversed(exposed)]
        runs.append({"supplier_id": "SUP_0028", "week": week, "severity": 1.0, "duration_days": 56, "horizon_days": 84})
        for body in runs:
            r = c.post("/simulations", json=body)
            assert r.status_code == 201, (body, r.text[:200])
            sim, i = r.json(), r.json()["inputs"]
            (OUT / key(f"/simulations/{sim['id']}")).write_text(r.text, encoding="utf-8")
            run_key = f"/sim/{i['supplier_id']}/{i['week']}/{i['severity']:g}/{i['duration_days']}/{i['horizon_days']}"
            (OUT / key(run_key)).write_text(r.text, encoding="utf-8")
        get("/simulations?limit=15")

    files = list(OUT.iterdir())
    print(f"week {week}: {len(files)} files, {sum(f.stat().st_size for f in files) / 1e6:.1f} MB -> {OUT}")


if __name__ == "__main__":
    main()
