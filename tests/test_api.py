"""Phase 7 integration tests: the real FastAPI app on a small generated dataset with a really trained
(tiny) temporal checkpoint, real evaluation output and a SQLite database. Nothing is mocked."""
import ast
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from supplygraph.api.app import create_app
from supplygraph.api.state import Settings
from supplygraph.graph import build, save
from supplygraph.temporal import horizon_labels
from supplygraph.train_temporal import save_checkpoint, train_temporal

ROOT = Path(__file__).resolve().parents[1]
ENC = {"hidden": 16, "heads": 2, "layers": 1, "dropout": 0.1}
VARIANT = {"window": 4, "graph": True, "raw": True, "gru": True}
HORIZONS = [1, 2, 3]


@pytest.fixture(scope="module")
def env(small_cfg, small_raw, tmp_path_factory):
    tmp = tmp_path_factory.mktemp("api")
    snaps, meta = build(small_raw, small_cfg["split"])
    save(snaps, meta, tmp / "processed")
    Y, M = horizon_labels(small_raw, meta, HORIZONS)
    opt = {"lr": 0.005, "weight_decay": 0.0, "max_epochs": 2, "patience": 2}
    model, _, info = train_temporal(snaps, Y, M, HORIZONS, ENC, VARIANT, opt, seed=0, min_week=3)
    ckpt = tmp / "artifacts" / "temporal" / "hgt_gru" / "seed_0" / "model.pt"
    save_checkpoint(ckpt, model, snaps[0], ENC, VARIANT, HORIZONS, info["thresholds"], {
        "model": "hgt_gru", "params": opt, "info": info, "min_target_week": 3, "split": meta["split"],
        "raw_sha256": meta["raw_sha256"], "label_horizon_weeks": meta["label_horizon_weeks"],
        "versions": {"torch": str(torch.__version__)}})
    (ckpt.parent / "history.csv").write_text("epoch,train_loss,val_pr_auc\n1,0.5,0.1\n")
    subprocess.run([sys.executable, str(ROOT / "scripts" / "evaluate_temporal.py"), "--artifacts", str(tmp / "artifacts"),
                    "--processed", str(tmp / "processed"), "--raw", str(small_raw), "--reports", str(tmp / "reports")],
                   check=True, capture_output=True)
    return Settings(raw_dir=Path(small_raw), processed_dir=tmp / "processed", artifacts_dir=tmp / "artifacts",
                    config=ROOT / "configs" / "default.toml", model_path=ckpt,
                    database_url=f"sqlite:///{(tmp / 'api.sqlite').as_posix()}")


@pytest.fixture(scope="module")
def client(env):
    with TestClient(create_app(env)) as c:
        yield c


def test_health_and_weeks(client):
    h = client.get("/health").json()
    assert h["status"] == "ok" and h["model_loaded"] and h["database"] == "sqlite" and h["suppliers"] == 40
    w = client.get("/weeks").json()
    assert len(w) == h["weeks"] == 18 and [x["week"] for x in w] == list(range(18))
    assert not w[2]["scoreable_by_model"] and w[3]["scoreable_by_model"]      # window 4 needs weeks 0..3


def test_graph_endpoints(client):
    s = client.get("/graph/summary").json()
    assert s["node_counts"] == {"supplier": 40, "factory": 6, "warehouse": 8, "distributor": 10, "customer": 30}
    net = client.get("/graph/network").json()
    ids = {n["id"] for n in net["nodes"]}
    assert len(ids) == 94 and all(e["source"] in ids and e["target"] in ids for e in net["edges"])
    assert len(client.get("/graph/network", params={"include_alternatives": False}).json()["edges"]) == \
        sum(v for k, v in s["edge_counts"].items() if k != "alternative_supplier_for")
    n = client.get("/graph/nodes/SUP_0003").json()
    assert n["node_type"] == "supplier" and n["downstream"] and "capacity_units_per_week" in n["attributes"]
    d = client.get("/graph/downstream/SUP_0003").json()
    assert d["root"] == "SUP_0003" and {x["type"] for x in d["nodes"]} == {"supplier", "factory", "warehouse",
                                                                            "distributor", "customer"}
    assert client.get("/graph/nodes/SUP_9999").status_code == 404
    assert client.get("/graph/nodes/not-an-id").status_code == 422


def test_risk_endpoints(client):
    r = client.get("/risk", params={"week": 14, "top": 5}).json()
    assert r["kind"] == "gnn_prediction" and r["week"] == 14 and len(r["rows"]) == 5
    assert [x["rank"] for x in r["rows"]] == [1, 2, 3, 4, 5]
    vals = [x["risk"]["h3"] for x in r["rows"]]
    assert vals == sorted(vals, reverse=True) and all(0 <= v <= 1 for v in vals)
    assert r["rows"][0]["calibrated"] is None                  # no calibration.json beside this checkpoint
    one = client.get("/risk/SUP_0003", params={"week": 14, "history_weeks": 4}).json()
    assert one["gnn_prediction"]["available"] and len(one["observed_history"]) == 4
    assert all("label_disruption_within_h" not in row for row in one["observed_history"])   # no future info
    assert max(row["week"] for row in one["observed_history"]) == 14
    t = client.get("/risk/SUP_0003/trend", params={"from_week": 5, "to_week": 9}).json()
    assert [p["week"] for p in t["points"]] == [5, 6, 7, 8, 9]
    w9 = client.get("/risk", params={"week": 9}).json()["rows"]   # trend and ranking agree (same cached inference)
    assert t["points"][-1]["risk"]["h3"] == next(x["risk"]["h3"] for x in w9 if x["supplier_id"] == "SUP_0003")


def test_gnn_trace(client):
    t = client.get("/gnn/trace/SUP_0003", params={"week": 9}).json()
    assert t["kind"] == "gnn_prediction" and t["week"] == 9 and len(t["steps"]) == t["architecture"]["window"]
    assert len(t["input_features"]) == len(t["steps"][0]["input"])
    w9 = client.get("/risk", params={"week": 9}).json()["rows"]
    assert t["probability"] == pytest.approx(next(x["risk"] for x in w9 if x["supplier_id"] == "SUP_0003"), abs=1e-4)
    assert client.get("/gnn/trace/SUP_9999").status_code == 404
    assert client.get("/gnn/trace/SUP_0003", params={"week": 1}).status_code == 422   # not enough history
    assert client.get("/gnn/trace/SUP_0003", params={"week": 99}).status_code == 422


@pytest.mark.parametrize("url, code", [("/risk?week=1", 422), ("/risk?week=99", 422), ("/risk?horizon=7", 422),
                                       ("/risk?top=0", 422), ("/risk/SUP_9999", 404), ("/risk/XYZ", 422),
                                       ("/risk/SUP_0003/trend?from_week=9&to_week=5", 422)])
def test_risk_errors(client, url, code):
    r = client.get(url)
    assert r.status_code == code and "detail" in r.json()


def test_analytics_and_inventory(client):
    a = client.get("/analytics/nodes", params={"node_type": "supplier", "limit": 3}).json()
    assert len(a) == 3 and a[0]["demand_exposure_units"] >= a[-1]["demand_exposure_units"]
    assert "single_points_of_failure" in client.get("/analytics/summary").json()
    assert client.get("/analytics/nodes", params={"sort_by": "label"}).status_code == 422
    inv = client.get("/inventory", params={"week": 10, "entity_type": "factory"}).json()
    rows = inv["rows"]
    assert len(rows) == 6 and all(r["entity_type"] == "factory" for r in rows)
    assert [r["days_of_cover"] for r in rows] == sorted(r["days_of_cover"] for r in rows)
    assert all(0 <= r["upstream_gnn_risk"] <= 1 for r in rows) and "model-derived" in inv["note"]
    assert all(0 < r["upstream_risk_percentile"] <= 100 for r in rows)
    # the percentile ranks the whole week, so filtering by type must not change a facility's value
    full = {r["entity_id"]: r["upstream_risk_percentile"] for r in client.get("/inventory", params={"week": inv["week"]}).json()["rows"]}
    fac = client.get("/inventory", params={"week": inv["week"], "entity_type": "factory"}).json()["rows"]
    assert fac and all(r["upstream_risk_percentile"] == full[r["entity_id"]] for r in fac)
    h = client.get(f"/inventory/{rows[0]['entity_id']}", params={"from_week": 2, "to_week": 5}).json()
    assert [r["week"] for r in h["rows"]] == [2, 3, 4, 5]
    assert client.get("/inventory/SUP_0003").status_code == 422


def test_simulation_roundtrip(client):
    body = {"supplier_id": "SUP_0003", "week": 10, "severity": 1.0, "duration_days": 21, "horizon_days": 35}
    r = client.post("/simulations", json=body)
    assert r.status_code == 201, r.text
    run = r.json()
    det = run["deterministic_simulation"]
    assert set(det["summary"]) >= {"normal", "disrupted", "mitigated"}
    assert det["kind"].startswith("deterministic") and det["assumptions"]
    assert run["gnn_prediction"]["available"] and "Not an input" in run["gnn_prediction"]["meaning"]
    assert all(len(v) == 36 for v in det["inventory_trajectories"]["disrupted"].values())   # day 0..35
    assert client.get(f"/simulations/{run['id']}").json() == run
    listed = client.get("/simulations", params={"supplier_id": "SUP_0003"}).json()
    assert listed[0]["id"] == run["id"] and listed[0]["duration_days"] == 21


@pytest.mark.parametrize("body", [{"supplier_id": "SUP_0003", "severity": 0}, {"supplier_id": "SUP_0003", "severity": 2},
                                  {"supplier_id": "bad"}, {"supplier_id": "SUP_0003", "duration_days": 0},
                                  {"supplier_id": "SUP_0003", "week": 99}, {"supplier_id": "SUP_0003", "extra": 1},
                                  {"supplier_id": "SUP_0003", "duration_days": 50, "horizon_days": 10}])
def test_simulation_validation(client, body):
    r = client.post("/simulations", json=body)
    assert r.status_code == 422, r.text


def test_simulation_not_found(client):
    assert client.post("/simulations", json={"supplier_id": "SUP_0999"}).status_code == 404
    assert client.get("/simulations/999999").status_code == 404


def test_metrics(client):
    t = client.get("/metrics/temporal").json()
    assert t["data"] == "synthetic" and t["horizons"] == HORIZONS and "hgt_gru" in t["test_mean_std"]
    assert client.get("/metrics/models").status_code == 404   # Phase 3/4 evaluation not run in this fixture


def test_calibrated_risk(env, tmp_path):
    ckpt = tmp_path / "model.pt"
    shutil.copy(env.model_path, ckpt)
    (tmp_path / "calibration.json").write_text(json.dumps({"a": [1.0] * 3, "b": [0.0] * 3}))   # identity
    s = Settings(**{**env.__dict__, "model_path": ckpt, "database_url": f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}"})
    with TestClient(create_app(s)) as c:
        rows = c.get("/risk", params={"week": 14, "top": 5}).json()["rows"]
    assert all(x["calibrated"]["h3"] == pytest.approx(x["risk"]["h3"], abs=1e-4) for x in rows)


def test_without_model_risk_is_503_but_simulation_works(env, tmp_path):
    s = Settings(**{**env.__dict__, "model_path": tmp_path / "missing.pt",
                    "database_url": f"sqlite:///{(tmp_path / 'db.sqlite').as_posix()}"})
    with TestClient(create_app(s)) as c:
        assert not c.get("/health").json()["model_loaded"]
        assert c.get("/risk").status_code == 503
        r = c.post("/simulations", json={"supplier_id": "SUP_0003", "week": 10, "duration_days": 7, "horizon_days": 14})
        assert r.status_code == 201 and not r.json()["gnn_prediction"]["available"]


def test_refuses_mismatched_processed_data(env, tmp_path):
    raw = tmp_path / "raw"
    shutil.copytree(env.raw_dir, raw)
    man = json.loads((raw / "manifest.json").read_text())
    man["files"]["suppliers.csv"]["sha256"] = "0" * 64
    (raw / "manifest.json").write_text(json.dumps(man))
    with pytest.raises(RuntimeError, match="different raw data"):
        with TestClient(create_app(Settings(**{**env.__dict__, "raw_dir": raw}))):
            pass


def test_swagger_documents_every_route(client):
    paths = set(client.get("/openapi.json").json()["paths"])
    assert {"/health", "/weeks", "/graph/summary", "/graph/network", "/graph/nodes/{node_id}",
            "/graph/downstream/{node_id}", "/risk", "/risk/{supplier_id}", "/risk/{supplier_id}/trend",
            "/analytics/nodes", "/analytics/summary", "/inventory", "/inventory/{entity_id}", "/simulations",
            "/simulations/{run_id}", "/metrics/models", "/metrics/temporal"} <= paths
    assert client.get("/docs").status_code == 200


def test_api_never_imports_training_code():
    for f in (ROOT / "src" / "supplygraph" / "api").glob("*.py"):
        tree = ast.parse(f.read_text())
        mods = {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        mods |= {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names}
        assert not any("train" in m or "baseline" in m or m == "sklearn" for m in mods), (f.name, mods)
