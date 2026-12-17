"""SupplyGraph Intelligence API (FastAPI). Run:

    uv run uvicorn supplygraph.api.app:app --port 8000        # Swagger UI at http://127.0.0.1:8000/docs

Two kinds of output, never mixed:
  * gnn_prediction            - learned probabilities from the trained temporal HGT+GRU (inference only)
  * deterministic_simulation  - network flow arithmetic that assumes a disruption happens
All data is synthetic. Artifacts are loaded once at startup; no request trains or retrains anything.
"""
from __future__ import annotations

import json
import os
import logging
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from typing import Literal

import networkx as nx
import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Path, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from supplygraph.analytics import TIERS, flow_graph
from supplygraph.api import db
from supplygraph.api.schemas import (SUPPLIER_ID, Health, RiskTable, SimulationListItem, SimulationRequest,
                                     SimulationResponse, Week)
from supplygraph.api.state import ModelUnavailable, Settings, State
from supplygraph.inference import GNN_MEANING, describe_supplier
from supplygraph.schema import DATA_DICTIONARY
from supplygraph.simulation import ASSUMPTIONS, STOCKED, simulate

log = logging.getLogger("supplygraph.api")
OBSERVABLE = [d["column"] for d in DATA_DICTIONARY
              if d["file"] == "supplier_snapshots.csv" and d["role"] in ("feature", "timestamp", "id")]   # never the label
COVER_CRITICAL, COVER_WATCH = 7.0, 14.0   # days of cover thresholds for the inventory status


def records(df: pd.DataFrame) -> list[dict]:
    return json.loads(df.to_json(orient="records"))   # NaN -> null, numpy -> plain JSON


def create_app(settings: Settings | None = None) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.s = State(settings or Settings.from_env())
        app.state.s.warm()
        yield
        app.state.s.engine.dispose()

    app = FastAPI(title="SupplyGraph Intelligence API", version="0.7.0", lifespan=lifespan,
                  description=__doc__, openapi_tags=[
                      {"name": "meta"}, {"name": "graph", "description": "network structure"},
                      {"name": "risk", "description": "GNN predictions (learned probabilities)"},
                      {"name": "analytics", "description": "NetworkX structural metrics"},
                      {"name": "inventory", "description": "observed stock, days of cover"},
                      {"name": "simulation", "description": "deterministic what-if engine"},
                      {"name": "metrics", "description": "offline evaluation results"}])
    app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173", *_extra_origins()],
                       allow_methods=["GET", "POST"], allow_headers=["*"])

    @app.exception_handler(ValueError)
    async def bad_value(_: Request, e: ValueError):
        return JSONResponse(status_code=422, content={"detail": str(e)})

    @app.exception_handler(ModelUnavailable)
    async def no_model(_: Request, e: ModelUnavailable):
        return JSONResponse(status_code=503, content={"detail": f"GNN model unavailable: {e}"})

    @app.exception_handler(Exception)
    async def unexpected(_: Request, e: Exception):
        log.exception("unhandled error")
        return JSONResponse(status_code=500, content={"detail": "internal error"})

    def S(request: Request) -> State:
        return request.app.state.s

    def week_or_latest(s: State, week: int | None) -> int:
        return len(s.weeks) - 1 if week is None else s.check_week(week)

    def node_index(s: State) -> dict[str, str]:
        e = s.net["edges"]
        return {**dict(zip(e["src_id"], e["src_type"])), **dict(zip(e["dst_id"], e["dst_type"]))}

    def require_node(s: State, node_id: str) -> str:
        t = node_index(s).get(node_id)
        if t is None:
            raise HTTPException(404, f"unknown node {node_id!r}")
        return t

    # meta --------------------------------------------------------------------------------------------------
    @app.get("/health", response_model=Health, tags=["meta"])
    def health(request: Request):
        s = S(request)
        return Health(status="ok", weeks=len(s.weeks), suppliers=len(s.net["suppliers"]), data_sha256=s.data_sha256,
                      model_loaded=s.model is not None, model=None if s.ckpt is None else
                      f"{s.ckpt['model']} seed {s.ckpt['info']['seed']}", model_error=s.model_error,
                      database=s.engine.dialect.name)

    @app.get("/weeks", response_model=list[Week], tags=["meta"])
    def weeks(request: Request):
        s = S(request)
        first = s.model.window - 1 if s.model is not None else len(s.weeks)
        return [Week(**w, scoreable_by_model=w["week"] >= first) for w in s.weeks]

    # graph -------------------------------------------------------------------------------------------------
    @app.get("/graph/summary", tags=["graph"])
    def graph_summary(request: Request):
        s = S(request)
        e = s.net["edges"]
        types = node_index(s)
        return {"node_counts": {t: sum(v == t for v in types.values()) for t in TIERS},
                "edge_counts": e["relation"].value_counts().to_dict(), "weeks": len(s.weeks),
                "first_date": s.weeks[0]["snapshot_date"], "last_date": s.weeks[-1]["snapshot_date"]}

    @app.get("/graph/network", tags=["graph"])
    def network(request: Request, include_alternatives: bool = True):
        """All nodes and edges, for drawing the network (React Flow). Node attributes are static."""
        s = S(request)
        e = s.net["edges"]
        if not include_alternatives:
            e = e[e["relation"] != "alternative_supplier_for"]
        an = s.analytics.set_index("node_id")
        nodes = [{"id": n, "type": t, "tier": i, "region": r,
                  "downstream_customers": int(an.at[n, "downstream_customers"]),
                  "demand_exposure_units": float(an.at[n, "demand_exposure_units"])}
                 for i, t in enumerate(TIERS) for n, r in zip(s.entities[t][f"{t}_id"], s.entities[t]["region"])]
        cols = ["edge_id", "src_id", "dst_id", "relation", "share", "base_lead_time_days"]
        return {"nodes": nodes, "edges": records(e[cols].rename(columns={"src_id": "source", "dst_id": "target"}))}

    @app.get("/graph/nodes/{node_id}", tags=["graph"])
    def node(request: Request, node_id: str = Path(pattern=r"^(SUP|FAC|WH|DIS|CUS)_\d{4}$")):
        s = S(request)
        t = require_node(s, node_id)
        attrs = s.entities[t].set_index(f"{t}_id").loc[node_id]
        e = s.net["edges"]
        return {"node_id": node_id, "node_type": t, "attributes": json.loads(attrs.to_json()),
                "analytics": records(s.analytics[s.analytics["node_id"] == node_id])[0],
                "upstream": records(e[e["dst_id"] == node_id][["src_id", "relation", "share"]]),
                "downstream": records(e[e["src_id"] == node_id][["dst_id", "relation", "share"]])}

    @app.get("/graph/downstream/{node_id}", tags=["graph"])
    def downstream(request: Request, node_id: str = Path(pattern=r"^(SUP|FAC|WH|DIS)_\d{4}$")):
        """Everything reachable downstream of a node, with the connecting flow edges."""
        s = S(request)
        require_node(s, node_id)
        g = flow_graph(s.net["edges"])
        keep = nx.descendants(g, node_id) | {node_id}
        e = s.net["edges"]
        sub = e[e["src_id"].isin(keep) & e["dst_id"].isin(keep) & (e["relation"] != "alternative_supplier_for")]
        return {"root": node_id, "nodes": [{"id": n, "type": g.nodes[n]["type"]} for n in sorted(keep)],
                "edges": records(sub[["src_id", "dst_id", "relation", "share"]].rename(
                    columns={"src_id": "source", "dst_id": "target"}))}

    # risk (GNN) --------------------------------------------------------------------------------------------
    def risk_payload(s: State, week: int, tab: pd.DataFrame) -> dict:
        hz = s.ckpt["horizons"]
        return {"week": week, "snapshot_date": s.weeks[week]["snapshot_date"],
                "model": f"{s.ckpt['model']} seed {s.ckpt['info']['seed']}", "horizons": hz,
                "thresholds": {f"h{h}": t for h, t in zip(hz, s.ckpt["thresholds"])}, "meaning": GNN_MEANING}

    @app.get("/risk", response_model=RiskTable, tags=["risk"])
    def risk(request: Request, week: int | None = Query(None, ge=0), horizon: int | None = Query(None, ge=1),
             top: int = Query(200, ge=1, le=1000)):
        """Supplier risk ranking for a snapshot week (default latest), sorted by the chosen horizon."""
        s = S(request)
        w = week_or_latest(s, week)
        tab = s.risk(w)
        h = horizon or max(s.ckpt["horizons"])
        if h not in s.ckpt["horizons"]:
            raise ValueError(f"horizon must be one of {s.ckpt['horizons']}")
        tab = tab.sort_values(f"risk_h{h}", ascending=False, ignore_index=True).head(top)
        rows = [{"supplier_id": r["supplier_id"], "rank": i + 1,
                 "risk": {f"h{k}": r[f"risk_h{k}"] for k in s.ckpt["horizons"]},
                 "flag": {f"h{k}": int(r[f"flag_h{k}"]) for k in s.ckpt["horizons"]},
                 "calibrated": ({f"h{k}": r[f"calibrated_h{k}"] for k in s.ckpt["horizons"]}
                                if s.ckpt.get("calibration") else None)} for i, r in tab.iterrows()]
        return {**risk_payload(s, w, tab), "rows": rows}

    @app.get("/risk/{supplier_id}", tags=["risk"])
    def supplier_risk(request: Request, supplier_id: str = Path(pattern=SUPPLIER_ID),
                      week: int | None = Query(None, ge=0), history_weeks: int = Query(8, ge=1, le=52)):
        """One supplier: GNN risk at the week, plus its OBSERVED features for the preceding weeks (no labels)."""
        s = S(request)
        require_node(s, supplier_id)
        w = week_or_latest(s, week)
        snap = s.net["supplier_snapshots"]
        hist = snap[(snap["supplier_id"] == supplier_id) & snap["week"].between(w - history_weeks + 1, w)][OBSERVABLE]
        out = {"supplier_id": supplier_id, "week": w, "observed_history": records(hist)}
        try:
            out["gnn_prediction"] = {"available": True, **describe_supplier(s.risk(w), s.ckpt, supplier_id)}
        except (ModelUnavailable, ValueError) as e:
            out["gnn_prediction"] = {"available": False, "reason": str(e)}
        return out

    @app.get("/risk/{supplier_id}/trend", tags=["risk"])
    def supplier_trend(request: Request, supplier_id: str = Path(pattern=SUPPLIER_ID),
                       from_week: int | None = Query(None, ge=0), to_week: int | None = Query(None, ge=0)):
        """GNN risk of one supplier over a range of weeks (each week uses only snapshots up to that week)."""
        s = S(request)
        require_node(s, supplier_id)
        if s.model is None:
            raise ModelUnavailable(s.model_error)
        lo = s.model.window - 1 if from_week is None else from_week
        hi = week_or_latest(s, to_week)
        if lo > hi:
            raise ValueError("from_week must be <= to_week")
        pts = []
        for w in range(lo, hi + 1):
            d = describe_supplier(s.risk(w), s.ckpt, supplier_id)
            pts.append({"week": w, "snapshot_date": s.weeks[w]["snapshot_date"], **{k: d[k] for k in ("risk", "rank_among_suppliers")}})
        return {"kind": "gnn_prediction", "supplier_id": supplier_id, "meaning": GNN_MEANING, "points": pts}

    @app.get("/gnn/trace/{supplier_id}", tags=["risk"])
    def gnn_trace(request: Request, supplier_id: str = Path(pattern=SUPPLIER_ID), week: int | None = Query(None, ge=0)):
        """One real forward pass of the trained HGT+GRU for one supplier, stage by stage (inputs, per-type encoding,
        HGT message passing, GRU memory per week, output), plus each neighbour's occlusion influence."""
        s = S(request)
        require_node(s, supplier_id)
        t = s.trace(week_or_latest(s, week), supplier_id)
        steps = [{**st, "snapshot_date": s.weeks[st["week"]]["snapshot_date"]} for st in t["steps"]]   # cache stays untouched
        return {"kind": "gnn_prediction", "input_features": s.meta["feature_names"]["supplier"], **t, "steps": steps}

    # analytics ---------------------------------------------------------------------------------------------
    @app.get("/analytics/nodes", tags=["analytics"])
    def analytics_nodes(request: Request, node_type: Literal["supplier", "factory", "warehouse", "distributor", "customer"] | None = None,
                        sort_by: Literal["demand_exposure_units", "betweenness", "customers_cut_if_removed",
                                         "downstream_customers", "out_degree"] = "demand_exposure_units",
                        limit: int = Query(50, ge=1, le=1000)):
        a = S(request).analytics
        if node_type:
            a = a[a["node_type"] == node_type]
        return records(a.sort_values(sort_by, ascending=False).head(limit))

    @app.get("/analytics/summary", tags=["analytics"])
    def analytics_summary(request: Request):
        a = S(request).analytics
        sup = a[a["node_type"] == "supplier"]
        spof = a[a["customers_cut_if_removed"] > 0]
        return {"single_points_of_failure": int(len(spof)),
                "top_single_points_of_failure": records(spof.nlargest(5, "customers_cut_if_removed")[
                    ["node_id", "node_type", "customers_cut_if_removed"]]),
                "suppliers_without_alternative": int((sup["n_alternatives"] == 0).sum()),
                "top_supplier_exposure": records(sup.nlargest(5, "demand_exposure_units")[
                    ["node_id", "demand_exposure_units", "downstream_customers"]])}

    # inventory ---------------------------------------------------------------------------------------------
    @app.get("/inventory", tags=["inventory"])
    def inventory(request: Request, week: int | None = Query(None, ge=0),
                  entity_type: Literal["factory", "warehouse", "distributor"] | None = None,
                  max_days_of_cover: float | None = Query(None, gt=0), limit: int = Query(200, ge=1, le=1000)):
        """Observed stock at the end of a week, sorted by days of cover (lowest first).
        `upstream_gnn_risk` (model-derived) = dependency-weighted mean of the GNN risk of the facility's suppliers.
        GNN probabilities are squeezed into ~0.5-0.6, so `upstream_risk_percentile` (0-100, among all facilities that
        week; 100 = most exposed) is the number to read."""
        s = S(request)
        w = week_or_latest(s, week)
        inv = s.net["inventory_snapshots"]
        inv = inv[inv["week"] == w].copy()
        inv["status"] = np.select([inv["days_of_cover"] <= COVER_CRITICAL, inv["days_of_cover"] <= COVER_WATCH],
                                  ["critical", "watch"], "ok")
        try:
            tab = s.risk(w).set_index("supplier_id")
            r = tab[f"risk_h{max(s.ckpt['horizons'])}"].reindex(s.dep_suppliers).to_numpy()
            idx = {n: i for i, n in enumerate(s.dep_nodes)}
            dep = s.dependency[[idx[n] for n in inv["entity_id"]]]
            inv["upstream_gnn_risk"] = (dep @ r) / dep.sum(1)
            inv["upstream_risk_percentile"] = (inv["upstream_gnn_risk"].rank(pct=True) * 100).round(1)
            note = ("upstream_gnn_risk is model-derived (uncalibrated GNN probabilities weighted by supply dependency); "
                    "compare facilities with upstream_risk_percentile")
        except (ModelUnavailable, ValueError) as e:
            inv["upstream_gnn_risk"] = inv["upstream_risk_percentile"] = None
            note = f"upstream_gnn_risk unavailable: {e}"
        if entity_type:                    # filter after the percentile, so it always ranks the whole week
            inv = inv[inv["entity_type"] == entity_type]
        if max_days_of_cover is not None:
            inv = inv[inv["days_of_cover"] <= max_days_of_cover]
        counts = inv["status"].value_counts().to_dict()
        cols = ["entity_id", "entity_type", "on_hand_end_units", "avg_daily_demand_units", "days_of_cover",
                "fill_rate", "status", "upstream_gnn_risk", "upstream_risk_percentile"]
        out = inv.sort_values("days_of_cover")[cols].head(limit)
        return {"week": w, "snapshot_date": s.weeks[w]["snapshot_date"],
                "status_rule": f"critical <= {COVER_CRITICAL} days of cover, watch <= {COVER_WATCH}", "note": note,
                "counts": counts, "rows": records(out)}

    @app.get("/inventory/{entity_id}", tags=["inventory"])
    def inventory_history(request: Request, entity_id: str = Path(pattern=r"^(FAC|WH|DIS)_\d{4}$"),
                          from_week: int = Query(0, ge=0), to_week: int | None = Query(None, ge=0)):
        s = S(request)
        require_node(s, entity_id)
        inv = s.net["inventory_snapshots"]
        hi = week_or_latest(s, to_week)
        h = inv[(inv["entity_id"] == entity_id) & inv["week"].between(from_week, hi)]
        return {"entity_id": entity_id, "rows": records(h)}

    # simulation --------------------------------------------------------------------------------------------
    def utc(t: datetime) -> datetime:
        return t if t.tzinfo else t.replace(tzinfo=timezone.utc)   # SQLite drops the zone; PostgreSQL keeps it

    def run_payload(run: db.SimulationRun) -> dict:
        return {"id": run.id, "created_at": utc(run.created_at), **run.result}

    @app.post("/simulations", response_model=SimulationResponse, status_code=201, tags=["simulation"])
    def create_simulation(request: Request, body: SimulationRequest):
        """Run normal / disrupted / mitigated scenarios for one supplier and store the run."""
        s = S(request)
        require_node(s, body.supplier_id)
        w = week_or_latest(s, body.week)
        r = simulate(s.net, body.supplier_id, w, body.severity, body.duration_days or s.sim_cfg["duration_days"],
                     s.sim_cfg, body.horizon_days)
        n = r["nodes"]
        stocked = n.loc[n["node_type"].isin(STOCKED), "node_id"]
        traj = {sc: {x: np.round(r["trajectories"][sc][:, r["node_index"][x]], 1).tolist() for x in stocked}
                for sc in r["trajectories"]}
        try:
            gnn = {"available": True, **describe_supplier(s.risk(w), s.ckpt, body.supplier_id)}
        except (ModelUnavailable, ValueError) as e:
            gnn = {"available": False, "reason": str(e)}
        result = json.loads(json.dumps({
            "inputs": r["inputs"],
            "deterministic_simulation": {
                "kind": "deterministic network flow simulation - assumes the disruption happens",
                "supplier": r["supplier"], "reachable_downstream": r["reachable"], "summary": r["summary"],
                "nodes": records(n), "alternatives": records(r["alternatives"]),
                "inventory_trajectories": traj, "assumptions": ASSUMPTIONS},
            "gnn_prediction": gnn}, default=float))
        run = db.save_run(s.engine, supplier_id=body.supplier_id, week=w, severity=body.severity,
                          duration_days=r["inputs"]["duration_days"], horizon_days=r["inputs"]["horizon_days"],
                          data_sha256=s.data_sha256, result=result)
        return run_payload(run)

    @app.get("/simulations", response_model=list[SimulationListItem], tags=["simulation"])
    def list_simulations(request: Request, supplier_id: str | None = Query(None, pattern=SUPPLIER_ID),
                         limit: int = Query(20, ge=1, le=200), offset: int = Query(0, ge=0)):
        out = []
        for run in db.list_runs(S(request).engine, supplier_id, limit, offset):
            sm = run.result["deterministic_simulation"]["summary"]
            out.append({"id": run.id, "created_at": utc(run.created_at), "supplier_id": run.supplier_id, "week": run.week,
                        "severity": run.severity, "duration_days": run.duration_days, "horizon_days": run.horizon_days,
                        "impact_facility_unserved_units": sm["impact_facility_unserved_units_reachable"],
                        "impact_customer_unmet_units": sm["impact_customer_unmet_units"]})
        return out

    @app.get("/simulations/{run_id}", response_model=SimulationResponse, tags=["simulation"])
    def get_simulation(request: Request, run_id: int = Path(ge=1)):
        run = db.get_run(S(request).engine, run_id)
        if run is None:
            raise HTTPException(404, f"simulation {run_id} not found")
        return run_payload(run)

    # metrics -----------------------------------------------------------------------------------------------
    @app.get("/metrics/models", tags=["metrics"])
    def model_metrics(request: Request):
        """Phase 3-4 test/validation metrics (baselines and HGT), computed offline by scripts/evaluate.py."""
        m = S(request).metrics.get("metrics.json")
        if m is None:
            raise HTTPException(404, "metrics.json not found: run scripts/evaluate.py")
        keep = ("pr_auc", "roc_auc", "precision", "recall", "f1", "prevalence", "n", "positives", "ci95")
        return {"data": "synthetic", "runs": [{"run": r["run"], "model": r["model"],
                                               "test": {k: r["test"][k] for k in keep if k in r["test"]},
                                               "val": {k: r["val"][k] for k in keep if k in r["val"]}} for r in m["runs"]],
                "hgt_mean_std": m.get("hgt_mean_std")}

    @app.get("/metrics/temporal", tags=["metrics"])
    def temporal_metrics(request: Request):
        """Phase 5 test PR-AUC/ROC-AUC/F1 by horizon (mean, std over seeds) and the paired HGT+GRU vs HGT-only comparison."""
        m = S(request).metrics.get("temporal_metrics.json")
        if m is None:
            raise HTTPException(404, "temporal_metrics.json not found: run scripts/evaluate_temporal.py")
        return {"data": "synthetic", "horizons": m["horizons"], "prevalence": m["prevalence"],
                "test_mean_std": {v: {h: x["test"] for h, x in d.items()} for v, d in m["mean_std"].items()},
                "paired_hgt_gru_vs_hgt_only": m["paired_hgt_gru_vs_hgt_only"]}

    return app


def _extra_origins() -> list[str]:
    """Deployed frontends allowed to call the API, e.g. CORS_ORIGINS=https://x.vercel.app (comma-separated)."""
    return [o.strip().rstrip("/") for o in os.environ.get("CORS_ORIGINS", "").split(",") if o.strip()]


app = create_app()
