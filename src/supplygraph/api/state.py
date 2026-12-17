"""Everything the API loads ONCE at startup. Requests only read it; nothing is ever trained here.

Settings come from environment variables (defaults = the repo layout):
  SUPPLYGRAPH_RAW_DIR, SUPPLYGRAPH_PROCESSED_DIR, SUPPLYGRAPH_ARTIFACTS_DIR, SUPPLYGRAPH_CONFIG,
  SUPPLYGRAPH_MODEL (temporal checkpoint), DATABASE_URL (default: local SQLite file).
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from supplygraph.analytics import TIERS, node_metrics
from supplygraph.api.db import make_engine
from supplygraph.generator import load_config
from supplygraph.graph import load_processed
from supplygraph.inference import load_model, risk_table, trace_supplier
from supplygraph.simulation import dependency_on, load_network, prepare

DEFAULT_MODEL = "artifacts/temporal/hgt_gru/seed_0/model.pt"   # main Phase 5 model, chosen before seeing test


@dataclass(frozen=True)
class Settings:
    raw_dir: Path = Path("data/raw")
    processed_dir: Path = Path("data/processed")
    artifacts_dir: Path = Path("artifacts")
    config: Path = Path("configs/default.toml")
    model_path: Path = Path(DEFAULT_MODEL)
    database_url: str = "sqlite:///artifacts/api.sqlite"

    @classmethod
    def from_env(cls) -> "Settings":
        e = os.environ.get
        d = cls()
        return cls(Path(e("SUPPLYGRAPH_RAW_DIR", d.raw_dir)), Path(e("SUPPLYGRAPH_PROCESSED_DIR", d.processed_dir)),
                   Path(e("SUPPLYGRAPH_ARTIFACTS_DIR", d.artifacts_dir)), Path(e("SUPPLYGRAPH_CONFIG", d.config)),
                   Path(e("SUPPLYGRAPH_MODEL", d.model_path)), e("DATABASE_URL", d.database_url))


class ModelUnavailable(RuntimeError):
    pass


class State:
    def __init__(self, s: Settings):
        self.settings = s
        manifest = json.loads((s.raw_dir / "manifest.json").read_text())
        self.net = load_network(s.raw_dir)
        self.entities = {t: pd.read_csv(s.raw_dir / f"{'factories' if t == 'factory' else t + 's'}.csv") for t in TIERS}
        self.snaps, self.meta = load_processed(s.processed_dir)   # project-written file in a configured local dir
        raw_hash = {f: v["sha256"] for f, v in manifest["files"].items()}
        if any(raw_hash.get(f) != h for f, h in self.meta["raw_sha256"].items()):
            raise RuntimeError(f"{s.processed_dir} was built from different raw data than {s.raw_dir}: rerun build_graph.py")
        self.data_sha256 = raw_hash["supplier_snapshots.csv"]
        self.sim_cfg = load_config(s.config)["simulation"]
        self.analytics = node_metrics(self.net["edges"], self.net["customers"])
        self.weeks = [{"week": w, "snapshot_date": d, "split": self.snaps[w].split}
                      for w, d in enumerate(self.meta["snapshot_dates"])]

        p = prepare(self.net, len(self.weeks) - 1)   # order shares are static, so dependency is week-independent
        sup = [n for n, t in zip(p["nodes"], p["type"]) if t == "supplier"]
        self.dep_nodes, self.dep_suppliers = p["nodes"], sup
        self.dependency = np.stack([dependency_on(p, x) for x in sup], axis=1)   # [nodes, suppliers]

        self.model = self.ckpt = None
        self.model_error = None
        try:
            if not s.model_path.exists():
                raise ModelUnavailable(f"{s.model_path} not found: run scripts/train.py --models temporal")
            self.model, self.ckpt = load_model(s.model_path)              # weights_only=True safe loader
            if self.ckpt["raw_sha256"] != self.meta["raw_sha256"]:
                raise ModelUnavailable("model was trained on different data than the API serves")
        except ModelUnavailable as e:
            self.model, self.model_error = None, str(e)

        self.metrics = {}
        for name in ("metrics.json", "temporal_metrics.json"):
            f = s.artifacts_dir / "metrics" / name
            if f.exists():
                self.metrics[name] = json.loads(f.read_text())
        self.engine = make_engine(s.database_url)
        self._risk_cache: dict[int, pd.DataFrame] = {}
        self._trace_cache: dict[tuple[int, str], dict] = {}
        self._lock = threading.Lock()

    def check_week(self, week: int) -> int:
        if not 0 <= week < len(self.weeks):
            raise ValueError(f"week must be in 0..{len(self.weeks) - 1}")
        return week

    def warm(self) -> None:
        """Score the latest week in the background, so the dashboard's first page load is not the slow one."""
        if self.model is not None:
            threading.Thread(target=self.risk, args=(len(self.weeks) - 1,), daemon=True).start()

    def trace(self, week: int, supplier_id: str) -> dict:
        """One supplier's stage-by-stage forward pass (cached; the model is fixed, so results never change)."""
        if self.model is None:
            raise ModelUnavailable(self.model_error)
        self.check_week(week)
        key = (week, supplier_id)
        with self._lock:
            if key not in self._trace_cache:
                if len(self._trace_cache) >= 1024:          # bounded: drop the oldest entry
                    self._trace_cache.pop(next(iter(self._trace_cache)))
                self._trace_cache[key] = trace_supplier(self.model, self.ckpt, self.snaps, week, supplier_id)
            return self._trace_cache[key]

    def risk(self, week: int) -> pd.DataFrame:
        """GNN risk table for a week (inference only, cached). Raises ModelUnavailable or ValueError."""
        if self.model is None:
            raise ModelUnavailable(self.model_error)
        self.check_week(week)
        with self._lock:                     # one forward pass at a time; results cached per week
            if week not in self._risk_cache:
                self._risk_cache[week] = risk_table(self.model, self.ckpt, self.snaps, week)
            return self._risk_cache[week]
