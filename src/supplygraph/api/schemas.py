"""Request and response schemas (validated by pydantic, shown in Swagger at /docs)."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

SUPPLIER_ID = r"^SUP_\d{4}$"


class Health(BaseModel):
    status: Literal["ok"]
    weeks: int
    suppliers: int
    data_sha256: str
    model_loaded: bool
    model: str | None
    model_error: str | None
    database: str


class Week(BaseModel):
    week: int
    snapshot_date: str
    split: str
    scoreable_by_model: bool


class RiskRow(BaseModel):
    supplier_id: str
    rank: int
    risk: dict[str, float] = Field(description="h<k>: P(new disruption starts within k weeks), uncalibrated")
    flag: dict[str, int] = Field(description="1 if risk >= the threshold chosen on validation for that horizon")
    calibrated: dict[str, float] | None = Field(
        None, description="h<k>: risk after Platt scaling fitted on validation weeks (same ranking); "
                          "null if calibration.json is absent")


class RiskTable(BaseModel):
    kind: Literal["gnn_prediction"] = "gnn_prediction"
    week: int
    snapshot_date: str
    model: str
    horizons: list[int]
    thresholds: dict[str, float]
    meaning: str
    rows: list[RiskRow]


class SimulationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", json_schema_extra={"examples": [
        {"supplier_id": "SUP_0028", "week": 51, "severity": 1.0, "duration_days": 56, "horizon_days": 84}]})
    supplier_id: str = Field(pattern=SUPPLIER_ID)
    week: int | None = Field(None, ge=0, description="snapshot week to start from (default: latest)")
    severity: float = Field(1.0, gt=0, le=1, description="share of capacity lost: 1 = complete, <1 = partial")
    duration_days: int | None = Field(None, ge=1, le=365, description="default from configs/default.toml")
    horizon_days: int | None = Field(None, ge=1, le=365, description="default from configs/default.toml")


class SimulationResponse(BaseModel):
    id: int
    created_at: datetime
    inputs: dict[str, Any]
    deterministic_simulation: dict[str, Any] = Field(
        description="network flow arithmetic that ASSUMES the disruption happens; no learning, no randomness")
    gnn_prediction: dict[str, Any] = Field(
        description="learned probability that the supplier starts a disruption; NOT an input to the simulation")


class SimulationListItem(BaseModel):
    id: int
    created_at: datetime
    supplier_id: str
    week: int
    severity: float
    duration_days: int
    horizon_days: int
    impact_facility_unserved_units: float
    impact_customer_unmet_units: float
