"""Persistence for the API: every simulation run is stored (PostgreSQL in deployment, SQLite in tests)."""
from __future__ import annotations

from datetime import datetime, timezone

from sqlalchemy import JSON, DateTime, Float, Integer, String, create_engine, select
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column


class Base(DeclarativeBase):
    pass


class SimulationRun(Base):
    __tablename__ = "simulation_runs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(timezone.utc))
    supplier_id: Mapped[str] = mapped_column(String(32), index=True)
    week: Mapped[int] = mapped_column(Integer)
    severity: Mapped[float] = mapped_column(Float)
    duration_days: Mapped[int] = mapped_column(Integer)
    horizon_days: Mapped[int] = mapped_column(Integer)
    data_sha256: Mapped[str] = mapped_column(String(64))
    result: Mapped[dict] = mapped_column(JSON)


def make_engine(url: str):
    engine = create_engine(url, pool_pre_ping=True)
    Base.metadata.create_all(engine)   # shortcut: create_all, no migrations; add Alembic when the schema changes
    return engine


def save_run(engine, **fields) -> SimulationRun:
    with Session(engine, expire_on_commit=False) as s:
        run = SimulationRun(**fields)
        s.add(run)
        s.commit()
        return run


def get_run(engine, run_id: int) -> SimulationRun | None:
    with Session(engine) as s:
        return s.get(SimulationRun, run_id)


def list_runs(engine, supplier_id: str | None, limit: int, offset: int) -> list[SimulationRun]:
    q = select(SimulationRun).order_by(SimulationRun.id.desc()).limit(limit).offset(offset)
    if supplier_id:
        q = q.where(SimulationRun.supplier_id == supplier_id)
    with Session(engine) as s:
        return list(s.scalars(q))
