"""SQLAlchemy engine and schema. Engine is created lazily — never at import."""

from __future__ import annotations

from datetime import datetime, timezone
from functools import lru_cache

import pandas as pd
from sqlalchemy import (
    Boolean,
    Column,
    Date,
    DateTime,
    Float,
    Index,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
    inspect,
    text,
)
from sqlalchemy.engine import Engine

from src.config import get_database_url  # re-exported for setup_db / tests

__all__ = ["get_engine", "init_schema", "get_database_url", "holdings_count", "read_sql"]

metadata = MetaData()

raw_holdings = Table(
    "raw_holdings",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("scheme_code", String(40), nullable=False, index=True),
    Column("fund_name", String(200), nullable=False),
    Column("sebi_category", String(100), nullable=False),
    Column("isin", String(20), default=""),
    Column("stock_name", String(200), nullable=False),
    Column("sector", String(100), default="Unknown"),
    Column("pct_of_nav", Float, nullable=False),
    Column("quantity", Float, default=0.0),
    Column("market_value_cr", Float, default=0.0),
    Column("cap_tier", String(10), default="other"),
    Column("as_of_date", Date, nullable=False, index=True),
    Column("source", String(120), default="unknown"),
    Column("ingested_at", DateTime, default=lambda: datetime.now(timezone.utc)),
)

drift_scores = Table(
    "drift_scores",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("scheme_code", String(40), nullable=False, index=True),
    Column("fund_name", String(200), nullable=False),
    Column("sebi_category", String(100), nullable=False),
    Column("as_of_date", Date, nullable=False, index=True),
    Column("mandate_adherence", Float),
    Column("cap_tier_score", Float),
    Column("style_purity_score", Float),
    Column("peer_holdings_overlap", Float),
    Column("sector_mix_alignment", Float),
    Column("hhi_concentration", Float),
    Column("top5_weight", Float),
    Column("top_sector_weight", Float),
    Column("mom_overlap", Float),
    Column("churn_rate", Float),
    Column("mom_sector_shift", Float),
    Column("mom_cap_shift", Float),
    # --- mandate detail (fractions of NAV) ---
    Column("required_tier", String(40)),
    Column("required_floor", Float),
    Column("tier_share", Float),
    Column("headroom", Float),
    Column("headroom_change", Float),
    Column("mandate_shortfall", Float),
    Column("off_mandate_share", Float),
    Column("large_share", Float),
    Column("mid_share", Float),
    Column("small_share", Float),
    Column("other_share", Float),
    # --- data quality ---
    Column("equity_coverage", Float),
    Column("unclassified_share", Float),
    Column("dq_flag", Boolean),
    # --- early warning ---
    Column("breach_risk", Float),
    Column("status", String(30)),
    Column("drift_flag", Boolean),
    Column("mandate_flag", Boolean),
    Column("purity_flag", Boolean),
    Column("mom_flag", Boolean),
    Column("drift_reasons", Text, default=""),
    Column("computed_at", DateTime, default=lambda: datetime.now(timezone.utc)),
)

alerts_log = Table(
    "alerts_log",
    metadata,
    Column("id", Integer, primary_key=True, autoincrement=True),
    Column("as_of_date", Date, nullable=False),
    Column("scheme_code", String(40), default=""),
    Column("fund_name", String(200), default=""),
    Column("alert_type", String(50), nullable=False),
    Column("severity", String(20), default="info"),
    Column("message", Text, default=""),
    Column("created_at", DateTime, default=lambda: datetime.now(timezone.utc)),
)


Index("ix_holdings_scheme_date", raw_holdings.c.scheme_code, raw_holdings.c.as_of_date)
Index("ix_scores_scheme_date", drift_scores.c.scheme_code, drift_scores.c.as_of_date)


@lru_cache(maxsize=4)
def get_engine(url: str | None = None) -> Engine:
    db_url = url or get_database_url()
    connect_args = {}
    if db_url.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(db_url, future=True, connect_args=connect_args)


def init_schema(engine: Engine | None = None) -> Engine:
    eng = engine or get_engine()
    metadata.create_all(eng)
    _ensure_columns(eng)
    return eng


def _ensure_columns(engine: Engine) -> None:
    """Add columns introduced after the first schema version (SQLite-safe)."""
    insp = inspect(engine)
    expected = {
        "raw_holdings": {c.name: c for c in raw_holdings.columns},
        "drift_scores": {c.name: c for c in drift_scores.columns},
        "alerts_log": {c.name: c for c in alerts_log.columns},
    }
    type_map = {
        "VARCHAR": "TEXT",
        "FLOAT": "FLOAT",
        "BOOLEAN": "BOOLEAN",
        "DATE": "DATE",
        "DATETIME": "DATETIME",
        "TEXT": "TEXT",
        "INTEGER": "INTEGER",
    }
    with engine.begin() as conn:
        for table, cols in expected.items():
            if table not in insp.get_table_names():
                continue
            existing = {c["name"] for c in insp.get_columns(table)}
            for name, col in cols.items():
                if name in existing or name == "id":
                    continue
                sql_type = type_map.get(col.type.__class__.__name__.upper(), "TEXT")
                conn.execute(text(f"ALTER TABLE {table} ADD COLUMN {name} {sql_type}"))


def reset_engine_cache() -> None:
    get_engine.cache_clear()


def read_sql(query: str, engine: Engine | None = None, params=None) -> pd.DataFrame:
    eng = engine or get_engine()
    return pd.read_sql(query, eng, params=params)


def table_exists(name: str, engine: Engine | None = None) -> bool:
    eng = engine or get_engine()
    return inspect(eng).has_table(name)


def holdings_count(engine: Engine | None = None) -> int:
    eng = engine or get_engine()
    if not table_exists("raw_holdings", eng):
        return 0
    with eng.connect() as conn:
        return int(conn.execute(text("SELECT COUNT(*) FROM raw_holdings")).scalar() or 0)
