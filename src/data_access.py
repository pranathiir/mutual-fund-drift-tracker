"""Dashboard data loading. Bootstraps the DB on first use so the app is never blank."""

from __future__ import annotations

import logging

import pandas as pd

from src.db import holdings_count, init_schema, read_sql

log = logging.getLogger(__name__)


def prepare_workspace(force_demo: bool = False) -> dict:
    """
    Ensure a queryable DB exists. Real disclosures under data/disclosures/ win; with none, the
    clearly-labelled synthetic demo set is loaded. Idempotent: existing data is never overwritten.
    """
    from src.pipeline import bootstrap

    engine = init_schema()
    result = bootstrap(engine, force_demo=force_demo)
    return {"engine": engine, "demo": result.get("mode") == "demo", "holdings": holdings_count(engine),
            "result": result}


def data_source(engine=None) -> str:
    """'demo', 'real', 'mixed' or 'empty' - drives the dashboard banner."""
    eng = engine or init_schema()
    try:
        df = read_sql("SELECT DISTINCT source FROM raw_holdings", eng)
    except Exception:
        return "empty"
    if df.empty:
        return "empty"
    srcs = set(df["source"].fillna("upload"))
    return "demo" if srcs == {"demo"} else ("mixed" if "demo" in srcs else "real")


def load_holdings(engine=None) -> pd.DataFrame:
    eng = engine or init_schema()
    return read_sql("SELECT * FROM raw_holdings", eng) if holdings_count(eng) else pd.DataFrame()


def load_scores(engine=None) -> pd.DataFrame:
    eng = engine or init_schema()
    try:
        return read_sql("SELECT * FROM drift_scores", eng)
    except Exception:
        return pd.DataFrame()


def load_alerts(engine=None) -> pd.DataFrame:
    eng = engine or init_schema()
    try:
        return read_sql("SELECT * FROM alerts_log ORDER BY as_of_date DESC, created_at DESC", eng)
    except Exception:
        return pd.DataFrame()
