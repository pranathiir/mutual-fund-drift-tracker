"""Alerts are built from month-over-month status transitions and are idempotent."""

from __future__ import annotations

import pandas as pd

from src.alerts import build_report, collect_alerts, send_alert
from src.demo_data import generate_demo_holdings
from src.features import compute_all_dates
from src.ingest import persist_holdings


def _setup(eng):
    persist_holdings(generate_demo_holdings(), engine=eng)
    compute_all_dates(engine=eng)


def _types(df, code):
    return set(df[df.scheme_code == code]["alert_type"])


def test_transitions_new_ongoing_recovered_at_risk(db_engine):
    _setup(db_engine)
    assert "at_risk" in _types(collect_alerts("2025-09-01", db_engine), "DEMO-LC-A")
    assert "new_breach" in _types(collect_alerts("2025-10-01", db_engine), "DEMO-LC-A")
    assert "ongoing_breach" in _types(collect_alerts("2025-11-01", db_engine), "DEMO-LC-A")
    assert "recovered" in _types(collect_alerts("2025-09-01", db_engine), "DEMO-LC-C")     # breach in Aug, fine in Sep
    assert collect_alerts("2025-02-01", db_engine).empty                                   # quiet month: no noise


def test_send_alert_is_idempotent_and_writes_labelled_report(db_engine, tmp_path):
    _setup(db_engine)
    send_alert("2025-10-01", engine=db_engine, email=False)
    send_alert("2025-10-01", engine=db_engine, email=False)
    stored = pd.read_sql("SELECT * FROM alerts_log WHERE as_of_date = '2025-10-01'", db_engine)
    assert len(stored) == len(collect_alerts("2025-10-01", db_engine))          # no duplicates on re-run
    report = (tmp_path / "reports" / "alerts_2025-10.md").read_text()
    assert "SYNTHETIC DEMO DATA" in report and "DEMO Large Cap Fund A" in report


def test_empty_report_message():
    assert "No alerts" in build_report(pd.DataFrame(), "2025-02-01")
