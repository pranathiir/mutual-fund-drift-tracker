"""Scheduler must no-op when ingestion produces no usable data."""

from scheduler import run_pipeline


def test_scheduler_skips_when_ingest_empty(db_engine, monkeypatch):
    import pandas as pd
    import scheduler as sched

    monkeypatch.setattr("src.ingest.ingest_all_funds", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr("src.db.holdings_count", lambda engine=None: 0)
    monkeypatch.setattr("src.db.init_schema", lambda: db_engine)

    called = {"scores": False, "alert": False}

    def boom(*_a, **_k):
        called["scores"] = True
        raise AssertionError("compute_scores should not run")

    monkeypatch.setattr("src.features.compute_scores", boom)
    monkeypatch.setattr("src.alerts.send_alert", lambda *_a, **_k: called.__setitem__("alert", True))

    result = run_pipeline(month=12, year=2025, use_demo_fallback=False)
    assert result["status"] == "skipped_no_data"
    assert called["scores"] is False
    assert called["alert"] is False


def test_scheduler_skips_alerts_if_ingest_returns_none(monkeypatch, db_engine):
    monkeypatch.setattr("src.ingest.ingest_all_funds", lambda *a, **k: None)
    monkeypatch.setattr("src.db.holdings_count", lambda engine=None: 0)
    monkeypatch.setattr("src.db.init_schema", lambda: db_engine)
    result = run_pipeline(month=1, year=2025, use_demo_fallback=False)
    assert result["status"] == "skipped_no_data"


def test_default_run_processes_the_previous_month(db_engine, monkeypatch):
    """On the 15th, the current month's disclosures do not exist yet: run for last month."""
    import pandas as pd
    import scheduler as sched

    seen = {}
    monkeypatch.setattr("src.ingest.ingest_all_funds", lambda d=None, *a, **k: seen.setdefault("date", d) and pd.DataFrame())
    monkeypatch.setattr("src.db.holdings_count", lambda engine=None: 0)
    monkeypatch.setattr("src.db.init_schema", lambda: db_engine)
    sched.run_pipeline(use_demo_fallback=False)
    expected = (pd.Timestamp.today().replace(day=1) - pd.DateOffset(months=1)).strftime("%Y-%m-01")
    assert seen["date"] == expected
