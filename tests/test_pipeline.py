"""End to end on REAL-FORMAT files (AMC-style workbooks through the real NSE list), plus demo bootstrap."""

from __future__ import annotations

import pandas as pd
import pytest

import src.amc_parser as amc
from src.db import holdings_count, read_sql
from src.pipeline import bootstrap
from tests.conftest import write_amc_workbook

LARGE = [("HDFC Bank Limited", "INE040A01034", "Banks"), ("Reliance Industries Limited", "INE002A01018", "Oil"),
         ("ICICI Bank Limited", "INE090A01021", "Banks"), ("Infosys Limited", "INE009A01021", "IT"),
         ("ITC Limited", "INE154A01025", "FMCG"), ("Bharti Airtel Limited", "INE397D01024", "Telecom")]
MID = [("KEI Industries Limited", "INE878B01027", "Industrial")]   # mid-cap in the NSE list used here
FUNDS = [{"id": "RT-LC", "name": "Real-format Large Cap", "category": "Large Cap Fund", "match": ["rformat large cap"]}]


def _month_file(folder, month, large_share):
    d = folder / month
    d.mkdir()
    n = len(LARGE)
    rows = [(nm, i, s, large_share / n) for nm, i, s in LARGE] + [(nm, i, s, (0.95 - large_share) / len(MID))
                                                                  for nm, i, s in MID]
    write_amc_workbook(d / "amc.xlsx", {"Rformat Large Cap Fund": rows},
                       pd.Timestamp(month + "-01").strftime("%B 28, %Y"))


def test_real_format_months_flow_to_correct_flags(db_engine, isolate_artifacts, monkeypatch):
    monkeypatch.setattr(amc, "FUNDS", FUNDS)
    for month, share in [("2025-10", 0.88), ("2025-11", 0.83), ("2025-12", 0.70)]:
        _month_file(isolate_artifacts, month, share)

    result = bootstrap(db_engine)
    assert result["mode"] == "real" and holdings_count(db_engine) > 0

    h = read_sql("SELECT * FROM raw_holdings", db_engine)
    assert set(h["source"]) == {"amc.xlsx"}                                # no demo rows
    assert (h[h.stock_name.str.contains("HDFC")]["cap_tier"] == "large").all()   # the original bug: all 'other'
    assert (h["cap_tier"] == "other").mean() == 0

    s = read_sql("SELECT * FROM drift_scores ORDER BY as_of_date", db_engine)
    assert list(s["status"]) == ["ok", "at_risk", "breach"] or list(s["status"])[-1] == "breach"
    assert s.iloc[-1]["mandate_shortfall"] == pytest.approx(0.10, abs=0.011)
    alerts = read_sql("SELECT * FROM alerts_log", db_engine)
    assert "new_breach" in set(alerts["alert_type"])


def test_bootstrap_is_incremental_and_never_reingests(db_engine, isolate_artifacts, monkeypatch):
    monkeypatch.setattr(amc, "FUNDS", FUNDS)
    _month_file(isolate_artifacts, "2025-10", 0.88)
    bootstrap(db_engine)
    n1 = holdings_count(db_engine)
    assert bootstrap(db_engine)["mode"] == "existing"                    # nothing new: no-op
    _month_file(isolate_artifacts, "2025-11", 0.86)
    assert bootstrap(db_engine)["new_months"] == ["2025-11-01"]
    assert holdings_count(db_engine) > n1


def test_real_data_replaces_demo_instead_of_mixing(db_engine, isolate_artifacts, monkeypatch):
    monkeypatch.setattr(amc, "FUNDS", FUNDS)
    assert bootstrap(db_engine)["mode"] == "demo"                        # no files -> labelled demo
    assert set(read_sql("SELECT DISTINCT source FROM raw_holdings", db_engine)["source"]) == {"demo"}
    _month_file(isolate_artifacts, "2025-12", 0.88)
    bootstrap(db_engine)
    assert "demo" not in set(read_sql("SELECT DISTINCT source FROM raw_holdings", db_engine)["source"])
    assert read_sql("SELECT COUNT(*) c FROM drift_scores WHERE scheme_code LIKE 'DEMO-%'", db_engine)["c"][0] == 0
