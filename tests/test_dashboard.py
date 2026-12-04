"""Dashboard renders every tab for breach / no-floor / earliest-month cases without errors."""

from __future__ import annotations

import pytest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.data_access import data_source, load_holdings, load_scores, prepare_workspace
from src.db import holdings_count

APP = Path(__file__).resolve().parent.parent / "dashboard" / "app.py"


def test_empty_workspace_seeds_labelled_demo(db_engine):
    assert holdings_count(db_engine) == 0
    status = prepare_workspace()
    assert status["holdings"] > 0 and status["demo"] is True
    assert data_source(db_engine) == "demo"
    assert {"headroom", "status", "breach_risk", "style_purity_score"} <= set(load_scores(db_engine).columns)
    assert not load_holdings(db_engine).empty


@pytest.mark.parametrize("fund", ["DEMO Large Cap Fund A", "DEMO Flexi Cap Fund A", "DEMO Large & Mid Cap Fund A"])
def test_app_renders_without_exceptions(db_engine, fund):
    at = AppTest.from_file(str(APP), default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert any("SYNTHETIC DEMO DATA" in w.value for w in at.warning)          # demo data is always labelled
    at.sidebar.selectbox[1].select(fund).run()
    assert not at.exception, [e.value for e in at.exception]
    at.sidebar.selectbox[0].select(at.sidebar.selectbox[0].options[-1]).run()   # earliest month: no previous data
    assert not at.exception, [e.value for e in at.exception]
