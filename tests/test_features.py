"""Mandate, concentration and style purity are distinct; the breach test follows the actual SEBI floor."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.demo_data import generate_demo_holdings
from src.features import (compute_all_dates, compute_scores, derive_status, hhi_score, mandate_metrics,
                          style_purity_score)
from src.ingest import persist_holdings


def _h(rows):
    return pd.DataFrame(rows, columns=["stock_name", "sector", "cap_tier", "pct_of_nav"])


def test_mandate_ignores_concentration():
    concentrated = _h([("A", "Fin", "large", 80), ("B", "Fin", "large", 15), ("C", "En", "mid", 5)])
    diversified_off = _h([(f"S{i}", f"Sec{i}", "small", 10) for i in range(10)])
    assert mandate_metrics(concentrated, "Large Cap Fund")["adherence"] >= 0.95
    assert mandate_metrics(diversified_off, "Large Cap Fund")["adherence"] < 0.30
    assert hhi_score(concentrated) > hhi_score(diversified_off)


def test_headroom_and_shortfall_use_nav_not_renormalised_equity():
    """85% large of a 95%-invested fund is 85% of NAV (floor 80%): compliant with 5pp headroom."""
    df = _h([("A", "x", "large", 85), ("B", "y", "mid", 10)])
    m = mandate_metrics(df, "Large Cap Fund")
    assert abs(m["headroom"] - 0.05) < 1e-9 and m["shortfall"] == 0


def test_large_and_mid_uses_binding_floor():
    df = _h([("A", "x", "large", 60), ("B", "y", "mid", 25), ("C", "z", "small", 10)])
    m = mandate_metrics(df, "Large & Mid Cap Fund")
    assert m["required_tier"] == "mid" and abs(m["shortfall"] - 0.10) < 1e-9


def test_flag_follows_the_real_floor_not_an_adherence_of_0_70():
    """Old rule flagged only below adherence 0.70 (a Large Cap fund with <50% large caps)."""
    df = _h([("A", "x", "large", 70), ("B", "y", "mid", 30)])         # 10pp under an 80% floor
    m = mandate_metrics(df, "Large Cap Fund")
    assert m["adherence"] > 0.70 and m["shortfall"] > 0.01            # old code: no flag. New: breach.


def test_unclassified_holdings_downgrade_to_unverified_not_false_alarm(db_engine):
    rows = [("A", "x", "large", 50), ("B", "y", "other", 38), ("C", "z", "mid", 8)]
    m = mandate_metrics(_h(rows), "Large Cap Fund")
    assert m["shortfall"] > 0.01 and m["shortfall_best"] <= 0.01      # breach only if 'other' is not large cap
    assert derive_status(False, True, False, False, False) == "unverified"


def test_style_purity_renormalises_when_no_peers():
    assert style_purity_score(1, 1, 1, 1) == 1.0
    assert style_purity_score(np.nan, np.nan, np.nan, 0.9) == 0.9
    assert style_purity_score(0.2, 0.2, 0.2, 0.2) < style_purity_score(1, 1, 1, 1)


def test_demo_year_statuses_match_scripted_drifts(db_engine):
    persist_holdings(generate_demo_holdings(), engine=db_engine)
    compute_all_dates(engine=db_engine)
    s = pd.read_sql("SELECT * FROM drift_scores", db_engine)
    s["m"] = pd.to_datetime(s["as_of_date"]).dt.month
    st = lambda code, m: s[(s.scheme_code == code) & (s.m == m)]["status"].iloc[0]  # noqa: E731
    assert st("DEMO-LC-A", 8) == "ok"
    assert st("DEMO-LC-A", 9) == "at_risk"                 # early warning one month before the breach
    assert st("DEMO-LC-A", 10) == "breach" and st("DEMO-LC-A", 12) == "breach"
    assert st("DEMO-LC-C", 7) == "breach" and st("DEMO-LC-C", 10) == "ok"     # breach then recovery
    assert all(st("DEMO-LC-B", m) == "ok" for m in range(1, 13))               # stable fund never flagged
    assert (s[s.sebi_category.isin(["Flexi Cap Fund", "ELSS Fund"])]["status"] == "ok").all()


def test_compute_scores_persists_and_is_idempotent(db_engine):
    persist_holdings(generate_demo_holdings(), engine=db_engine)
    a = compute_scores("2025-12-01", engine=db_engine)
    compute_scores("2025-12-01", engine=db_engine)
    stored = pd.read_sql("SELECT * FROM drift_scores", db_engine)
    assert len(stored) == len(a)                           # re-running a month does not duplicate rows
    for col in ["headroom", "status", "unclassified_share", "equity_coverage", "mandate_flag", "drift_reasons"]:
        assert col in stored.columns
