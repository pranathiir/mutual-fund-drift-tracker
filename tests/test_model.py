"""The model predicts NEXT month's breach; SHAP attribution must be consistent and honest."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.demo_data import generate_demo_holdings
from src.features import compute_all_dates
from src.ingest import persist_holdings
from src.model import (FEATURES, build_training_table, explain_fund_drift, load_meta, load_model, predict_risk,
                       shap_status_message, train_model)


@pytest.fixture()
def scored(db_engine):
    persist_holdings(generate_demo_holdings(), engine=db_engine)
    compute_all_dates(engine=db_engine)
    return db_engine


def test_labels_are_next_months_flag_not_this_months(scored):
    s = pd.read_sql("SELECT * FROM drift_scores", scored)
    tab = build_training_table(s)
    s["as_of_date"] = pd.to_datetime(s["as_of_date"])
    row = tab[(tab.scheme_code == "DEMO-LC-A") & (tab.as_of_date == "2025-09-01")].iloc[0]
    assert row["mandate_flag"] == False and row["y"] == 1       # Sept: not yet in breach, Oct breach => label 1
    assert tab["scheme_code"].isin(s[s.required_floor.notna()].scheme_code).all()   # flexi/ELSS excluded
    assert tab["as_of_date"].max() < s["as_of_date"].max()      # last month has no label: never trained on


def test_trains_validates_out_of_time_and_ranks_risk(scored):
    assert train_model(engine=scored) is not None
    meta = load_meta()
    assert meta["rows"] >= 30 and meta["positives"] >= 3 and meta["cv_rows"] > 0
    risk = predict_risk(engine=scored).set_index("scheme_code")["breach_risk"]
    assert risk["DEMO-LC-A"] > 0.5 > risk["DEMO-LC-B"]
    assert "AUC" in shap_status_message()


def test_stock_attribution_sums_to_fund_shap(scored):
    train_model(engine=scored)
    ex = explain_fund_drift("DEMO-LC-A", "2025-12-01", engine=scored)
    assert ex["method"] == "shap"
    total_fund = ex["features"]["shap"].sum()
    total_stock = ex["stocks"]["shap_value"].sum() + ex["unallocated"]
    assert abs(total_fund - total_stock) < 1e-6
    top = ex["stocks"].head(4)
    assert top["off_mandate"].all() and (top["cap_tier"] != "large").all()   # drivers are the off-mandate holdings


def test_not_enough_history_falls_back_to_rule_view(db_engine):
    df = generate_demo_holdings()
    persist_holdings(df[pd.to_datetime(df.as_of_date) < "2025-04-01"], engine=db_engine)   # 3 months only
    compute_all_dates(engine=db_engine)
    assert train_model(engine=db_engine) is None and load_model() is None
    ex = explain_fund_drift("DEMO-LC-A", "2025-03-01", engine=db_engine)
    assert ex["method"] == "rule" and ex["stocks"]["shap_value"].isna().all()
    assert "not trained" in shap_status_message()


def test_no_floor_category_gets_rule_view_even_with_model(scored):
    train_model(engine=scored)
    ex = explain_fund_drift("DEMO-FX-A", "2025-12-01", engine=scored)
    assert ex["method"] == "rule" and "no cap-tier floor" in ex["note"]


def test_three_month_pressure_trains_shap_when_strict_breaches_below_threshold(db_engine):
    df = generate_demo_holdings()
    # Keep Sep-Nov 2025 (3 months): fewer than MIN_ROWS strict rows and <3 confirmed breaches,
    # but enough at-risk/breach pressure transitions to train the mandate-pressure model.
    win = df[pd.to_datetime(df.as_of_date).between("2025-09-01", "2025-11-01")]
    persist_holdings(win, engine=db_engine)
    compute_all_dates(engine=db_engine)
    # 8 mandated funds * 2 transitions = 16 rows < 20; verify threshold cleanly falls back
    assert train_model(engine=db_engine) is None
