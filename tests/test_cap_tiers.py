"""Regression tests for the bug that tagged every parsed holding as unclassified ('other')."""

from __future__ import annotations

import pandas as pd

from src.cap_tiers import CapList, assign_cap_tier, get_cap_list, normalize_name
from src.ingest import persist_holdings


def test_normalize_name_variants_agree():
    assert normalize_name("Larsen & Toubro Ltd.") == normalize_name("LARSEN AND TOUBRO LIMITED")
    assert normalize_name("Tata Power Co Ltd") == normalize_name("The Tata Power Company Limited")


def test_real_nse_list_classifies_known_large_caps():
    cap = get_cap_list("2026-02-01")
    for name in ["HDFC BANK LTD", "Reliance Industries Limited", "TATA CONSULTANCY SERVICES LTD",
                 "Larsen & Toubro Limited", "ICICI BANK LTD"]:
        assert cap.lookup(name) == "large", name


def test_unknown_company_stays_unclassified_not_guessed():
    assert get_cap_list("2026-02-01").lookup("Some Unlisted Private Company") == "other"


def test_placeholder_other_does_not_short_circuit_lookup():
    """The original bug: existing='other' returned immediately and the lookup never ran."""
    cap = get_cap_list("2026-02-01")
    assert assign_cap_tier("HDFC BANK LTD", cap, existing="other") == "large"
    assert assign_cap_tier("HDFC BANK LTD", cap, existing=None) == "large"
    assert assign_cap_tier("ANY NAME", cap, existing="mid") == "mid"  # real tiers are honoured


def test_persist_holdings_classifies_rows_that_arrive_without_a_tier(db_engine):
    rows = [{"scheme_code": "X", "fund_name": "X", "sebi_category": "Large Cap Fund", "isin": i,
             "stock_name": n, "sector": "s", "pct_of_nav": 10.0, "as_of_date": "2026-02-01"}
            for n, i in [("HDFC BANK LTD", "INE040A01034"), ("INFOSYS LTD", "INE009A01021"),
                         ("ITC LTD", "INE154A01025")]]
    out = persist_holdings(rows, engine=db_engine)
    assert set(out["cap_tier"]) == {"large"}


def test_list_effective_date_selection(tmp_path, monkeypatch):
    import src.cap_tiers as ct

    def mk(name, header_to, tier_name):
        p = tmp_path / name
        pd.DataFrame([["Rank", "Symbol", "Company Name", f"Average market cap from July 01, 2024 to {header_to} (Rs.)"],
                      [1, "AAA", tier_name, 1.0]]).to_csv(p, header=False, index=False)
        return p

    a = mk("nse_cap_list_a.csv", "December 31, 2024", "ALPHA LTD")     # effective 2025-01-01
    b = mk("nse_cap_list_b.csv", "June 30, 2025", "BETA LTD")          # effective 2025-07-01
    monkeypatch.setattr(ct, "_candidate_paths", lambda: [a, b])
    ct._load_cached.cache_clear()
    assert get_cap_list("2025-03-01").path.name == "nse_cap_list_a.csv"
    assert get_cap_list("2025-09-01").path.name == "nse_cap_list_b.csv"
    assert get_cap_list("2024-06-01").path.name == "nse_cap_list_a.csv"   # earlier than any list: falls back + warns
