"""Flat CSV / normalised-table parsing (the simple path)."""

from __future__ import annotations

from pathlib import Path

from src.demo_data import write_sample_files
from src.disclosure import parse_amfi_portfolio, parse_disclosure_table

SAMPLES = Path(__file__).resolve().parent.parent / "data" / "samples"


def test_parse_sample_disclosure():
    write_sample_files()
    records = parse_amfi_portfolio(SAMPLES / "amfi_portfolio_disclosure_sample.csv", scheme_code="DEMO-LC-A",
                                   fund_name="DEMO Large Cap Fund A", sebi_category="Large Cap Fund",
                                   as_of_date="2025-12-01")
    assert len(records) >= 5
    assert records[0]["pct_of_nav"] > 0 and records[0]["isin"].startswith("IN")


def test_parser_skips_section_headers():
    csv = ("Name of the Instrument,ISIN,Industry / Rating,Quantity,Market/Fair Value,% to Net Assets\n"
           "Equity & Equity related,,,,,\nRELIANCE INDUSTRIES LTD,INE002A01018,Energy,1000,5000,8.5\nTotal,,,,,100\n")
    names = {r["stock_name"] for r in parse_disclosure_table(csv, scheme_code="X", as_of_date="2025-12-01")}
    assert "RELIANCE INDUSTRIES LTD" in names and "TOTAL" not in names
