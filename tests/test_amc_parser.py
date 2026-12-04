"""AMC workbooks differ from tidy CSVs: one sheet per scheme, titles above headers, section rows."""

from __future__ import annotations

import pandas as pd
from openpyxl import Workbook

from src.amc_parser import infer_category, match_fund, parse_workbook
from tests.conftest import HDR, write_amc_workbook

FUNDS = [
    {"id": "A1", "name": "Alpha Large Cap Fund", "category": "Large Cap Fund", "match": ["alpha large cap"]},
    {"id": "B1", "name": "Beta Small Cap Fund", "category": "Small Cap Fund", "match": ["beta small cap"]},
    {"id": "M1", "name": "Mirae Large & Midcap", "category": "Large & Mid Cap Fund", "match": ["mirae asset large and midcap"]},
    {"id": "M2", "name": "Mirae Large Cap", "category": "Large Cap Fund", "match": ["mirae asset large cap"]},
]
ROWS = [("HDFC Bank Limited", "INE040A01034", "Banks", 0.095), ("Infosys Limited", "INE009A01021", "IT", 0.057),
        ("ITC Limited", "INE154A01025", "FMCG", 0.040)]


def test_every_scheme_in_every_sheet_is_parsed(tmp_path):
    f = write_amc_workbook(tmp_path / "a.xlsx", {"Alpha Large Cap Fund": ROWS, "Beta Small Cap Fund": ROWS},
                           "November 30, 2025")
    rows, untracked = parse_workbook(f, funds=FUNDS)
    df = pd.DataFrame(rows)
    assert set(df["scheme_code"]) == {"A1", "B1"}          # old parser: only one sheet, 'UNKNOWN' fund
    assert (df.groupby("scheme_code").size() == 3).all()
    assert set(df["as_of_date"]) == {"2025-11-01"}


def test_multiple_schemes_stacked_on_one_sheet(tmp_path):
    f = write_amc_workbook(tmp_path / "b.xlsx", {"Alpha Large Cap Fund": ROWS, "Beta Small Cap Fund": ROWS},
                           "30-Nov-2025", one_sheet=True)
    rows, _ = parse_workbook(f, funds=FUNDS)
    assert {r["scheme_code"] for r in rows} == {"A1", "B1"}


def test_only_equity_shares_and_values_converted_to_crore(tmp_path):
    f = write_amc_workbook(tmp_path / "c.xlsx", {"Alpha Large Cap Fund": ROWS}, "November 30, 2025")
    rows, _ = parse_workbook(f, funds=FUNDS)
    assert all(r["isin"].startswith("INE") and r["isin"][7:9] == "01" for r in rows)   # NCD (…08…) excluded
    hdfc = next(r for r in rows if r["isin"] == "INE040A01034")
    assert abs(hdfc["pct_of_nav"] - 9.5) < 1e-9
    # the fixture writes 9.5 in a '(Rs. in Lakhs)' column: 9.5 lakh = 0.095 crore
    assert abs(hdfc["market_value_cr"] - 0.095) < 1e-9


def test_fractional_percentages_are_rescaled(tmp_path):
    wb = Workbook(); ws = wb.active
    ws.append(["Alpha Large Cap Fund"]); ws.append(HDR)
    for n, isin, sec, pct in ROWS:
        ws.append([n, isin, sec, 1, 10, pct])         # 0.095 style: fractions of 1
    wb.save(tmp_path / "d.xlsx")
    rows, _ = parse_workbook(tmp_path / "d.xlsx", as_of_date="2025-11-01", funds=FUNDS)
    assert abs(sum(r["pct_of_nav"] for r in rows) - 19.2) < 1e-6


def test_untracked_and_index_funds_are_reported_not_ingested(tmp_path):
    f = write_amc_workbook(tmp_path / "e.xlsx", {"Alpha Large Cap Fund": ROWS, "Gamma Nifty 50 Index Fund": ROWS,
                                                 "Delta Liquid Fund": ROWS}, "November 30, 2025")
    rows, untracked = parse_workbook(f, funds=FUNDS)
    assert {r["scheme_code"] for r in rows} == {"A1"}
    assert len(untracked) == 2


def test_scheme_matching_handles_name_variants():
    assert match_fund("Mirae Asset Large & Midcap Fund", FUNDS)["id"] == "M1"
    assert match_fund("Mirae Asset Large Cap Fund", FUNDS)["id"] == "M2"          # not confused with Large & Mid
    assert match_fund("BETA SMALLCAP FUND", FUNDS)["id"] == "B1"                  # 'Small Cap' == 'Smallcap'
    assert match_fund("Beta Small Cap Fund Of Fund", FUNDS) is None               # FoF excluded
    assert infer_category("Foo Mid-Cap Fund") == "Mid Cap Fund"
    assert infer_category("Foo Nifty Midcap 150 Index Fund") is None
    # Order-independent matching: Mid Cap before Large & Mid Cap must not swallow Large & Mid Cap.
    reversed_funds = [
        {"id": "MID", "name": "ABSL Midcap", "category": "Mid Cap Fund", "match": ["aditya birla sun life midcap"]},
        {"id": "LM", "name": "ABSL Large & Mid", "category": "Large & Mid Cap Fund",
         "match": ["aditya birla sun life large and midcap"]},
    ]
    assert match_fund("ADITYA BIRLA SUN LIFE LARGE & MID CAP FUND", reversed_funds)["id"] == "LM"


def test_two_cell_title_and_sebi_subtitle_ignored(tmp_path):
    wb = Workbook()
    ws = wb.active
    ws.title = "ADVG"
    ws.append(["ADVG", "ADITYA BIRLA SUN LIFE LARGE & MID CAP FUND"])
    ws.append(["An open-ended equity scheme investing in both large cap and mid cap stocks"])
    ws.append(["Portfolio Statement as on October 31, 2026"])
    ws.append(HDR)
    for n, isin, sec, pct in ROWS:
        ws.append([n, isin, sec, 1000, pct * 100, pct])
    path = tmp_path / "absl_style.xlsx"
    wb.save(path)
    funds = [{"id": "ABSL-LM", "name": "ABSL Large & Mid", "category": "Large & Mid Cap Fund",
              "match": ["aditya birla sun life large and midcap"]}]
    rows, untracked = parse_workbook(path, funds=funds)
    assert len(rows) == 3 and untracked == []
    assert {r["scheme_code"] for r in rows} == {"ABSL-LM"}
