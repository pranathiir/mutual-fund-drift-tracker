"""
SYNTHETIC demo data - fictional funds with made-up holdings.

Nothing here describes a real fund. Fund names are deliberately fictional ("DEMO ...") and every
row carries source='demo' so the dashboard can label it and real data can replace it. The stocks
are real listed companies only so cap-tier logic has realistic inputs; the weights are invented.

Each demo fund follows a scripted path for the share of NAV in its mandated cap tier, including
gradual drifts that cross the SEBI floor, so the scoring, alerts and early-warning model can all
be exercised offline.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import SAMPLES_DIR
from src.db import get_engine, holdings_count, init_schema

UNIVERSE = [
    # symbol-like name, isin, sector, cap_tier
    ("RELIANCE INDUSTRIES LTD", "INE002A01018", "Energy", "large"),
    ("HDFC BANK LTD", "INE040A01034", "Financials", "large"),
    ("ICICI BANK LTD", "INE090A01021", "Financials", "large"),
    ("INFOSYS LTD", "INE009A01021", "Information Technology", "large"),
    ("TATA CONSULTANCY SERVICES LTD", "INE467B01029", "Information Technology", "large"),
    ("BHARTI AIRTEL LTD", "INE397D01024", "Communication Services", "large"),
    ("ITC LTD", "INE154A01025", "Consumer Staples", "large"),
    ("LARSEN AND TOUBRO LTD", "INE018A01030", "Industrials", "large"),
    ("STATE BANK OF INDIA", "INE062A01020", "Financials", "large"),
    ("HINDUSTAN UNILEVER LTD", "INE030A01027", "Consumer Staples", "large"),
    ("AXIS BANK LTD", "INE238A01034", "Financials", "large"),
    ("BAJAJ FINANCE LTD", "INE296A01024", "Financials", "large"),
    ("MARUTI SUZUKI INDIA LTD", "INE585B01010", "Consumer Discretionary", "large"),
    ("SUN PHARMACEUTICAL INDUSTRIES LTD", "INE044A01036", "Health Care", "large"),
    ("KOTAK MAHINDRA BANK LTD", "INE237A01028", "Financials", "large"),
    ("PERSISTENT SYSTEMS LTD", "INE262H01021", "Information Technology", "mid"),
    ("TRENT LTD", "INE849A01020", "Consumer Discretionary", "mid"),
    ("CUMMINS INDIA LTD", "INE298A01020", "Industrials", "mid"),
    ("FEDERAL BANK LTD", "INE171A01029", "Financials", "mid"),
    ("ASTRAL LTD", "INE006I01046", "Industrials", "mid"),
    ("AU SMALL FINANCE BANK LTD", "INE949L01017", "Financials", "mid"),
    ("POLYCAB INDIA LTD", "INE455K01017", "Industrials", "mid"),
    ("SUPREME INDUSTRIES LTD", "INE195A01028", "Materials", "mid"),
    ("KEI INDUSTRIES LTD", "INE878B01027", "Industrials", "small"),
    ("CERA SANITARYWARE LTD", "INE739E01017", "Industrials", "small"),
    ("KIRLOSKAR OIL ENGINES LTD", "INE146O01019", "Industrials", "small"),
    ("CENTURY PLYBOARDS LTD", "INE348B01021", "Materials", "small"),
    ("EID PARRY INDIA LTD", "INE126A01031", "Consumer Staples", "small"),
    ("RATNAMANI METALS AND TUBES LTD", "INE703B01027", "Materials", "small"),
    ("CHAMBAL FERTILISERS LTD", "INE085A01013", "Materials", "small"),
    ("AFFLE INDIA LTD", "INE00WC01027", "Communication Services", "small"),
]

MONTHS = pd.date_range("2025-01-01", periods=12, freq="MS")
CASH = 0.04  # share of NAV not in equities

# id, name, category, AUM (Rs cr), path: month_idx -> (large, mid, small) share of NAV
def _lc(a):   # large-cap style: required tier is large
    return lambda i: (a[i], (0.96 - a[i]) * 0.7, (0.96 - a[i]) * 0.3)
def _sc(a):
    return lambda i: ((0.96 - a[i]) * 0.4, (0.96 - a[i]) * 0.6, a[i])
def _mc(a):
    return lambda i: ((0.96 - a[i]) * 0.4, a[i], (0.96 - a[i]) * 0.6)
def _lm(large, mid):
    return lambda i: (large[i], mid[i], max(0.0, 0.96 - large[i] - mid[i]))
def _fx(l, m, s):
    return lambda i: (l, m, s)

def _series(base, changes):
    out = [base] * 12
    for k, v in changes.items():
        out[k] = v
    return out

DEMO_FUNDS = [
    ("DEMO-LC-A", "DEMO Large Cap Fund A", "Large Cap Fund", 42000,
     _lc([0.90, 0.90, 0.90, 0.90, 0.90, 0.90, 0.88, 0.85, 0.82, 0.78, 0.74, 0.70])),
    ("DEMO-LC-B", "DEMO Large Cap Fund B", "Large Cap Fund", 31000, _lc(_series(0.91, {}))),
    ("DEMO-LC-C", "DEMO Large Cap Fund C", "Large Cap Fund", 18000,
     _lc([0.90, 0.90, 0.90, 0.90, 0.86, 0.82, 0.77, 0.76, 0.82, 0.88, 0.90, 0.90])),
    ("DEMO-SC-A", "DEMO Small Cap Fund A", "Small Cap Fund", 15000,
     _sc([0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.80, 0.70, 0.66, 0.60, 0.56])),
    ("DEMO-SC-B", "DEMO Small Cap Fund B", "Small Cap Fund", 9000, _sc(_series(0.78, {}))),
    ("DEMO-MC-A", "DEMO Mid Cap Fund A", "Mid Cap Fund", 24000,
     _mc([0.78, 0.78, 0.78, 0.78, 0.70, 0.66, 0.62, 0.60, 0.66, 0.72, 0.75, 0.75])),
    ("DEMO-MC-B", "DEMO Mid Cap Fund B", "Mid Cap Fund", 12000, _mc(_series(0.76, {}))),
    ("DEMO-LM-A", "DEMO Large & Mid Cap Fund A", "Large & Mid Cap Fund", 8000,
     _lm(_series(0.45, {}), [0.45, 0.45, 0.45, 0.45, 0.45, 0.40, 0.36, 0.32, 0.30, 0.30, 0.36, 0.40])),
    ("DEMO-FX-A", "DEMO Flexi Cap Fund A", "Flexi Cap Fund", 20000, _fx(0.55, 0.25, 0.16)),
    ("DEMO-FX-B", "DEMO Flexi Cap Fund B", "Flexi Cap Fund", 11000, _fx(0.40, 0.30, 0.26)),
    ("DEMO-EL-A", "DEMO ELSS Tax Saver Fund A", "ELSS Fund", 6000, _fx(0.60, 0.25, 0.11)),
]

_POOL = {t: [u for u in UNIVERSE if u[3] == t] for t in ("large", "mid", "small")}


def _count(tier: str, share: float) -> int:
    if share < 0.01:
        return 0
    return int(min(len(_POOL[tier]), max(2, round(share * len(_POOL[tier]) * 1.6))))


def _fund_rows(code, name, category, aum, path, month_idx, rng_seed) -> list[dict]:
    shares = dict(zip(("large", "mid", "small"), path(month_idx)))
    # a stable, fund-specific ordering of each pool keeps holdings continuous month to month
    order_rng = np.random.default_rng(sum(map(ord, code)))
    rng = np.random.default_rng(rng_seed + month_idx)
    rows = []
    for tier, share in shares.items():
        n = _count(tier, share)
        if n == 0:
            continue
        pool = [_POOL[tier][j] for j in order_rng.permutation(len(_POOL[tier]))][:n]
        w = np.power(0.88, np.arange(n)) * rng.uniform(0.92, 1.08, size=n)
        w = w / w.sum() * share * 100
        for (stock, isin, sector, cap), pct in zip(pool, w):
            rows.append({
                "scheme_code": code, "fund_name": name, "sebi_category": category,
                "isin": isin, "stock_name": stock, "sector": sector,
                "pct_of_nav": round(float(pct), 4),
                "quantity": round(float(pct) * aum * 1e5 / 1000, 0),
                "market_value_cr": round(float(pct) / 100 * aum, 2),
                "cap_tier": cap, "as_of_date": MONTHS[month_idx].strftime("%Y-%m-%d"),
                "source": "demo",
            })
    return rows


def generate_demo_holdings() -> pd.DataFrame:
    rows: list[dict] = []
    for code, name, category, aum, path in DEMO_FUNDS:
        for i in range(len(MONTHS)):
            rows += _fund_rows(code, name, category, aum, path, i, rng_seed=7)
    return pd.DataFrame(rows)


def write_sample_files(df: pd.DataFrame | None = None) -> None:
    df = df if df is not None else generate_demo_holdings()
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    df.to_csv(SAMPLES_DIR / "normalized_holdings.csv", index=False)

    # Official-style disclosure columns (single flat table) for CSV parser tests.
    latest = df[df["as_of_date"] == df["as_of_date"].max()].copy()
    official = pd.DataFrame(
        {
            "Scheme Code": latest["scheme_code"],
            "Scheme Name": latest["fund_name"],
            "Name of the Instrument": latest["stock_name"],
            "ISIN": latest["isin"],
            "Industry / Rating": latest["sector"],
            "Quantity": latest["quantity"],
            "Market/Fair Value": latest["market_value_cr"] * 100,  # lakhs
            "% to Net Assets": latest["pct_of_nav"],
            "Category": latest["sebi_category"],
            "As of Date": latest["as_of_date"],
        }
    )
    official.to_csv(SAMPLES_DIR / "amfi_portfolio_disclosure_sample.csv", index=False)



def seed_demo_if_empty(engine=None, force: bool = False) -> int:
    """Load the synthetic demo set when the DB has no rows (or force=True)."""
    from src.ingest import persist_holdings

    eng = init_schema(engine)
    if not force and holdings_count(eng) > 0:
        return 0
    df = generate_demo_holdings()
    write_sample_files(df)
    persist_holdings(df, engine=eng, replace=True)
    return len(df)


def ensure_sample_files() -> None:
    if not (SAMPLES_DIR / "amfi_portfolio_disclosure_sample.csv").exists():
        write_sample_files()
