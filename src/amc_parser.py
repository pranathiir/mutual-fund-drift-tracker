"""
Parse AMC monthly portfolio statements (the SEBI-mandated Excel disclosure).

Real files differ from tidy CSVs: one sheet per scheme (or several schemes per sheet),
title rows above the header ("<Scheme name>", "Portfolio as on 30 November 2025"),
section rows ("Equity & Equity related", "(a) Listed..."), sub-totals, values in Rs. lakhs,
debt/units rows mixed in. This module walks every sheet, finds each header row, attaches the
nearest scheme title, and keeps only equity-share rows (ISIN pattern INE....01...).
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from src.config import AUTO_TRACK, CATEGORY_MANDATES, FUNDS

log = logging.getLogger(__name__)

# Equity shares: INE + 4 issuer chars + "01" (security type) + 3 chars. Debt is ...07/08/14 etc.
EQUITY_ISIN_RE = re.compile(r"^INE[0-9A-Z]{4}01[0-9A-Z]{3}$")

HEADER_ALIASES = {
    "stock_name": ["name of the instrument", "name of instrument", "name of the security", "security name",
                   "instrument", "company name", "issuer"],
    "isin": ["isin"],
    "sector": ["industry / rating", "industry/rating", "industry", "sector", "rating"],
    "quantity": ["quantity", "qty", "no. of shares", "no of shares"],
    "market_value": ["market/fair value", "market / fair value", "market value", "fair value"],
    "pct_of_nav": ["% to nav", "% to net assets", "% to net asset", "% of nav", "% to aum", "% net assets"],
}
TITLE_WORDS = re.compile(r"\b(fund|scheme|plan|yojana|etf|fof|elss)\b", re.I)
NOT_TITLE = re.compile(r"^\s*(total|sub[\s-]*total|grand|net |equity|debt|listed|unlisted|mutual fund units|"
                       r"units of|money market|cash|derivative|name of)", re.I)
SUBTITLE_RE = re.compile(r"^\s*an?\s+(open|close|interval)[-\s]*ended\b", re.I)
EXCLUDE_TOKENS = {"index", "etf", "fof", "nifty", "sensex", "overseas", "international", "global", "liquid",
                  "debt", "gilt", "hybrid", "arbitrage", "balanced", "passive", "bond", "savings", "overnight"}


# --------------------------------------------------------------------------- names
def normalize_scheme(name: str) -> str:
    t = str(name or "").lower().replace("&", " and ")
    t = re.sub(r"[^a-z0-9 ]+", " ", t)
    t = re.sub(r"\b(large|mid|small|flexi|multi)\s*cap\b", r"\1cap", t)
    return re.sub(r"\s+", " ", t).strip()


def match_fund(scheme_name: str, funds: list[dict] | None = None) -> dict | None:
    """Return the most specific registry entry whose `match` phrases are contained in the scheme name."""
    norm = normalize_scheme(scheme_name)
    if "fund of fund" in norm:  # a fund-of-funds holds other funds, not stocks
        return None
    tokens = set(norm.split())
    best: tuple[int, dict] | None = None
    for fund in (FUNDS if funds is None else funds):
        for phrase in fund.get("match", []) or [fund["name"]]:
            ptoks = set(normalize_scheme(phrase).split())
            if not ptoks or not (ptoks <= tokens):
                continue
            if (tokens & EXCLUDE_TOKENS) - ptoks:
                continue
            # Do not let a plain "large cap" or "mid cap" phrase swallow a "Large & Mid Cap" fund.
            if "large" in tokens and "midcap" in tokens and not ({"large", "midcap"} <= ptoks):
                continue
            score = len(ptoks)
            if best is None or score > best[0]:
                best = (score, fund)
    return best[1] if best is not None else None


def infer_category(scheme_name: str) -> str | None:
    """Category from explicit words in the name only (no brand aliases)."""
    n = normalize_scheme(scheme_name)
    if set(n.split()) & EXCLUDE_TOKENS or "fund of fund" in n:
        return None
    checks = [("large and midcap", "Large & Mid Cap Fund"), ("largecap", "Large Cap Fund"),
              ("midcap", "Mid Cap Fund"), ("smallcap", "Small Cap Fund"), ("flexicap", "Flexi Cap Fund"),
              ("multicap", "Multi Cap Fund"), ("elss", "ELSS Fund"), ("tax saver", "ELSS Fund"),
              ("focused", "Focused Fund"), ("contra", "Contra Fund")]
    for key, cat in checks:
        if key in n:
            return cat if cat in CATEGORY_MANDATES else None
    return None


def slugify(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", normalize_scheme(name)).strip("-")[:40]


# --------------------------------------------------------------------------- cells
def _cells(row) -> list[str]:
    return ["" if pd.isna(v) else str(v).strip() for v in row.tolist()]


def _header_map(cells: list[str]) -> dict[str, int] | None:
    found: dict[str, int] = {}
    for j, cell in enumerate(cells):
        c = re.sub(r"\s+", " ", cell.lower())
        if not c:
            continue
        for key, aliases in HEADER_ALIASES.items():
            if key not in found and any(a in c for a in aliases):
                found[key] = j
                break
    return found if {"isin", "pct_of_nav", "stock_name"} <= set(found) else None


def _to_float(v) -> float:
    s = str(v).replace(",", "").replace("%", "").strip()
    if s in {"", "-", "nan", "NA", "N/A", "nil", "None"}:
        return 0.0
    try:
        return float(s)
    except ValueError:
        return 0.0


def _unit_divisor(header_cell: str) -> float:
    """Divisor converting the file's market-value unit to Rs. crore."""
    h = header_cell.lower()
    if "crore" in h or re.search(r"\bcr\b", h):
        return 1.0
    if "thousand" in h:
        return 10_000.0
    return 100.0  # SEBI format is Rs. in lakhs (also the safe default)


def _clean_title(text: str) -> str:
    t = re.sub(r"(?i)^\s*(monthly\s+)?portfolio(\s+statement)?\s+(of|for)\s+", "", text)
    t = re.sub(r"(?i)\s*[-–(]?\s*(portfolio\s+)?as\s+(on|at)\b.*$", "", t)
    return t.strip(" -:()")


def _extract_title(cells: list[str]) -> str | None:
    """Extract a scheme title from single-cell or [short_code, scheme_name] header rows."""
    texts = [c for c in cells if c]
    if len(texts) == 1:
        candidates = [texts[0]]
    elif len(texts) == 2:
        a, b = texts
        candidates = []
        if len(a) <= 16:
            candidates.append(b)
        if len(b) <= 16:
            candidates.append(a)
    else:
        return None
    for raw in candidates:
        if NOT_TITLE.match(raw) or SUBTITLE_RE.match(raw) or not TITLE_WORDS.search(raw):
            continue
        cleaned = _clean_title(raw)
        if cleaned and TITLE_WORDS.search(cleaned):
            return cleaned
    return None


def _find_statement_date(texts: list[str]) -> str | None:
    for t in texts:
        m = re.search(r"(?i)as\s+(?:on|at)\s*:?\s*(.+)$", t)
        if not m:
            continue
        raw = m.group(1).strip(" )")
        for dayfirst in (False, True):
            ts = pd.to_datetime(raw, errors="coerce", dayfirst=dayfirst)
            if pd.notna(ts):
                return ts.strftime("%Y-%m-01")
    return None


# --------------------------------------------------------------------------- parsing
@dataclass
class SchemeBlock:
    sheet: str
    scheme_name: str
    as_of_date: str | None
    rows: list[dict] = field(default_factory=list)


def parse_sheet(df: pd.DataFrame, sheet_name: str) -> list[SchemeBlock]:
    rows = [_cells(r) for _, r in df.iterrows()]
    header_idx = [i for i, c in enumerate(rows) if _header_map(c)]
    if not header_idx:
        return []
    stmt_date = _find_statement_date([c for r in rows[: header_idx[0] + 1] for c in r if c])

    blocks: list[SchemeBlock] = []
    title: str | None = None
    current: SchemeBlock | None = None
    colmap: dict[str, int] = {}
    divisor = 100.0

    for i, cells in enumerate(rows):
        hm = _header_map(cells)
        if hm:
            colmap = hm
            mv = cells[hm["market_value"]] if "market_value" in hm else ""
            divisor = _unit_divisor(mv)
            current = SchemeBlock(sheet_name, title or sheet_name, stmt_date)
            blocks.append(current)
            continue
        # A title only counts if a header row follows shortly (avoids "Mutual Fund Units" rows).
        if any(i < h <= i + 8 for h in header_idx):
            cleaned = _extract_title(cells)
            if cleaned:
                title, current = cleaned, None
                continue
        if current is None or not colmap:
            continue
        isin = cells[colmap["isin"]].upper() if colmap["isin"] < len(cells) else ""
        if not EQUITY_ISIN_RE.match(isin):
            continue
        pct = _to_float(cells[colmap["pct_of_nav"]])
        if pct <= 0:
            continue
        get = lambda k: cells[colmap[k]] if k in colmap and colmap[k] < len(cells) else ""  # noqa: E731
        current.rows.append({
            "isin": isin,
            "stock_name": get("stock_name").upper(),
            "sector": get("sector") or "Unknown",
            "pct_of_nav": pct,
            "quantity": _to_float(get("quantity")),
            "market_value_cr": _to_float(get("market_value")) / divisor,
        })
    out = []
    for b in blocks:
        if len(b.rows) < 3:
            continue
        if sum(r["pct_of_nav"] for r in b.rows) <= 1.5:  # file stores fractions, not percent
            for r in b.rows:
                r["pct_of_nav"] *= 100
        out.append(b)
    return out


def read_workbook(path: str | Path) -> dict[str, pd.DataFrame]:
    path = Path(path)
    return pd.read_excel(path, sheet_name=None, header=None, dtype=object)


def list_schemes(path: str | Path) -> list[SchemeBlock]:
    blocks: list[SchemeBlock] = []
    for name, df in read_workbook(path).items():
        blocks.extend(parse_sheet(df, name))
    return blocks


def parse_workbook(
    path: str | Path,
    as_of_date: str | None = None,
    funds: list[dict] | None = None,
    auto_track: bool | None = None,
) -> tuple[list[dict], list[str]]:
    """
    Returns (holding rows for tracked schemes, names of schemes seen but not tracked).
    ``as_of_date`` overrides the date printed in the file (use the month folder).
    """
    path = Path(path)
    auto = AUTO_TRACK if auto_track is None else auto_track
    out: list[dict] = []
    untracked: list[str] = []
    for block in list_schemes(path):
        fund = match_fund(block.scheme_name, funds)
        if fund is None and auto:
            cat = infer_category(block.scheme_name)
            if cat:
                fund = {"id": slugify(block.scheme_name), "name": block.scheme_name.title(), "category": cat}
        if fund is None:
            untracked.append(block.scheme_name)
            continue
        date = as_of_date or block.as_of_date
        if not date:
            log.warning("No statement date for %s in %s - skipped", block.scheme_name, path.name)
            continue
        for r in block.rows:
            out.append({**r, "scheme_code": str(fund["id"]), "fund_name": fund["name"],
                        "sebi_category": fund["category"], "as_of_date": date, "source": path.name[:120]})
    return out, untracked
