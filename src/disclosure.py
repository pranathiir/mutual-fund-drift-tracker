"""Parse AMFI / AMC monthly portfolio disclosure files (CSV, Excel, text)."""

from __future__ import annotations

import io
import re
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import FUND_REGISTRY

COLUMN_ALIASES = {
    "scheme_code": [
        "scheme code",
        "scheme_code",
        "schemecode",
        "scheme no",
        "amfi code",
    ],
    "fund_name": ["scheme name", "fund name", "fund_name", "scheme"],
    "isin": ["isin", "isin code"],
    "stock_name": [
        "name of the instrument",
        "name of instrument",
        "instrument name",
        "instrument",
        "stock name",
        "stock",
        "company name",
        "company",
        "security name",
        "name",
    ],
    "sector": [
        "industry / rating",
        "industry/rating",
        "industry",
        "sector",
        "rating",
    ],
    "quantity": ["quantity", "qty", "no of shares", "shares"],
    "market_value_cr": [
        "market/fair value",
        "market / fair value",
        "market value (rs. in lakhs)",
        "market value rs in lakhs",
        "market value",
        "fair value",
        "value",
        "market_value_cr",
    ],
    "pct_of_nav": [
        "% to net assets",
        "% to nav",
        "% of nav",
        "% of aum",
        "pct_of_nav",
        "percent to nav",
        "% nav",
        "weight",
        "% to net asset",
    ],
    "as_of_date": ["as of date", "as_of_date", "date", "portfolio date", "month"],
    "sebi_category": ["category", "sebi category", "sebi_category"],
}

SKIP_NAME_PATTERNS = re.compile(
    r"^(equity|debt|money market|treasury|cash|others|total|sub[- ]?total|"
    r"listed|unlisted|a\)|b\)|c\)|i\)|ii\)|iii\)|derivatives|futures|options|"
    r"mutual fund units|index|etf)",
    re.I,
)
ISIN_RE = re.compile(r"^IN[A-Z0-9]{10}$", re.I)


def _norm_header(value: Any) -> str:
    text = str(value or "").strip().lower()
    text = text.replace("\n", " ").replace("\r", " ")
    text = re.sub(r"\s+", " ", text)
    return text


def map_columns(columns) -> dict[str, str]:
    mapping: dict[str, str] = {}
    used = set()
    normalized = {_norm_header(c): c for c in columns}
    for target, aliases in COLUMN_ALIASES.items():
        for alias in aliases:
            for header_norm, original in normalized.items():
                if original in used:
                    continue
                if header_norm == alias or header_norm.startswith(alias):
                    mapping[original] = target
                    used.add(original)
                    break
            if target in mapping.values():
                break
    return mapping


def _read_tabular(raw: str | bytes | Path | pd.DataFrame) -> pd.DataFrame:
    if isinstance(raw, pd.DataFrame):
        return raw.copy()
    if isinstance(raw, Path):
        return _read_path(raw)
    if isinstance(raw, bytes):
        return _read_bytes(raw)
    text = str(raw)
    path_guess = Path(text)
    if path_guess.exists() and path_guess.is_file():
        return _read_path(path_guess)
    buffer = io.StringIO(text)
    try:
        return pd.read_csv(buffer)
    except Exception:
        buffer.seek(0)
        return pd.read_csv(buffer, sep="\t")


def _read_path(path: Path) -> pd.DataFrame:
    suffix = path.suffix.lower()
    if suffix in {".xlsx", ".xls"}:
        frames = pd.read_excel(path, sheet_name=None, header=None)
        return _best_sheet(frames)
    if suffix in {".csv", ".txt"}:
        for sep in (",", "\t", "|"):
            try:
                df = pd.read_csv(path, sep=sep)
                if df.shape[1] >= 3:
                    return df
            except Exception:
                continue
        return pd.read_csv(path)
    raise ValueError(f"Unsupported disclosure file type: {path}")


def _read_bytes(raw: bytes) -> pd.DataFrame:
    if raw[:2] == b"PK" or raw[:8] == b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1":
        frames = pd.read_excel(io.BytesIO(raw), sheet_name=None, header=None)
        return _best_sheet(frames)
    text = raw.decode("utf-8", errors="replace")
    return _read_tabular(text)


def _best_sheet(frames: dict[str, pd.DataFrame]) -> pd.DataFrame:
    best = None
    best_score = -1
    for df in frames.values():
        promoted = _promote_header(df)
        mapped = map_columns(promoted.columns)
        score = len(mapped) + promoted.shape[0] / 1000.0
        if score > best_score:
            best_score = score
            best = promoted
    return best if best is not None else next(iter(frames.values()))


def _promote_header(df: pd.DataFrame) -> pd.DataFrame:
    """Find the header row in AMC sheets that start with titles / blank rows."""
    if df.empty:
        return df
    scan = df.head(25)
    best_idx = 0
    best_hits = -1
    for i, row in scan.iterrows():
        headers = [_norm_header(v) for v in row.tolist()]
        hits = 0
        blob = " | ".join(headers)
        for aliases in COLUMN_ALIASES.values():
            if any(a in blob for a in aliases):
                hits += 1
        if hits > best_hits:
            best_hits = hits
            best_idx = i
    if best_hits >= 2:
        header = [_norm_header(v) or f"col_{j}" for j, v in enumerate(df.iloc[best_idx].tolist())]
        out = df.iloc[best_idx + 1 :].copy()
        out.columns = header
        return out.reset_index(drop=True)
    df = df.copy()
    df.columns = [_norm_header(c) for c in df.columns]
    return df


def _to_float(value: Any) -> float:
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return 0.0
    text = str(value).replace(",", "").replace("%", "").strip()
    if text in {"", "-", "NA", "N/A", "nil"}:
        return 0.0
    try:
        return float(text)
    except ValueError:
        return 0.0


def _clean_isin(value: Any) -> str:
    text = str(value or "").strip().upper()
    if ISIN_RE.match(text):
        return text
    return text if text and text not in {"NAN", "NONE", "-"} else ""


def parse_disclosure_table(
    raw: str | bytes | Path | pd.DataFrame,
    scheme_code: str | None = None,
    fund_name: str | None = None,
    sebi_category: str | None = None,
    as_of_date: str | None = None,
) -> list[dict]:
    """
    Parse an official-format monthly portfolio disclosure into holding dicts.

    Rows without ISIN and without a plausible instrument name are skipped
    (section headers, cash buckets, totals).
    """
    df = _read_tabular(raw)
    if df.empty:
        return []
    df = _promote_header(df)
    mapping = map_columns(df.columns)
    if not mapping:
        return []
    df = df.rename(columns=mapping)
    records: list[dict] = []

    default_name, default_cat = FUND_REGISTRY.get(
        str(scheme_code or ""), (fund_name or "Unknown Fund", sebi_category or "Flexi Cap Fund")
    )
    fund_name = fund_name or default_name
    sebi_category = sebi_category or default_cat

    for _, row in df.iterrows():
        name = str(row.get("stock_name", "") or "").strip()
        isin = _clean_isin(row.get("isin", ""))
        if not name or SKIP_NAME_PATTERNS.search(name):
            continue
        if len(name) < 3:
            continue
        pct = _to_float(row.get("pct_of_nav", 0))
        if pct <= 0 and not isin:
            continue
        if pct < 0:
            continue
        row_scheme = str(row.get("scheme_code", "") or "").strip()
        if scheme_code and row_scheme and row_scheme not in {scheme_code, str(int(scheme_code)) if scheme_code.isdigit() else scheme_code}:
            continue
        if scheme_code is None and row_scheme:
            sc = row_scheme.split(".")[0]
        else:
            sc = scheme_code or row_scheme or "UNKNOWN"
        sc = str(sc).split(".")[0]
        row_fund = str(row.get("fund_name", "") or "").strip() or fund_name
        row_cat = str(row.get("sebi_category", "") or "").strip() or sebi_category
        row_date = row.get("as_of_date", as_of_date)
        if pd.isna(row_date) or row_date in {"", "nan", None}:
            row_date = as_of_date
        if row_date is not None:
            row_date = str(pd.Timestamp(row_date).strftime("%Y-%m-%d"))
        value = _to_float(row.get("market_value_cr", 0))
        # AMC files often report market value in lakhs; convert large values to crore.
        header_joined = " ".join(str(c) for c in mapping)
        if "lakh" in header_joined.lower() or value > 10_000:
            value = value / 100.0
        records.append(
            {
                "scheme_code": sc,
                "fund_name": row_fund,
                "sebi_category": row_cat,
                "isin": isin,
                "stock_name": name.upper(),
                "sector": str(row.get("sector", "") or "Unknown").strip() or "Unknown",
                "pct_of_nav": pct,
                "quantity": _to_float(row.get("quantity", 0)),
                "market_value_cr": value,
                "as_of_date": row_date,
                "source": "disclosure",
            }
        )
    return records


def parse_amfi_portfolio(
    raw: str | bytes | Path | pd.DataFrame,
    scheme_code: str,
    fund_name: str,
    sebi_category: str,
    as_of_date: str,
) -> list[dict]:
    """Backward-compatible wrapper used by tests and the ingest pipeline."""
    return parse_disclosure_table(
        raw,
        scheme_code=scheme_code,
        fund_name=fund_name,
        sebi_category=sebi_category,
        as_of_date=as_of_date,
    )


def parse_normalized_csv(path: str | Path) -> list[dict]:
    df = pd.read_csv(path)
    return parse_disclosure_table(df)
