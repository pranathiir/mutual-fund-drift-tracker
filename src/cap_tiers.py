"""
Market-cap bucket lookup (large / mid / small) from the half-yearly NSE / AMFI lists.

SEBI classifies stocks by average market-cap rank: 1-100 large, 101-250 mid, 251+ small.
The list is republished every January and July, so a month must be scored with the list
that was *in force* for it. Lists are discovered in ``data/reference/``; the averaging
window printed in the file header is used to infer when each list applies (a list built
from Jul-Dec 2025 applies from 2026-01-01).

Matching order for a holding: ISIN (if the list has an ISIN column) -> exact normalised
company name -> NSE symbol -> fuzzy name (difflib, high cutoff). Anything not matched
stays ``other`` (unclassified) and is reported - never silently guessed.
"""

from __future__ import annotations

import difflib
import logging
import re
from dataclasses import dataclass, field
from datetime import date
from functools import lru_cache
from pathlib import Path

import pandas as pd

from src.config import RAW_DIR, REFERENCE_DIR

log = logging.getLogger(__name__)
_WARNED: set[tuple[str, str]] = set()

VALID_TIERS = {"large", "mid", "small"}
_DROP_WORDS = {"LIMITED", "LTD", "THE"}
_MONTHS = {
    m: i
    for i, m in enumerate(
        ["JANUARY", "FEBRUARY", "MARCH", "APRIL", "MAY", "JUNE", "JULY", "AUGUST",
         "SEPTEMBER", "OCTOBER", "NOVEMBER", "DECEMBER"],
        start=1,
    )
}


def normalize_name(name: str) -> str:
    """'Larsen & Toubro Ltd.' and 'LARSEN AND TOUBRO LIMITED' -> 'LARSEN AND TOUBRO'."""
    text = str(name or "").upper().replace("&", " AND ")
    text = re.sub(r"[^A-Z0-9 ]+", " ", text)
    text = re.sub(r"\bCO\b", "COMPANY", text)
    return " ".join(w for w in text.split() if w not in _DROP_WORDS)


@dataclass(eq=False)
class CapList:
    path: Path | None = None
    effective_from: date | None = None
    by_isin: dict[str, str] = field(default_factory=dict)
    by_name: dict[str, str] = field(default_factory=dict)
    by_symbol: dict[str, str] = field(default_factory=dict)
    _fuzzy_cache: dict[str, str | None] = field(default_factory=dict, repr=False)

    def __len__(self) -> int:
        return max(len(self.by_name), len(self.by_symbol), len(self.by_isin))

    def _fuzzy(self, norm: str) -> str | None:
        if len(norm) < 6:
            return None
        if norm not in self._fuzzy_cache:
            hit = difflib.get_close_matches(norm, list(self.by_name), n=1, cutoff=0.93)
            self._fuzzy_cache[norm] = self.by_name[hit[0]] if hit else None
        return self._fuzzy_cache[norm]

    def lookup(self, stock_name: str, isin: str = "") -> str:
        isin = str(isin or "").strip().upper()
        if isin and isin in self.by_isin:
            return self.by_isin[isin]
        norm = normalize_name(stock_name)
        if norm in self.by_name:
            return self.by_name[norm]
        # Some disclosures start with a ticker-like word ("RELIANCE ...").
        first = norm.split(" ")[0] if norm else ""
        if len(first) >= 4 and first in self.by_symbol:
            if any(n.startswith(first) and norm.startswith(n) for n in self.by_name):
                return self.by_symbol[first]
        return self._fuzzy(norm) or "other"


def _tier_from_rank(rank: int) -> str:
    return "large" if rank <= 100 else "mid" if rank <= 250 else "small"


def _effective_from_header(text: str) -> date | None:
    """'...from July 01, 2025 to December 31, 2025...' -> 2026-01-01 (day after the window)."""
    m = re.search(r"to\s+([A-Za-z]+)\s+(\d{1,2}),?\s+(\d{4})", str(text))
    if not m or m.group(1).upper() not in _MONTHS:
        return None
    month, year = _MONTHS[m.group(1).upper()], int(m.group(3))
    return date(year + (1 if month == 12 else 0), month % 12 + 1, 1)


def _read_frame(path: Path) -> tuple[pd.DataFrame, str]:
    """Return (frame with normalised column names, header text carrying the window)."""
    if path.suffix.lower() in {".xlsx", ".xls"}:
        raw = pd.read_excel(path, header=None, dtype=object)
    else:
        raw = pd.read_csv(path, header=None, dtype=object)
    header_idx = 0
    for i, row in raw.head(15).iterrows():
        vals = [str(v).strip().lower() for v in row.tolist()]
        if any("symbol" in v for v in vals) or any(v in {"rank", "sr no", "sr. no.", "s.no"} for v in vals):
            header_idx = i
            break
    header = [str(v).strip() for v in raw.iloc[header_idx].tolist()]
    df = raw.iloc[header_idx + 1:].copy()
    df.columns = header
    rename = {}
    for col in df.columns:
        key = str(col).strip().lower()
        if key in {"rank", "sr no", "sr. no.", "s.no", "sr.no."}:
            rename[col] = "rank"
        elif key in {"symbol", "nse symbol", "ticker"}:
            rename[col] = "symbol"
        elif key in {"company name", "company_name", "company", "name"}:
            rename[col] = "name"
        elif key == "isin":
            rename[col] = "isin"
        elif key == "cap_tier":
            rename[col] = "cap_tier"
    return df.rename(columns=rename), " ".join(header)


def load_cap_list(path: str | Path) -> CapList:
    path = Path(path)
    df, window_text = _read_frame(path)
    out = CapList(path=path, effective_from=_effective_from_header(window_text))
    for _, row in df.iterrows():
        tier = None
        if "cap_tier" in df.columns and str(row.get("cap_tier") or "").strip().lower() in VALID_TIERS:
            tier = str(row["cap_tier"]).strip().lower()
        elif "rank" in df.columns:
            rank = pd.to_numeric(row.get("rank"), errors="coerce")
            if pd.notna(rank):
                tier = _tier_from_rank(int(rank))
        if tier is None:
            continue
        name = normalize_name(row.get("name", ""))
        symbol = str(row.get("symbol") or "").strip().upper()
        isin = str(row.get("isin") or "").strip().upper()
        if name:
            out.by_name[name] = tier
        if symbol and symbol != "NAN":
            out.by_symbol[symbol] = tier
        if isin and isin != "NAN":
            out.by_isin[isin] = tier
    log.info(
        "Cap list %s: large=%s mid=%s small=%s (effective from %s)",
        path.name,
        sum(v == "large" for v in out.by_name.values()),
        sum(v == "mid" for v in out.by_name.values()),
        sum(v == "small" for v in out.by_name.values()),
        out.effective_from or "unknown",
    )
    return out


def _candidate_paths() -> list[Path]:
    prefixes = ("nse_cap_list", "amfi_cap_list", "cap_tiers", "nse_cap_tiers")
    found: list[Path] = []
    # Generated demo fixtures in data/samples are deliberately NOT considered here.
    for folder in (REFERENCE_DIR, RAW_DIR):
        if folder.exists():
            for p in sorted(folder.iterdir()):
                if p.suffix.lower() in {".xlsx", ".xls", ".csv"} and p.stem.lower().startswith(prefixes):
                    found.append(p)
    return found


@lru_cache(maxsize=8)
def _load_cached(path_str: str, mtime: float) -> CapList:  # noqa: ARG001 - mtime busts the cache
    return load_cap_list(Path(path_str))


def get_cap_list(as_of_date: str | date | None = None, path: str | Path | None = None) -> CapList:
    """
    Pick the list in force for ``as_of_date``: the latest list whose effective_from is on or
    before that date. If every list starts later (e.g. a 2026 list used for 2025 holdings)
    the earliest list is used and a warning is logged - some tiers may differ from those in
    force at the time.
    """
    if path:
        return load_cap_list(path)
    paths = _candidate_paths()
    if not paths:
        log.warning("No cap list found in %s - holdings stay unclassified ('other')", REFERENCE_DIR)
        return CapList()
    lists = [_load_cached(str(p), p.stat().st_mtime) for p in paths]
    when = pd.Timestamp(as_of_date).date() if as_of_date else date.today()
    dated = [c for c in lists if c.effective_from is not None]
    undated = [c for c in lists if c.effective_from is None]
    eligible = [c for c in dated if c.effective_from <= when]
    if eligible:
        return max(eligible, key=lambda c: c.effective_from)
    if undated:
        return undated[0]
    chosen = min(dated, key=lambda c: c.effective_from)
    key = (str(chosen.path), when.strftime("%Y-%m"))
    if key in _WARNED:
        return chosen
    _WARNED.add(key)
    log.warning(
        "Cap list %s is effective from %s but holdings are for %s: some stocks may sit in a different "
        "tier than they did then. Add the earlier list to data/reference/ for exact results.",
        chosen.path.name if chosen.path else "?", chosen.effective_from, when,
    )
    return chosen


def load_cap_tiers(path: str | Path | None = None) -> tuple[dict, dict]:
    """Backward-compatible (by_symbol, by_name) view of the current list."""
    cap = get_cap_list(path=path) if path else get_cap_list()
    return cap.by_symbol, cap.by_name


def assign_cap_tier(
    stock_name: str,
    cap_by_symbol: dict | CapList,
    cap_by_name: dict | None = None,
    existing: str | None = None,
    isin: str = "",
) -> str:
    """
    Tier for one holding. An ``existing`` value is honoured only if it is a real tier
    (large/mid/small): the placeholder ``other`` must NOT short-circuit the lookup (that bug
    tagged every parsed holding as unclassified).
    """
    if existing and str(existing).strip().lower() in VALID_TIERS:
        return str(existing).strip().lower()
    if isinstance(cap_by_symbol, CapList):
        return cap_by_symbol.lookup(stock_name, isin)
    cap = CapList(by_symbol=dict(cap_by_symbol or {}))
    cap.by_name = {normalize_name(k): v for k, v in (cap_by_name or {}).items()}
    return cap.lookup(stock_name, isin)
