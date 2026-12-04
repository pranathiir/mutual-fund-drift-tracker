"""
Ingestion: AMC portfolio disclosures -> raw_holdings.

Convention: drop each month's files in ``data/disclosures/<YYYY-MM>/`` (xlsx / xls / csv /
zip of those). The folder name sets the as-of month, so files from different months can
never be mixed up. Re-ingesting a month replaces that fund-month (idempotent).

CLI:
    python -m src.ingest --month 2025-11          # ingest one month folder
    python -m src.ingest --all                    # every folder under data/disclosures
    python -m src.ingest --list-schemes FILE.xlsx # show scheme names found in a file
    python -m src.ingest --demo                   # load the labelled synthetic demo set
"""

from __future__ import annotations

import argparse
import logging
import zipfile
from pathlib import Path

import pandas as pd
from sqlalchemy import delete, text

from src.amc_parser import list_schemes, parse_workbook
from src.cap_tiers import assign_cap_tier, get_cap_list
from src.config import DISCLOSURES_DIR
from src.db import alerts_log, drift_scores, get_engine, holdings_count, init_schema, raw_holdings

log = logging.getLogger(__name__)

HOLDING_COLUMNS = [
    "scheme_code", "fund_name", "sebi_category", "isin", "stock_name", "sector",
    "pct_of_nav", "market_value_cr", "cap_tier", "as_of_date", "source",
]
TABLE_SUFFIXES = {".xlsx", ".xls", ".csv"}


# --------------------------------------------------------------------------- persistence
def purge_demo(engine=None) -> None:
    """Remove synthetic rows (source='demo') so demo and real data are never mixed."""
    engine = engine or get_engine()
    with engine.begin() as conn:
        conn.execute(delete(raw_holdings).where(raw_holdings.c.source == "demo"))
        conn.execute(delete(drift_scores).where(drift_scores.c.scheme_code.like("DEMO-%")))
        conn.execute(delete(alerts_log).where(alerts_log.c.scheme_code.like("DEMO-%")))


def persist_holdings(rows: list[dict] | pd.DataFrame, engine=None, replace: bool = True) -> pd.DataFrame:
    """Classify cap tiers, then write rows. Returns the persisted frame."""
    engine = engine or get_engine()
    init_schema(engine)
    df = pd.DataFrame(rows).copy()
    if df.empty:
        return df
    for col, default in {"sector": "Unknown", "isin": "", "market_value_cr": 0.0, "source": "upload",
                         "cap_tier": "other"}.items():
        if col not in df.columns:
            df[col] = default
    df["stock_name"] = df["stock_name"].astype(str).str.upper().str.strip()
    df["pct_of_nav"] = pd.to_numeric(df["pct_of_nav"], errors="coerce").fillna(0.0)
    df["as_of_date"] = pd.to_datetime(df["as_of_date"]).dt.strftime("%Y-%m-01")

    # Tier lookup uses the cap list that was in force for each month (resolved once per month).
    df = df.reset_index(drop=True)
    for date, idx in df.groupby("as_of_date").groups.items():
        cap = get_cap_list(date)
        for i in idx:
            df.at[i, "cap_tier"] = assign_cap_tier(
                df.at[i, "stock_name"], cap, existing=df.at[i, "cap_tier"], isin=df.at[i, "isin"])
    df = df[df["pct_of_nav"] > 0][HOLDING_COLUMNS]

    if (df["source"] != "demo").any():
        purge_demo(engine)
    if replace:
        with engine.begin() as conn:
            for (code, date), _ in df.groupby(["scheme_code", "as_of_date"]):
                conn.execute(delete(raw_holdings).where(
                    (raw_holdings.c.scheme_code == code) & (raw_holdings.c.as_of_date == pd.Timestamp(date).date())
                ))
    out = df.copy()
    out["as_of_date"] = pd.to_datetime(out["as_of_date"]).dt.date
    out.to_sql("raw_holdings", engine, if_exists="append", index=False)
    return df


# --------------------------------------------------------------------------- files
def month_folder(as_of_date: str) -> Path:
    return DISCLOSURES_DIR / pd.Timestamp(as_of_date).strftime("%Y-%m")


def discover_months() -> list[str]:
    """['2025-01-01', ...] for every YYYY-MM folder that contains at least one file."""
    months = []
    for p in sorted(DISCLOSURES_DIR.iterdir()) if DISCLOSURES_DIR.exists() else []:
        try:
            ts = pd.Timestamp(p.name + "-01")
        except ValueError:
            continue
        if p.is_dir() and any(f.is_file() and f.name != "README.md" for f in p.iterdir()):
            months.append(ts.strftime("%Y-%m-01"))
    return months


def _expand(files: list[Path]) -> list[Path]:
    out: list[Path] = []
    for f in files:
        if f.suffix.lower() == ".zip":
            target = f.parent / f"_unzipped_{f.stem}"
            target.mkdir(exist_ok=True)
            with zipfile.ZipFile(f) as z:
                z.extractall(target)
            out.extend(sorted(p for p in target.rglob("*") if p.suffix.lower() in TABLE_SUFFIXES))
        elif f.suffix.lower() in TABLE_SUFFIXES:
            out.append(f)
    return out


def ingest_file(path: str | Path, as_of_date: str, engine=None) -> tuple[pd.DataFrame, list[str]]:
    """Parse one AMC file for the given month. Returns (persisted holdings, untracked scheme names)."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        from src.disclosure import parse_normalized_csv
        rows = parse_normalized_csv(path)
        for r in rows:
            r["as_of_date"], r["source"] = as_of_date, path.name
        return persist_holdings(rows, engine), []
    rows, untracked = parse_workbook(path, as_of_date=as_of_date)
    return persist_holdings(rows, engine), untracked


def summarize(df: pd.DataFrame, untracked: list[str] | None = None) -> dict:
    if df.empty:
        return {"funds": 0, "rows": 0, "unclassified_pct": None}
    per = df.groupby("scheme_code")["pct_of_nav"].sum()
    unclassified = df.loc[df["cap_tier"] == "other", "pct_of_nav"].sum() / df["pct_of_nav"].sum()
    return {"funds": int(df["scheme_code"].nunique()), "rows": int(len(df)),
            "unclassified_pct": round(float(unclassified) * 100, 1),
            "equity_coverage_range": (round(float(per.min()), 1), round(float(per.max()), 1)),
            "untracked_schemes": len(untracked or [])}


def ingest_month(as_of_date: str, engine=None) -> pd.DataFrame:
    """Ingest every file in data/disclosures/<YYYY-MM>/ and report what was (not) found."""
    engine = engine or get_engine()
    init_schema(engine)
    folder = month_folder(as_of_date)
    files = _expand(sorted(p for p in folder.iterdir() if p.is_file())) if folder.exists() else []
    if not files:
        log.warning("No disclosure files in %s", folder)
        return pd.DataFrame(columns=HOLDING_COLUMNS)
    frames, untracked_all = [], []
    for f in files:
        try:
            df, untracked = ingest_file(f, as_of_date, engine)
        except Exception as exc:  # one bad file must not stop the month
            log.error("Could not parse %s: %s", f.name, exc)
            continue
        log.info("  %s: %s rows, %s funds", f.name, len(df), df["scheme_code"].nunique() if len(df) else 0)
        frames.append(df)
        untracked_all += untracked
    out = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=HOLDING_COLUMNS)
    from src.config import FUNDS
    missing = [f["name"] for f in FUNDS if str(f["id"]) not in set(out.get("scheme_code", []))]
    if len(out) and missing:
        log.warning("Tracked funds NOT found in %s files: %s", as_of_date[:7], ", ".join(missing))
    log.info("Ingested %s: %s", as_of_date[:7], summarize(out, untracked_all))
    return out


def ingest_all_funds(as_of_date: str | None = None, engine=None, use_demo_fallback: bool = True) -> pd.DataFrame:
    """
    Month ingestion used by the scheduler. Falls back to the labelled demo set only when the
    database has no data at all and ``use_demo_fallback`` is true (never overwrites real data).
    """
    engine = engine or get_engine()
    init_schema(engine)
    if as_of_date:
        df = ingest_month(as_of_date, engine)
        if len(df):
            return df
    if use_demo_fallback and holdings_count(engine) == 0:
        from src.demo_data import seed_demo_if_empty
        seed_demo_if_empty(engine)
        log.warning("No real disclosures available - loaded SYNTHETIC DEMO data (source='demo').")
    return pd.DataFrame(columns=HOLDING_COLUMNS)


def ingest_csv(path: str | Path, engine=None, as_of_date: str | None = None) -> int:
    """Upload helper: normalised CSV or AMC workbook. ``as_of_date`` overrides the file's date."""
    path = Path(path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        rows, _ = parse_workbook(path, as_of_date=as_of_date)
        return len(persist_holdings(rows, engine))
    from src.disclosure import parse_normalized_csv
    rows = parse_normalized_csv(path)
    for r in rows:
        r.setdefault("source", path.name)
        if as_of_date:
            r["as_of_date"] = as_of_date
    return len(persist_holdings(rows, engine))


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--month", help="YYYY-MM")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--list-schemes", metavar="FILE")
    ap.add_argument("--demo", action="store_true")
    a = ap.parse_args()
    if a.list_schemes:
        for b in list_schemes(a.list_schemes):
            print(f"[{b.sheet}] {b.scheme_name}  ({len(b.rows)} equity rows, as of {b.as_of_date})")
        return
    if a.demo:
        from src.demo_data import seed_demo_if_empty
        print("demo rows:", seed_demo_if_empty(force=True))
        return
    months = discover_months() if a.all else ([pd.Timestamp(a.month + "-01").strftime("%Y-%m-01")] if a.month else [])
    if not months:
        ap.print_help()
    for m in months:
        ingest_month(m)


if __name__ == "__main__":
    main()
