"""
End-to-end orchestration.

    python -m src.pipeline bootstrap     # incremental: ingest any new month folders, score, train, alert
    python -m src.pipeline backfill      # rebuild everything from data/disclosures/*
    python -m src.pipeline demo          # (re)load the labelled synthetic demo set

``bootstrap`` is what the Docker/hosted start-up runs: with no data it loads the demo set; when you
commit real disclosures under data/disclosures/<YYYY-MM>/ it ingests only the months not yet in the DB.
"""

from __future__ import annotations

import argparse
import logging

import pandas as pd

from src.db import get_engine, holdings_count, init_schema, read_sql

log = logging.getLogger(__name__)


def _db_months(eng) -> set[str]:
    df = read_sql("SELECT DISTINCT as_of_date FROM raw_holdings", eng)
    return {pd.Timestamp(v).strftime("%Y-%m-01") for v in df["as_of_date"]} if not df.empty else set()


def rescore_and_alert(eng, dates: list[str] | None = None, email_last: bool = False) -> dict:
    """Score all months, (re)train, store next-month risk, then write alerts month by month."""
    from src.alerts import send_alert
    from src.features import compute_all_dates
    from src.model import predict_risk, train_model

    compute_all_dates(engine=eng)
    try:
        train_model(engine=eng)
        predict_risk(engine=eng)
    except Exception as exc:  # noqa: BLE001 - model is an enhancement, never a blocker
        log.warning("Model step skipped: %s", exc)
    all_dates = sorted(_db_months(eng))
    todo = dates or all_dates
    for d in todo:
        send_alert(d, engine=eng, email=email_last and d == all_dates[-1])
    return {"months": len(all_dates), "alerted_months": len(todo)}


def seed_demo(eng=None) -> dict:
    from src.demo_data import seed_demo_if_empty

    eng = init_schema(eng)
    n = seed_demo_if_empty(eng, force=True)
    out = rescore_and_alert(eng)
    return {"mode": "demo", "rows": n, **out}


def backfill(eng=None, email_last: bool = False) -> dict:
    from src.ingest import discover_months, ingest_month

    eng = init_schema(eng)
    months = discover_months()
    if not months:
        return {"mode": "real", "months": 0, "note": "no files in data/disclosures/<YYYY-MM>/"}
    for m in months:
        ingest_month(m, eng)
    return {"mode": "real", **rescore_and_alert(eng, email_last=email_last)}


def bootstrap(eng=None, force_demo: bool = False) -> dict:
    from src.ingest import discover_months, ingest_month

    eng = init_schema(eng)
    if force_demo:
        return seed_demo(eng)
    from src.data_access import data_source

    months = discover_months()
    # Synthetic demo months never count as "already loaded": real files replace them (ingest purges demo).
    have = set() if data_source(eng) == "demo" else _db_months(eng)
    new = [m for m in months if m not in have]
    if new:
        for m in new:
            ingest_month(m, eng)
        return {"mode": "real", "new_months": new, **rescore_and_alert(eng, dates=None)}
    if holdings_count(eng) == 0:
        log.warning("No disclosure files found - loading SYNTHETIC DEMO data.")
        return seed_demo(eng)
    return {"mode": "existing", "holdings": holdings_count(eng)}


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["bootstrap", "backfill", "demo"])
    a = ap.parse_args()
    eng = get_engine()
    print({"bootstrap": bootstrap, "backfill": backfill, "demo": seed_demo}[a.command](eng))


if __name__ == "__main__":
    main()
