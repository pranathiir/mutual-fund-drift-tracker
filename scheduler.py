"""Monthly pipeline. Skips scoring/alerts when ingestion produced no usable data."""

from __future__ import annotations

import logging
import sys
from datetime import datetime

import pandas as pd
from dotenv import load_dotenv

load_dotenv()

from src.config import LOG_DIR  # noqa: E402

LOG_DIR.mkdir(parents=True, exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[
        logging.FileHandler(LOG_DIR / "scheduler.log", encoding="utf-8"),
        logging.StreamHandler(sys.stdout),
    ],
)
log = logging.getLogger(__name__)


def run_pipeline(month: int | None = None, year: int | None = None, use_demo_fallback: bool = False) -> dict:
    from src.alerts import send_alert
    from src.db import holdings_count, init_schema
    from src.features import compute_scores
    from src.ingest import ingest_all_funds
    from src.model import train_model

    if month is None or year is None:
        # Portfolios for month M are published by ~the 10th of M+1, so a run on the 15th
        # processes the PREVIOUS month (the current month's files do not exist yet).
        prev = pd.Timestamp(datetime.now()).replace(day=1) - pd.DateOffset(months=1)
        month, year = month or prev.month, year or prev.year
    date_str = f"{year}-{month:02d}-01"

    log.info("=" * 55)
    log.info("Pipeline starting for %s", date_str)
    log.info("=" * 55)

    init_schema()
    try:  # optional: download this month's files listed in config/sources.yaml (no-op if none)
        from scripts.fetch_disclosures import fetch_month

        fetch_month(date_str)
    except Exception as exc:  # noqa: BLE001
        log.warning("Download step skipped: %s", exc)
    ingested = None
    try:
        ingested = ingest_all_funds(date_str, use_demo_fallback=use_demo_fallback)
    except Exception as exc:  # noqa: BLE001
        log.error("Ingestion failed: %s", exc, exc_info=True)
        return {"status": "ingest_failed", "date": date_str, "rows": 0}

    usable = ingested is not None and not getattr(ingested, "empty", True)
    if not usable and holdings_count() == 0:
        log.warning("No usable holdings after ingestion — skipping scores, model, and alerts.")
        return {"status": "skipped_no_data", "date": date_str, "rows": 0}

    if not usable:
        log.warning("Ingestion returned no new rows; not running alerts on empty ingest.")
        return {"status": "skipped_no_data", "date": date_str, "rows": 0}

    try:
        compute_scores(date_str)
    except Exception as exc:  # noqa: BLE001
        log.error("Feature computation failed: %s", exc, exc_info=True)
        return {"status": "scores_failed", "date": date_str, "rows": len(ingested)}

    try:
        from src.features import compute_all_dates
        from src.model import predict_risk

        compute_all_dates()          # re-score history so features/labels are consistent
        train_model()
        predict_risk()
    except Exception as exc:  # noqa: BLE001
        log.warning("Model training skipped: %s", exc)

    try:
        send_alert(date_str)
    except Exception as exc:  # noqa: BLE001
        log.warning("Alert skipped: %s", exc)

    log.info("Pipeline complete.")
    return {"status": "ok", "date": date_str, "rows": len(ingested)}


def start_scheduler() -> None:
    from apscheduler.events import EVENT_JOB_ERROR, EVENT_JOB_EXECUTED
    from apscheduler.schedulers.blocking import BlockingScheduler

    scheduler = BlockingScheduler(timezone="Asia/Kolkata")
    scheduler.add_listener(lambda e: log.info("Job '%s' completed.", e.job_id), EVENT_JOB_EXECUTED)
    scheduler.add_listener(lambda e: log.error("Job '%s' failed: %s", e.job_id, e.exception), EVENT_JOB_ERROR)
    scheduler.add_job(
        run_pipeline,
        trigger="cron",
        day=15,
        hour=9,
        minute=0,
        id="monthly_pipeline",
        misfire_grace_time=3600,
        max_instances=1,
    )
    log.info("Scheduler started — 15th of each month 09:00 IST. Ctrl+C to stop.")
    try:
        scheduler.start()
    except (KeyboardInterrupt, SystemExit):
        log.info("Scheduler stopped.")


if __name__ == "__main__":
    if len(sys.argv) == 1:
        start_scheduler()
    elif sys.argv[1] == "now":
        print(run_pipeline())
    elif sys.argv[1] == "demo":
        print(run_pipeline(use_demo_fallback=True))
    elif len(sys.argv) == 3:
        print(run_pipeline(month=int(sys.argv[2]), year=int(sys.argv[1])))
    else:
        print("Usage:")
        print("  python scheduler.py            # scheduled mode")
        print("  python scheduler.py now        # run current month")
        print("  python scheduler.py demo       # run with demo fallback")
        print("  python scheduler.py 2025 12    # specific month")
