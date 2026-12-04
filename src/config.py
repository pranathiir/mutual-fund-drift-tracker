"""Paths and runtime configuration. SQLite is the default; Postgres is opt-in."""

from __future__ import annotations

import os
from pathlib import Path

import yaml
from dotenv import load_dotenv

load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"                    # ad-hoc uploads (legacy location)
SAMPLES_DIR = DATA_DIR / "samples"            # generated parser fixtures
REFERENCE_DIR = DATA_DIR / "reference"        # NSE/AMFI market-cap lists
DISCLOSURES_DIR = DATA_DIR / "disclosures"    # <YYYY-MM>/<amc files>
PROCESSED_DIR = DATA_DIR / "processed"
REPORTS_DIR = PROJECT_ROOT / "reports"
LOG_DIR = PROJECT_ROOT / "logs"
CONFIG_DIR = PROJECT_ROOT / "config"

for _d in (DATA_DIR, RAW_DIR, SAMPLES_DIR, REFERENCE_DIR, DISCLOSURES_DIR, PROCESSED_DIR, REPORTS_DIR, LOG_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DEFAULT_SQLITE_PATH = PROCESSED_DIR / "drift_tracker.db"

# --- thresholds -------------------------------------------------------------
# A mandate is "breached" when the shortfall against a cap-tier floor exceeds this
# many fractions of NAV (0.01 = 1 percentage point; absorbs rounding/cash noise).
MANDATE_TOLERANCE = float(os.getenv("MANDATE_TOLERANCE", "0.01"))
# Adherence below this is labelled "severe" in messages (it no longer sets the flag).
MANDATE_DRIFT_THRESHOLD = float(os.getenv("MANDATE_DRIFT_THRESHOLD", "0.70"))
STYLE_PURITY_THRESHOLD = float(os.getenv("STYLE_PURITY_THRESHOLD", "0.70"))
MOM_DRIFT_THRESHOLD = float(os.getenv("MOM_DRIFT_THRESHOLD", "0.25"))
# Rule-based early warning: within this much of a floor (fraction of NAV) and falling.
WARN_HEADROOM = float(os.getenv("WARN_HEADROOM", "0.03"))
# Model early warning: predicted probability of breach next month.
RISK_THRESHOLD = float(os.getenv("RISK_THRESHOLD", "0.50"))
# Data-quality guards.
MAX_UNCLASSIFIED_SHARE = float(os.getenv("MAX_UNCLASSIFIED_SHARE", "0.15"))
MIN_EQUITY_COVERAGE = float(os.getenv("MIN_EQUITY_COVERAGE", "0.80"))

HTTP_TIMEOUT = int(os.getenv("HTTP_TIMEOUT", "20"))
HTTP_RETRIES = int(os.getenv("HTTP_RETRIES", "3"))
USER_AGENT = os.getenv(
    "HTTP_USER_AGENT",
    "MutualFundDriftTracker/1.0 (research; public-data)",
)

# SEBI category floors, as a fraction of NAV. Reference values for screening, not a
# legal compliance determination.
CATEGORY_MANDATES = {
    "Large Cap Fund": {"large": 0.80},
    "Mid Cap Fund": {"mid": 0.65},
    "Small Cap Fund": {"small": 0.65},
    "Large & Mid Cap Fund": {"large": 0.35, "mid": 0.35},
    "Multi Cap Fund": {"large": 0.25, "mid": 0.25, "small": 0.25},
    "Flexi Cap Fund": {},
    "ELSS Fund": {},
    "Focused Fund": {},
    "Value Fund": {},
    "Contra Fund": {},
}


def load_funds_config(path: Path | None = None) -> dict:
    path = path or (CONFIG_DIR / "funds.yaml")
    if not path.exists():
        return {"auto_track": False, "funds": []}
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    data.setdefault("auto_track", False)
    data.setdefault("funds", [])
    return data


_FUNDS_CFG = load_funds_config()
FUNDS: list[dict] = _FUNDS_CFG["funds"]
AUTO_TRACK: bool = bool(_FUNDS_CFG["auto_track"])
# id -> (display name, category); kept for backwards compatibility.
FUND_REGISTRY = {str(f["id"]): (f["name"], f["category"]) for f in FUNDS}


def sqlite_url(path: Path | str) -> str:
    resolved = Path(path).expanduser().resolve()
    return "sqlite:///" + resolved.as_posix()


def get_database_url() -> str:
    """
    SQLite by default. Postgres only when USE_POSTGRES is truthy *and* DATABASE_URL is
    set (a stray DATABASE_URL in .env is ignored otherwise). Hosted platforms that
    inject DATABASE_URL (Render, Railway, Neon...) can set USE_POSTGRES=true.
    """
    use_pg = os.getenv("USE_POSTGRES", "").strip().lower() in {"1", "true", "yes"}
    if use_pg:
        url = (os.getenv("DATABASE_URL") or "").strip()
        if url.startswith("postgres://"):  # SQLAlchemy needs the postgresql:// scheme
            url = "postgresql://" + url[len("postgres://"):]
        if url:
            return url
    override = os.getenv("SQLITE_PATH")
    if override:
        return sqlite_url(override)
    return sqlite_url(DEFAULT_SQLITE_PATH)
