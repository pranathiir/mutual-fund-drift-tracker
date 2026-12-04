"""
Optional downloader for monthly AMC portfolio files listed in config/sources.yaml.

    python -m scripts.fetch_disclosures --month 2025-11

URL patterns differ per AMC and change over time, so none are pre-filled; add the ones you use.
Files land in data/disclosures/<YYYY-MM>/ and are skipped if already present. Failures are logged
and never raise: the pipeline simply works with whatever files exist.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd
import yaml

from src.config import CONFIG_DIR, DISCLOSURES_DIR
from src.http_client import http_get

log = logging.getLogger(__name__)


def _expand(url: str, ts: pd.Timestamp) -> str:
    return url.format(yyyy=ts.year, mm=f"{ts.month:02d}", Mon=ts.strftime("%b"), month=ts.strftime("%B"))


def fetch_month(as_of_date: str) -> list[Path]:
    cfg_path = CONFIG_DIR / "sources.yaml"
    if not cfg_path.exists():
        return []
    sources = (yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}).get("sources") or []
    ts = pd.Timestamp(as_of_date)
    folder = DISCLOSURES_DIR / ts.strftime("%Y-%m")
    saved: list[Path] = []
    for src in sources:
        if not src.get("enabled", True):
            continue
        url = _expand(src["url"], ts)
        suffix = Path(url.split("?")[0]).suffix or ".xlsx"
        target = folder / f"{src['name']}{suffix}"
        if target.exists():
            log.info("Already have %s", target.name)
            continue
        try:
            resp = http_get(url)
            resp.raise_for_status()
            folder.mkdir(parents=True, exist_ok=True)
            target.write_bytes(resp.content)
            saved.append(target)
            log.info("Downloaded %s (%s KB)", target.name, len(resp.content) // 1024)
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not download %s: %s", url, exc)
    return saved


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--month", required=True, help="YYYY-MM")
    a = ap.parse_args()
    print(fetch_month(a.month + "-01"))
