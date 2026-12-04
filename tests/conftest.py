"""Isolate tests: temp SQLite DB, temp reports/model/disclosure folders."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
from openpyxl import Workbook

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HDR = ["Name of the Instrument", "ISIN", "Industry / Rating", "Quantity", "Market/Fair Value (Rs. in Lakhs)", "% to NAV"]


@pytest.fixture()
def db_engine(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_POSTGRES", "false")
    monkeypatch.setenv("SQLITE_PATH", str(tmp_path / "test.db"))
    monkeypatch.delenv("DATABASE_URL", raising=False)
    from src.db import init_schema, reset_engine_cache

    reset_engine_cache()
    engine = init_schema()
    yield engine
    engine.dispose()
    reset_engine_cache()


@pytest.fixture(autouse=True)
def isolate_artifacts(tmp_path, monkeypatch):
    """Never write models / reports / downloaded files into the real project folders."""
    import src.alerts as alerts
    import src.ingest as ingest
    import src.model as model

    monkeypatch.setattr(alerts, "REPORTS_DIR", tmp_path / "reports")
    (tmp_path / "reports").mkdir()
    monkeypatch.setattr(model, "MODEL_PATH", tmp_path / "model.pkl")
    monkeypatch.setattr(model, "META_PATH", tmp_path / "meta.json")
    folder = tmp_path / "disclosures"
    folder.mkdir()
    monkeypatch.setattr(ingest, "DISCLOSURES_DIR", folder)
    monkeypatch.delenv("EMAIL_FROM", raising=False)
    return folder


def write_amc_workbook(path: Path, schemes: dict[str, list[tuple[str, str, str, float]]], date_text: str,
                       one_sheet: bool = False) -> Path:
    """Build an AMC-style workbook. schemes: {title: [(name, isin, sector, pct), ...]}."""
    wb = Workbook()
    wb.remove(wb.active)
    ws = None
    for i, (title, rows) in enumerate(schemes.items()):
        if ws is None or not one_sheet:
            ws = wb.create_sheet(f"S{i}")
            ws.append([f"Portfolio Statement as on {date_text}"])
            ws.append([])
        ws.append([title])
        ws.append(HDR)
        ws.append(["Equity & Equity related"])
        for n, isin, sec, pct in rows:
            ws.append([n, isin, sec, 1000, pct * 100, pct])
        ws.append(["Sub Total", None, None, None, None, sum(r[3] for r in rows)])
        ws.append(["Debt: NCD", "INE020B08ES2", "CRISIL AAA", 1, 10.0, 0.5])
        ws.append(["Total", None, None, None, None, 100.0])
        ws.append([])
    wb.save(path)
    return path
