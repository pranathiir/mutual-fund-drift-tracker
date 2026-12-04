"""
Month-over-month alerts built from status *transitions*.

    new_breach      fund is in breach this month, was not last month          (critical)
    ongoing_breach  still in breach                                           (high)
    unverified      possible breach, but too many holdings are unclassified   (medium)
    at_risk         thin headroom and falling, or model risk >= threshold     (medium)
    recovered       was in breach last month, is not now                      (info)
    style_watch     style purity / month-over-month drift flags only          (low)
    data_quality    coverage or classification problems with the input        (low)

Alerts are stored in alerts_log (idempotent per month), written to reports/alerts_<month>.md and,
if SMTP is configured, emailed. Email is optional: nothing here requires credentials.
"""

from __future__ import annotations

import logging
import os
import smtplib
from email.mime.text import MIMEText

import pandas as pd
from sqlalchemy import text

from src.config import REPORTS_DIR
from src.db import init_schema, read_sql

log = logging.getLogger(__name__)
SEVERITY_ORDER = {"critical": 0, "high": 1, "medium": 2, "low": 3, "info": 4}


def _prev_status(eng, scheme_codes: list[str], d: str) -> dict[str, str]:
    prev = (pd.Timestamp(d) - pd.DateOffset(months=1)).strftime("%Y-%m-%d")
    df = read_sql("SELECT scheme_code, status FROM drift_scores WHERE as_of_date = :d", eng, params={"d": prev})
    return dict(zip(df["scheme_code"].astype(str), df["status"].fillna("ok"))) if not df.empty else {}


def collect_alerts(as_of_date: str, engine=None) -> pd.DataFrame:
    eng = init_schema(engine)
    d = str(pd.Timestamp(as_of_date).date())
    cur = read_sql("SELECT * FROM drift_scores WHERE as_of_date = :d", eng, params={"d": d})
    if cur.empty:
        return pd.DataFrame()
    prev = _prev_status(eng, cur["scheme_code"].astype(str).tolist(), d)
    rows = []

    def add(r, kind, sev, msg):
        rows.append({"as_of_date": d, "scheme_code": str(r["scheme_code"]), "fund_name": r["fund_name"],
                     "sebi_category": r["sebi_category"], "alert_type": kind, "severity": sev, "message": msg})

    for _, r in cur.iterrows():
        status, before = r.get("status") or "ok", prev.get(str(r["scheme_code"]))
        reason = r.get("drift_reasons") or ""
        risk = r.get("breach_risk")
        if status == "breach":
            if before is None:
                add(r, "breach", "high", reason)
            elif before != "breach":
                add(r, "new_breach", "critical", f"NEW this month (was {before}). {reason}")
            else:
                add(r, "ongoing_breach", "high", reason)
        elif status == "unverified":
            add(r, "unverified", "medium", reason)
        elif status == "at_risk":
            extra = f" Model: {risk:.0%} chance of breach next month." if pd.notna(risk) else ""
            add(r, "at_risk", "medium", f"{reason}{extra}")
        elif status == "watch":
            add(r, "style_watch", "low", reason)
        if before == "breach" and status != "breach":
            add(r, "recovered", "info", f"Back within mandate (headroom {r['headroom']:.1%})."
                if pd.notna(r.get("headroom")) else "Back within mandate.")
        if bool(r.get("dq_flag")):
            add(r, "data_quality", "low", "; ".join(b for b in reason.split("; ") if b.startswith("data quality")) or
                "input data quality issue")
    out = pd.DataFrame(rows)
    if out.empty:
        return out
    out["_o"] = out["severity"].map(SEVERITY_ORDER)
    return out.sort_values(["_o", "fund_name"]).drop(columns="_o").reset_index(drop=True)


def persist_alerts(df: pd.DataFrame, as_of_date: str, engine=None) -> int:
    """Replace the month's alerts (re-running a month never duplicates rows)."""
    eng = init_schema(engine)
    d = str(pd.Timestamp(as_of_date).date())
    with eng.begin() as conn:
        conn.execute(text("DELETE FROM alerts_log WHERE as_of_date = :d"), {"d": d})
    if df is None or df.empty:
        return 0
    cols = ["as_of_date", "scheme_code", "fund_name", "alert_type", "severity", "message"]
    out = df[cols].copy()
    out["as_of_date"] = pd.to_datetime(out["as_of_date"]).dt.date
    out.to_sql("alerts_log", eng, if_exists="append", index=False)
    return len(out)


def build_report(df: pd.DataFrame, as_of_date: str, demo: bool = False) -> str:
    month = pd.Timestamp(as_of_date).strftime("%B %Y")
    lines = [f"# Mutual fund mandate-drift report - {month}", ""]
    if demo:
        lines += ["> **SYNTHETIC DEMO DATA** - fictional funds, not real portfolios.", ""]
    if df is None or df.empty:
        return "\n".join(lines + ["No alerts this month. All tracked funds are within their mandates."])
    for kind, title in [("new_breach", "New mandate breaches"), ("breach", "Mandate breaches (first observation)"),
                        ("ongoing_breach", "Still in breach"), ("unverified", "Unverified (unclassified holdings)"),
                        ("at_risk", "At risk next month"), ("recovered", "Recovered"),
                        ("style_watch", "Style watch"), ("data_quality", "Data quality")]:
        sub = df[df["alert_type"] == kind]
        if sub.empty:
            continue
        lines += [f"## {title} ({len(sub)})", ""]
        lines += [f"- **{r.fund_name}** ({r.sebi_category}): {r.message}" for r in sub.itertuples()]
        lines.append("")
    lines += ["---", "Analytical screen from public holdings data against SEBI category floors; "
              "not a regulatory compliance determination."]
    return "\n".join(lines)


def write_report(df: pd.DataFrame, as_of_date: str, demo: bool = False):
    path = REPORTS_DIR / f"alerts_{pd.Timestamp(as_of_date).strftime('%Y-%m')}.md"
    path.write_text(build_report(df, as_of_date, demo), encoding="utf-8")
    return path


def send_email_alert(df: pd.DataFrame, as_of_date: str, demo: bool = False) -> bool:
    sender, recipient, password = (os.getenv(k) for k in ("EMAIL_FROM", "EMAIL_TO", "EMAIL_PASSWORD"))
    host, port = os.getenv("SMTP_HOST", "smtp.gmail.com"), int(os.getenv("SMTP_PORT", "465"))
    if not all([sender, recipient, password]) or df.empty:
        log.info("Email not configured or nothing to send - alerts stored locally only.")
        return False
    important = df[df["severity"].isin(["critical", "high", "medium"])]
    if important.empty:
        return False
    msg = MIMEText(build_report(important, as_of_date, demo))
    msg["Subject"] = f"[MF Drift] {len(important)} alert(s) - {pd.Timestamp(as_of_date):%b %Y}"
    msg["From"], msg["To"] = sender, recipient
    try:
        smtp = smtplib.SMTP_SSL(host, port) if port == 465 else smtplib.SMTP(host, port)
        with smtp as s:
            if port != 465:
                s.starttls()
            s.login(sender, password)
            s.send_message(msg)
        log.info("Alert email sent (%s alerts)", len(important))
        return True
    except Exception as exc:  # noqa: BLE001 - never let email break the pipeline
        log.warning("Email send failed (pipeline continues): %s", exc)
        return False


def send_alert(date_str: str, engine=None, email: bool = True) -> pd.DataFrame:
    """Public entry used by the scheduler/pipeline."""
    eng = init_schema(engine)
    df = collect_alerts(date_str, engine=eng)
    persist_alerts(df, date_str, engine=eng)
    demo = bool(len(df)) and df["scheme_code"].astype(str).str.startswith("DEMO-").all()
    write_report(df, date_str, demo)
    if df.empty:
        log.info("No alerts for %s.", date_str)
    elif email:
        send_email_alert(df, date_str, demo)
    return df
