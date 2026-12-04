"""
Three distinct analytics families - kept separate on purpose:

1. Mandate adherence: SEBI category cap-tier floors vs the fund's actual holdings (as % of NAV).
   A breach is a *rule* (shortfall beyond a tolerance), not a statistical score.
2. Concentration: HHI / top-N / top-sector. Tracked separately, never mixed into purity.
3. Style purity & month-over-month drift: overlap and sector/cap mix versus category peers
   and versus the fund's own previous month.

Also computed per fund-month: headroom to the binding floor (how close to breaching), data-quality
guards, and a status (breach / at_risk / watch / ok) that the alerts and dashboard share.
"""

from __future__ import annotations

import logging

import numpy as np
import pandas as pd
from sqlalchemy import text

from src.config import (
    CATEGORY_MANDATES,
    MANDATE_DRIFT_THRESHOLD,
    MANDATE_TOLERANCE,
    MAX_UNCLASSIFIED_SHARE,
    MIN_EQUITY_COVERAGE,
    MOM_DRIFT_THRESHOLD,
    RISK_THRESHOLD,
    STYLE_PURITY_THRESHOLD,
    WARN_HEADROOM,
)
from src.db import get_engine, init_schema, read_sql

log = logging.getLogger(__name__)

SEBI_MANDATES = CATEGORY_MANDATES  # alias for older notebooks


def _weight_share(df: pd.DataFrame, group_col: str) -> pd.Series:
    total = float(df["pct_of_nav"].sum())
    if total <= 0:
        return pd.Series(dtype=float)
    return df.groupby(group_col)["pct_of_nav"].sum() / total


def mandate_metrics(df: pd.DataFrame, category: str) -> dict:
    """
    Cap-tier floors are defined on NAV, so shares here are raw % of NAV / 100 (not renormalised).

    shortfall      : sum over floors of max(0, floor - actual)
    headroom       : actual - floor for the *binding* (tightest) floor; negative = breached
    shortfall_best : shortfall if every unclassified holding were assumed to sit in the needed tier
    """
    mandate = CATEGORY_MANDATES.get(category, {})
    nav = df.groupby("cap_tier")["pct_of_nav"].sum() / 100.0
    tiers = {t: float(nav.get(t, 0.0)) for t in ("large", "mid", "small", "other")}
    out = {"tiers": tiers, "required_tier": None, "required_floor": None, "tier_share": None,
           "headroom": None, "shortfall": 0.0, "shortfall_best": 0.0, "adherence": 1.0}
    if not mandate:
        return out
    gaps = {t: tiers.get(t, 0.0) - floor for t, floor in mandate.items()}
    binding = min(gaps, key=gaps.get)
    shortfall = sum(max(0.0, -g) for g in gaps.values())
    out.update(
        required_tier=binding, required_floor=float(mandate[binding]), tier_share=tiers.get(binding, 0.0),
        headroom=float(gaps[binding]), shortfall=float(shortfall),
        shortfall_best=float(max(0.0, shortfall - tiers["other"])),
        adherence=float(max(0.0, 1.0 - shortfall)),
    )
    return out


def cap_tier_score(df: pd.DataFrame, sebi_category: str) -> float:
    """1.0 = all cap-tier floors met; falls by the total shortfall (fraction of NAV)."""
    return round(mandate_metrics(df, sebi_category)["adherence"], 4)


def mandate_adherence_score(df: pd.DataFrame, sebi_category: str) -> float:
    return cap_tier_score(df, sebi_category)


def hhi_score(df: pd.DataFrame, group_col: str = "sector") -> float:
    """Herfindahl-Hirschman Index on sector (or stock) weights. 1 = fully concentrated."""
    total = float(df["pct_of_nav"].sum())
    if total == 0:
        return 0.0
    wts = df.groupby(group_col)["pct_of_nav"].sum() / total
    return round(float((wts ** 2).sum()), 6)


def top_n_weight(df: pd.DataFrame, n: int = 5) -> float:
    total = float(df["pct_of_nav"].sum())
    if total == 0:
        return 0.0
    return round(float(df.nlargest(n, "pct_of_nav")["pct_of_nav"].sum() / total), 4)


def top_sector_weight(df: pd.DataFrame) -> float:
    shares = _weight_share(df, "sector")
    if shares.empty:
        return 0.0
    return round(float(shares.max()), 4)


def overlap_score(df_curr: pd.DataFrame, df_other: pd.DataFrame | None) -> float:
    """Cosine similarity of holdings weight vectors (by stock_name)."""
    if df_other is None or df_other.empty or df_curr.empty:
        return 1.0
    stocks = set(df_curr["stock_name"]) | set(df_other["stock_name"])
    v1 = pd.Series(0.0, index=list(stocks), dtype=float)
    v2 = pd.Series(0.0, index=list(stocks), dtype=float)
    for _, r in df_curr.iterrows():
        v1[r["stock_name"]] += float(r["pct_of_nav"])
    for _, r in df_other.iterrows():
        v2[r["stock_name"]] += float(r["pct_of_nav"])
    norm = float(np.linalg.norm(v1.values) * np.linalg.norm(v2.values))
    if norm == 0:
        return 1.0
    return round(float(np.dot(v1.values, v2.values) / norm), 4)


def sector_mix_alignment(df: pd.DataFrame, benchmark: pd.DataFrame | None) -> float:
    if benchmark is None or benchmark.empty:
        return 1.0
    sectors = set(df["sector"]) | set(benchmark["sector"])
    v1 = pd.Series(0.0, index=list(sectors), dtype=float)
    v2 = pd.Series(0.0, index=list(sectors), dtype=float)
    for sec, val in _weight_share(df, "sector").items():
        v1[sec] = float(val)
    for sec, val in _weight_share(benchmark, "sector").items():
        v2[sec] = float(val)
    norm = float(np.linalg.norm(v1.values) * np.linalg.norm(v2.values))
    if norm == 0:
        return 1.0
    return round(float(np.dot(v1.values, v2.values) / norm), 4)


def cap_mix_alignment(df: pd.DataFrame, benchmark: pd.DataFrame | None) -> float:
    if benchmark is None or benchmark.empty:
        return 1.0
    tiers = ["large", "mid", "small", "other"]
    v1 = pd.Series(0.0, index=tiers)
    v2 = pd.Series(0.0, index=tiers)
    for t, val in _weight_share(df, "cap_tier").items():
        if t in v1:
            v1[t] = float(val)
    for t, val in _weight_share(benchmark, "cap_tier").items():
        if t in v2:
            v2[t] = float(val)
    norm = float(np.linalg.norm(v1.values) * np.linalg.norm(v2.values))
    if norm == 0:
        return 1.0
    return round(float(np.dot(v1.values, v2.values) / norm), 4)


def l1_shift(df_curr: pd.DataFrame, df_prev: pd.DataFrame | None, group_col: str) -> float:
    """0.5 * L1 distance of mix weights (0 identical, 1 fully rotated)."""
    if df_prev is None or df_prev.empty:
        return 0.0
    keys = set(df_curr[group_col]) | set(df_prev[group_col])
    a = _weight_share(df_curr, group_col)
    b = _weight_share(df_prev, group_col)
    dist = sum(abs(float(a.get(k, 0.0)) - float(b.get(k, 0.0))) for k in keys)
    return round(min(1.0, dist / 2.0), 4)


def churn_rate(df_curr: pd.DataFrame, df_prev: pd.DataFrame | None) -> float:
    if df_prev is None or df_prev.empty:
        return 0.0
    top_curr = set(df_curr.nlargest(20, "pct_of_nav")["stock_name"])
    top_prev = set(df_prev.nlargest(20, "pct_of_nav")["stock_name"])
    changed = len(top_curr.symmetric_difference(top_prev))
    denom = max(len(top_curr | top_prev), 1)
    return round(changed / denom, 4)


def style_purity_score(peer_overlap, sector_align, cap_align, mandate) -> float:
    """
    Weighted blend: 0.30 peer holdings overlap, 0.25 sector mix, 0.20 cap mix, 0.25 mandate.
    Components that are None/NaN (e.g. no peers) are dropped and the weights renormalised, so a
    fund with no peers is judged on its mandate alone rather than penalised.
    """
    parts = [(0.30, peer_overlap), (0.25, sector_align), (0.20, cap_align), (0.25, mandate)]
    parts = [(w, v) for w, v in parts if v is not None and not pd.isna(v)]
    if not parts:
        return float("nan")
    total_w = sum(w for w, _ in parts)
    return round(float(sum(w * v for w, v in parts) / total_w), 4)


def style_purity_composite(cap, hhi, overlap, churn) -> float:
    """Deprecated old definition (mixed HHI in); kept so legacy tests/notebooks keep importing."""
    hhi_s = round(1.0 - min(float(hhi), 1.0), 4)
    churn_s = round(1.0 - min(float(churn), 1.0), 4)
    return round(0.40 * cap + 0.20 * hhi_s + 0.20 * overlap + 0.20 * churn_s, 4)


def month_over_month_changes(
    df_curr: pd.DataFrame, df_prev: pd.DataFrame | None
) -> pd.DataFrame:
    if df_prev is None or df_prev.empty:
        out = df_curr[["stock_name", "sector", "cap_tier", "pct_of_nav"]].copy()
        out["prev_pct"] = 0.0
        out["weight_change"] = out["pct_of_nav"]
        out["change_type"] = "added"
        return out.sort_values("pct_of_nav", ascending=False)
    curr = df_curr.groupby(["stock_name", "sector", "cap_tier"], as_index=False)["pct_of_nav"].sum()
    prev = df_prev.groupby(["stock_name"], as_index=False)["pct_of_nav"].sum().rename(
        columns={"pct_of_nav": "prev_pct"}
    )
    merged = curr.merge(prev, on="stock_name", how="outer")
    merged["pct_of_nav"] = merged["pct_of_nav"].fillna(0)
    merged["prev_pct"] = merged["prev_pct"].fillna(0)
    merged["weight_change"] = merged["pct_of_nav"] - merged["prev_pct"]
    merged["change_type"] = np.where(
        merged["prev_pct"] == 0,
        "added",
        np.where(merged["pct_of_nav"] == 0, "removed", "held"),
    )
    return merged.sort_values("weight_change", key=lambda s: s.abs(), ascending=False)


def _peer_benchmark(df_all: pd.DataFrame, scheme_code: str, category: str) -> pd.DataFrame | None:
    """Same-category peers only. Fewer than 2 peers -> None (peer metrics are then skipped,
    rather than comparing a fund against unrelated categories)."""
    peers = df_all[(df_all["sebi_category"] == category) & (df_all["scheme_code"] != scheme_code)]
    return peers if peers["scheme_code"].nunique() >= 2 else None


def derive_status(mandate_flag: bool, unverified: bool, at_risk: bool, purity_flag: bool, mom_flag: bool,
                  breach_risk: float | None = None) -> str:
    """breach > unverified > at_risk > watch > ok."""
    if mandate_flag:
        return "breach"
    if unverified:
        return "unverified"
    if at_risk or (breach_risk is not None and not pd.isna(breach_risk) and breach_risk >= RISK_THRESHOLD):
        return "at_risk"
    if purity_flag or mom_flag:
        return "watch"
    return "ok"


def _reasons(m: dict, purity, mom_overlap, sector_shift, cap_shift, hhi, flags: dict, dq: list[str]) -> str:
    bits = []
    tier = m["required_tier"]
    if flags["mandate"]:
        sev = "SEVERE " if m["adherence"] < MANDATE_DRIFT_THRESHOLD else ""
        bits.append(f"{sev}mandate breach: {tier}-cap share {m['tier_share']:.1%} vs floor "
                    f"{m['required_floor']:.0%} (shortfall {m['shortfall']:.1%} of NAV)")
    elif flags["unverified"]:
        bits.append(f"possible mandate breach ({tier}-cap {m['tier_share']:.1%} vs floor "
                    f"{m['required_floor']:.0%}) but {m['tiers']['other']:.1%} of NAV is unclassified - unverified")
    elif flags["at_risk"]:
        bits.append(f"thin headroom: only {m['headroom']:.1%} above the {tier}-cap floor and falling")
    if flags["purity"]:
        bits.append(f"style purity {purity:.2f} below {STYLE_PURITY_THRESHOLD:.2f} (peer overlap / sector-cap mix)")
    if flags["mom"]:
        bits.append(f"month-over-month drift (overlap={mom_overlap:.2f}, sector shift={sector_shift:.2f}, "
                    f"cap shift={cap_shift:.2f})")
    if hhi >= 0.25:
        bits.append(f"note: sector HHI={hhi:.3f} is elevated concentration (tracked separately)")
    bits += [f"data quality: {d}" for d in dq]
    return "; ".join(bits) if bits else "no mandate or style flags"


def compute_scores(as_of_date: str, engine=None) -> pd.DataFrame:
    """Score every fund for as_of_date and persist to drift_scores."""
    eng = init_schema(engine)
    log.info("Computing scores for %s", as_of_date)
    df_all = read_sql("SELECT * FROM raw_holdings WHERE as_of_date = :d", eng, params={"d": as_of_date})
    if df_all.empty:
        log.error("No holdings in DB for %s. Run ingestion first.", as_of_date)
        return pd.DataFrame()

    prev_date = (pd.Timestamp(as_of_date) - pd.DateOffset(months=1)).strftime("%Y-%m-%d")
    df_prev_all = read_sql("SELECT * FROM raw_holdings WHERE as_of_date = :d", eng, params={"d": prev_date})

    results = []
    for scheme_code, df in df_all.groupby("scheme_code"):
        fund_name, category = df["fund_name"].iloc[0], df["sebi_category"].iloc[0]
        df_prev = (df_prev_all[df_prev_all["scheme_code"] == scheme_code]
                   if not df_prev_all.empty else pd.DataFrame())
        peers = _peer_benchmark(df_all, str(scheme_code), category)

        m = mandate_metrics(df, category)
        prev_headroom = mandate_metrics(df_prev, category)["headroom"] if len(df_prev) else None
        headroom_change = (m["headroom"] - prev_headroom) if (m["headroom"] is not None and prev_headroom is not None) else None

        hhi = hhi_score(df)
        peer_ov = overlap_score(df, peers) if peers is not None else np.nan
        sector_al = sector_mix_alignment(df, peers) if peers is not None else np.nan
        cap_al = cap_mix_alignment(df, peers) if peers is not None else np.nan
        purity = style_purity_score(peer_ov, sector_al, cap_al, m["adherence"])
        mom_ov, churn = overlap_score(df, df_prev), churn_rate(df, df_prev)
        sec_shift, cap_shift = l1_shift(df, df_prev, "sector"), l1_shift(df, df_prev, "cap_tier")

        coverage = float(df["pct_of_nav"].sum()) / 100.0
        eq_total = max(float(df["pct_of_nav"].sum()), 1e-9)
        unclassified = float(df.loc[df["cap_tier"] == "other", "pct_of_nav"].sum()) / eq_total
        dq = []
        if coverage < MIN_EQUITY_COVERAGE:
            dq.append(f"equity coverage only {coverage:.0%} of NAV (partial parse or large non-equity/overseas sleeve)")
        if coverage > 1.05:
            dq.append(f"equity coverage {coverage:.0%} exceeds 100% (duplicate rows?)")
        if unclassified > MAX_UNCLASSIFIED_SHARE:
            dq.append(f"{unclassified:.0%} of holdings not matched to a cap tier")

        mandated = m["required_floor"] is not None
        breach = mandated and m["shortfall_best"] > MANDATE_TOLERANCE      # holds even in the best case
        unverified = mandated and not breach and m["shortfall"] > MANDATE_TOLERANCE
        at_risk = (mandated and not breach and not unverified and m["headroom"] is not None
                   and m["headroom"] < WARN_HEADROOM and (headroom_change is None or headroom_change < 0))
        purity_flag = bool(not pd.isna(purity) and purity < STYLE_PURITY_THRESHOLD)
        mom_flag = bool(len(df_prev) and ((1.0 - mom_ov) >= MOM_DRIFT_THRESHOLD
                                          or sec_shift >= MOM_DRIFT_THRESHOLD or cap_shift >= MOM_DRIFT_THRESHOLD))
        flags = {"mandate": breach, "unverified": unverified, "at_risk": at_risk, "purity": purity_flag, "mom": mom_flag}
        status = derive_status(breach, unverified, at_risk, purity_flag, mom_flag)
        tiers = m["tiers"]
        eq_norm = lambda k: tiers[k] * 100.0 / eq_total  # noqa: E731 - share of equity, for features
        results.append({
            "scheme_code": str(scheme_code), "fund_name": fund_name, "sebi_category": category,
            "as_of_date": pd.Timestamp(as_of_date).date(),
            "mandate_adherence": m["adherence"], "cap_tier_score": m["adherence"],
            "style_purity_score": purity, "peer_holdings_overlap": peer_ov, "sector_mix_alignment": sector_al,
            "hhi_concentration": hhi, "top5_weight": top_n_weight(df, 5), "top_sector_weight": top_sector_weight(df),
            "mom_overlap": mom_ov, "benchmark_overlap": mom_ov, "churn_rate": churn,
            "mom_sector_shift": sec_shift, "mom_cap_shift": cap_shift,
            "required_tier": m["required_tier"], "required_floor": m["required_floor"], "tier_share": m["tier_share"],
            "headroom": m["headroom"], "headroom_change": headroom_change, "mandate_shortfall": m["shortfall"],
            "off_mandate_share": (1.0 - m["tier_share"] / (eq_total / 100.0)) if m["tier_share"] is not None else None,
            "large_share": eq_norm("large"), "mid_share": eq_norm("mid"), "small_share": eq_norm("small"),
            "other_share": eq_norm("other"),
            "equity_coverage": coverage, "unclassified_share": unclassified, "dq_flag": bool(dq),
            "breach_risk": None, "status": status,
            "drift_flag": bool(breach or purity_flag), "mandate_flag": bool(breach),
            "purity_flag": purity_flag, "mom_flag": mom_flag,
            "drift_reasons": _reasons(m, purity, mom_ov, sec_shift, cap_shift, hhi, flags, dq),
        })
        log.info("%s: status=%s adherence=%s purity=%s", fund_name, status, m["adherence"], purity)

    out = pd.DataFrame(results)
    if out.empty:
        return out
    from src.db import drift_scores as scores_table

    with eng.begin() as conn:
        conn.execute(text("DELETE FROM drift_scores WHERE as_of_date = :d"), {"d": as_of_date})
    persist_cols = [c.name for c in scores_table.columns if c.name != "id"]
    out[[c for c in persist_cols if c in out.columns]].to_sql("drift_scores", eng, if_exists="append", index=False)
    log.info("Wrote %s score rows", len(out))
    return out


def compute_all_dates(engine=None) -> pd.DataFrame:
    eng = init_schema(engine)
    dates = read_sql("SELECT DISTINCT as_of_date FROM raw_holdings ORDER BY as_of_date", eng)
    frames = [compute_scores(str(pd.Timestamp(v).date()), engine=eng) for v in dates["as_of_date"].tolist()]
    frames = [f for f in frames if f is not None and not f.empty]
    if not frames:
        return pd.DataFrame()
    import warnings

    with warnings.catch_warnings():  # all-NA columns (e.g. required_tier for Flexi funds) are expected
        warnings.simplefilter("ignore", FutureWarning)
        return pd.concat(frames, ignore_index=True)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    print(f"Computed {len(compute_all_dates())} fund-month scores")
