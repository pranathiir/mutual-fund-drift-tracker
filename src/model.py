"""
Early-warning model + SHAP explanations.

What is predicted
    Will this fund breach its SEBI cap-tier floor NEXT month?  (label = next month's mandate_flag)
    Trained on fund-months of mandated categories (Large/Mid/Small/Large&Mid/Multi Cap). Flexi/ELSS
    funds have no tier floor, so they get rule-based attribution only.

    When fewer than MIN_POS strict confirmed breaches exist in history (e.g. a 3-month starter window)
    but at least MIN_PRESSURE_ROWS (20) mandated fund-months with >= 3 pressure events exist, the model
    trains on next-month mandate pressure (status in breach / unverified / at_risk) so TreeSHAP still
    surfaces the exact stocks driving mandate floor risk.

Why it is not circular
    The label is the *future* month's outcome; the features are *this* month's headroom, momentum and
    turnover. Out-of-time validation is reported on rows not yet flagged.

How stocks get SHAP values
    SHAP is computed per fund-month on the fund-level features (exact TreeSHAP). Each feature's SHAP
    is then allocated to the stocks that mechanically drive that feature:
        headroom / off-mandate / unclassified  -> off-mandate holdings, pro rata by weight
        cap shift / sector shift / churn / MoM overlap -> holdings, pro rata by |weight change|
        top-5 weight                           -> top-5 holdings, pro rata by weight
    Allocated values sum (with the "unallocated" remainder) to the fund's total SHAP.
    This is an attribution rule layered on SHAP, not native per-stock SHAP; the dashboard says so.
"""

from __future__ import annotations

import json
import logging
import pickle
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sqlalchemy import text

from src.config import CATEGORY_MANDATES, PROCESSED_DIR, RISK_THRESHOLD
from src.db import get_engine, init_schema, read_sql
from src.features import derive_status

log = logging.getLogger(__name__)

MODEL_PATH = PROCESSED_DIR / "breach_model.pkl"
META_PATH = PROCESSED_DIR / "breach_model_meta.json"

FEATURES = ["headroom", "headroom_change", "off_mandate_share", "mom_cap_shift", "mom_sector_shift",
            "churn_rate", "mom_overlap", "top5_weight", "unclassified_share"]
GROUP_OFF = ["headroom", "headroom_change", "off_mandate_share", "unclassified_share"]
GROUP_MOVE = ["mom_cap_shift", "mom_sector_shift", "churn_rate", "mom_overlap"]
GROUP_CONC = ["top5_weight"]
MIN_ROWS, MIN_POS, MIN_NEG = 30, 3, 3
MIN_PRESSURE_ROWS = 20
PRESSURE_STATUSES = {"breach", "unverified", "at_risk"}


# --------------------------------------------------------------------------- data
def build_training_table(scores: pd.DataFrame, target: str = "mandate_flag") -> pd.DataFrame:
    """One row per mandated fund-month that has a following month; y = next month's outcome."""
    s = scores.copy()
    s["as_of_date"] = pd.to_datetime(s["as_of_date"])
    s = s[s["required_floor"].notna()].sort_values(["scheme_code", "as_of_date"])
    if target == "mandate_pressure":
        s["_target"] = s["status"].isin(PRESSURE_STATUSES)
    else:
        s["_target"] = s["mandate_flag"].astype(bool)
    nxt = s.groupby("scheme_code")[["as_of_date", "_target"]].shift(-1)
    s["next_date"], s["y"] = nxt["as_of_date"], nxt["_target"]
    ok = (s["next_date"] - s["as_of_date"]).dt.days.between(27, 32)
    s = s[ok].copy()
    s["y"] = s["y"].astype(int)
    s[FEATURES] = s[FEATURES].astype(float).fillna(0.0)
    return s


def _new_model(y: pd.Series):
    import xgboost as xgb

    pos, neg = int((y == 1).sum()), int((y == 0).sum())
    return xgb.XGBClassifier(
        n_estimators=80, max_depth=2, learning_rate=0.1, min_child_weight=1, reg_lambda=1.0,
        scale_pos_weight=float(np.clip(neg / max(pos, 1), 1, 10)), eval_metric="logloss",
        random_state=42, verbosity=0,
    )


def cross_validate(tab: pd.DataFrame) -> dict:
    """Expanding-window, out-of-time validation by month (never trains on the future)."""
    from sklearn.metrics import roc_auc_score

    months = sorted(tab["as_of_date"].unique())
    start = 4 if len(months) > 4 else 1
    preds = []
    for k in range(start, len(months)):
        train, test = tab[tab["as_of_date"] < months[k]], tab[tab["as_of_date"] == months[k]]
        if train["y"].nunique() < 2 or test.empty:
            continue
        m = _new_model(train["y"]).fit(train[FEATURES], train["y"])
        preds.append(test.assign(p=m.predict_proba(test[FEATURES])[:, 1]))
    if not preds:
        return {"cv_auc": None, "cv_auc_pre_breach": None, "cv_rows": 0}
    p = pd.concat(preds)
    auc = lambda d: float(roc_auc_score(d["y"], d["p"])) if d["y"].nunique() == 2 else None  # noqa: E731
    pre = p[p["mandate_flag"] == False]  # noqa: E712 - fund not already in breach: the real early-warning test
    return {"cv_auc": auc(p), "cv_auc_pre_breach": auc(pre), "cv_rows": int(len(p)),
            "cv_pre_breach_rows": int(len(pre)), "cv_pre_breach_positives": int(pre["y"].sum())}


# --------------------------------------------------------------------------- train / predict
def train_model(engine=None, model_path: Path | None = None):
    """Train on all labelled history. Returns the model, or None when there is not enough data."""
    eng = init_schema(engine)
    scores = read_sql("SELECT * FROM drift_scores", eng)
    if scores.empty:
        log.warning("No scores yet - run scoring first.")
        return None
    for stale in (MODEL_PATH, META_PATH):   # a model from earlier (e.g. demo) data must not explain new data
        stale.unlink(missing_ok=True)

    target_mode = "mandate_breach"
    tab = build_training_table(scores, target="mandate_flag")
    pos, neg = int(tab["y"].sum()), int((tab["y"] == 0).sum())
    if len(tab) < MIN_ROWS or pos < MIN_POS or neg < MIN_NEG:
        pressure_tab = build_training_table(scores, target="mandate_pressure")
        p_pos = int(pressure_tab["y"].sum())
        p_neg = int((pressure_tab["y"] == 0).sum())
        if len(pressure_tab) >= MIN_PRESSURE_ROWS and p_pos >= MIN_POS and p_neg >= MIN_NEG:
            tab, pos, neg = pressure_tab, p_pos, p_neg
            target_mode = "mandate_pressure"
        else:
            log.warning("Not enough history to train (rows=%s positives=%s negatives=%s; need >=%s/%s/%s). "
                        "Dashboard falls back to rule-based explanations.", len(tab), pos, neg, MIN_ROWS, MIN_POS, MIN_NEG)
            return None

    model = _new_model(tab["y"]).fit(tab[FEATURES], tab["y"])
    cv = cross_validate(tab)
    path = Path(model_path or MODEL_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        pickle.dump(model, f)
    meta = {"trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), "target_mode": target_mode,
            "rows": int(len(tab)), "positives": pos, "funds": int(tab["scheme_code"].nunique()),
            "features": FEATURES, "first_month": str(tab["as_of_date"].min().date()),
            "last_month": str(tab["as_of_date"].max().date()), **cv}
    META_PATH.write_text(json.dumps(meta, indent=2))
    log.info("Model trained: %s", meta)
    return model


def load_model(model_path: Path | None = None):
    path = Path(model_path or MODEL_PATH)
    if not path.exists():
        return None
    with open(path, "rb") as f:
        return pickle.load(f)


def load_meta() -> dict:
    return json.loads(META_PATH.read_text()) if META_PATH.exists() else {}


def shap_status_message() -> str:
    meta = load_meta()
    if not meta or load_model() is None:
        return ("Early-warning model not trained yet: it needs several months of history with at least "
                f"{MIN_POS} breach or mandate-pressure events. Showing rule-based attribution only.")
    auc = meta.get("cv_auc_pre_breach")
    auc_txt = f"{auc:.2f}" if auc is not None else "n/a (too few out-of-time examples)"
    label = ("mandate floor pressure" if meta.get("target_mode") == "mandate_pressure"
             else "mandate breach")
    return (f"XGBoost + TreeSHAP predicting next-month {label}. "
            f"Trained on {meta['rows']} fund-months ({meta['positives']} positive events), "
            f"{meta['first_month']} to {meta['last_month']}. Out-of-time AUC: {auc_txt}.")


def _shap_values(model, X: pd.DataFrame) -> tuple[np.ndarray, float]:
    """TreeSHAP via the shap library; falls back to XGBoost's native exact contributions."""
    try:
        import shap

        ex = shap.TreeExplainer(model)
        sv = ex.shap_values(X)
        sv = sv[1] if isinstance(sv, list) else sv
        base = float(np.ravel(ex.expected_value)[-1])
        return np.asarray(sv, dtype=float), base
    except Exception as exc:  # pragma: no cover - environment-specific
        log.warning("shap library failed (%s); using XGBoost pred_contribs", exc)
        import xgboost as xgb

        contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
        return contrib[:, :-1], float(contrib[0, -1])


def predict_risk(engine=None) -> pd.DataFrame:
    """Store next-month drift/breach probability on each mandated fund's latest month; refresh status."""
    eng = init_schema(engine)
    model = load_model()
    scores = read_sql("SELECT * FROM drift_scores", eng)
    if model is None or scores.empty:
        return pd.DataFrame()
    s = scores[scores["required_floor"].notna()].copy()
    s["as_of_date"] = pd.to_datetime(s["as_of_date"])
    latest = s.sort_values("as_of_date").groupby("scheme_code").tail(1).copy()
    latest["breach_risk"] = model.predict_proba(latest[FEATURES].astype(float).fillna(0.0))[:, 1]
    with eng.begin() as conn:
        conn.execute(text("UPDATE drift_scores SET breach_risk = NULL"))
        for _, r in latest.iterrows():
            status = r["status"]
            if status in ("ok", "watch") and r["breach_risk"] >= RISK_THRESHOLD:
                status = derive_status(False, False, False, bool(r["purity_flag"]), bool(r["mom_flag"]), r["breach_risk"])
            conn.execute(text("UPDATE drift_scores SET breach_risk=:p, status=:s WHERE id=:i"),
                         {"p": float(r["breach_risk"]), "s": status, "i": int(r["id"])})
    return latest


# --------------------------------------------------------------------------- explanation
def _alloc(weights: pd.Series, total: float) -> pd.Series:
    s = float(weights.sum())
    return (weights / s * total) if s > 0 else weights * 0.0


def explain_fund_drift(scheme_code: str, as_of_date: str, engine=None) -> dict:
    """
    Returns {"stocks": DataFrame, "features": DataFrame|None, "base_value", "risk", "method", "note",
    "unallocated"}. method is "shap" when a model is available, else "rule".
    """
    eng = init_schema(engine)
    d = str(pd.Timestamp(as_of_date).date())
    prev_d = (pd.Timestamp(d) - pd.DateOffset(months=1)).strftime("%Y-%m-%d")
    cur = read_sql("SELECT * FROM raw_holdings WHERE scheme_code=:c AND as_of_date=:d", eng, params={"c": scheme_code, "d": d})
    if cur.empty:
        return {"stocks": pd.DataFrame(), "features": None, "base_value": None, "risk": None,
                "method": "none", "note": "No holdings for this fund and month.", "unallocated": 0.0}
    prev = read_sql("SELECT stock_name, pct_of_nav AS prev_pct FROM raw_holdings WHERE scheme_code=:c AND as_of_date=:d",
                    eng, params={"c": scheme_code, "d": prev_d})
    if prev.empty:
        prev = pd.DataFrame({"stock_name": pd.Series(dtype=str), "prev_pct": pd.Series(dtype=float)})
    st = cur.groupby(["stock_name", "sector", "cap_tier"], as_index=False)["pct_of_nav"].sum()
    st = st.merge(prev.groupby("stock_name", as_index=False)["prev_pct"].sum(), on="stock_name", how="left")
    st["prev_pct"] = pd.to_numeric(st["prev_pct"], errors="coerce").fillna(0.0)
    st["weight_change"] = st["pct_of_nav"] - st["prev_pct"]
    category = cur["sebi_category"].iloc[0]
    required = set(CATEGORY_MANDATES.get(category, {}))
    st["off_mandate"] = (~st["cap_tier"].isin(required)) if required else False
    st["shap_value"] = np.nan

    model = load_model()
    row = read_sql("SELECT * FROM drift_scores WHERE scheme_code=:c AND as_of_date=:d", eng, params={"c": scheme_code, "d": d})
    if model is None or row.empty or pd.isna(row["required_floor"].iloc[0]):
        why = ("this category has no cap-tier floor, so there is no breach to explain"
               if not required else "the early-warning model is not trained yet")
        st = st.sort_values(["off_mandate", "pct_of_nav"], ascending=False).reset_index(drop=True)
        return {"stocks": st, "features": None, "base_value": None, "risk": None, "method": "rule",
                "note": f"Rule-based view: {why}. Off-mandate holdings are those outside the required cap tier.",
                "unallocated": 0.0}

    X = row[FEATURES].astype(float).fillna(0.0)
    sv, base = _shap_values(model, X)
    phi = pd.Series(sv[0], index=FEATURES)
    risk = float(model.predict_proba(X)[:, 1][0])

    parts = pd.Series(0.0, index=st.index)
    off_total, move_total, conc_total = phi[GROUP_OFF].sum(), phi[GROUP_MOVE].sum(), phi[GROUP_CONC].sum()
    unalloc = 0.0
    for total, weights in (
        (off_total, st["pct_of_nav"].where(st["off_mandate"], 0.0)),
        (move_total, st["weight_change"].abs()),
        (conc_total, st["pct_of_nav"].where(st["pct_of_nav"].rank(ascending=False, method="first") <= 5, 0.0)),
    ):
        if weights.sum() > 0:
            parts += _alloc(weights, total)
        else:
            unalloc += float(total)
    st["shap_value"] = parts
    st = st.sort_values("shap_value", ascending=False).reset_index(drop=True)
    feats = pd.DataFrame({"feature": FEATURES, "value": X.iloc[0].values, "shap": phi.values})
    feats = feats.reindex(feats["shap"].abs().sort_values(ascending=False).index).reset_index(drop=True)
    return {"stocks": st, "features": feats, "base_value": base, "risk": risk, "method": "shap",
            "note": "Positive SHAP pushes towards next-month mandate drift. Stock values allocate each feature's "
                    "SHAP to the holdings that drive it (see Methodology).", "unallocated": unalloc}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    train_model()
    print(shap_status_message())
