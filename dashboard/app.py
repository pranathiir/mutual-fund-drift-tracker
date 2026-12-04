"""Mutual Fund Drift Tracker - Streamlit dashboard."""

from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd  # noqa: E402
import plotly.express as px  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import (CATEGORY_MANDATES, DISCLOSURES_DIR, MANDATE_TOLERANCE, RISK_THRESHOLD,  # noqa: E402
                        STYLE_PURITY_THRESHOLD, WARN_HEADROOM)
from src.data_access import data_source, load_alerts, load_holdings, load_scores, prepare_workspace  # noqa: E402
from src.features import month_over_month_changes  # noqa: E402
from src.model import explain_fund_drift, load_meta, shap_status_message  # noqa: E402

st.set_page_config(page_title="Mutual Fund Drift Tracker", layout="wide", page_icon="📉")

STATUS_COLORS = {"breach": "#d62728", "unverified": "#9467bd", "at_risk": "#ff7f0e", "watch": "#bcbd22", "ok": "#2ca02c"}
STATUS_LABELS = {"breach": "Breach", "unverified": "Unverified", "at_risk": "At Risk", "watch": "Style Watch", "ok": "Compliant"}
STATUS_RANK = {"breach": 4, "unverified": 3, "at_risk": 2, "watch": 1, "ok": 0}
TIER_COLORS = {"large": "#1f4e79", "mid": "#ff7f0e", "small": "#2ca02c", "other": "#94a3b8"}
ENABLE_UPLOAD = os.getenv("ENABLE_UPLOAD", "false").strip().lower() in {"1", "true", "yes"}

CUSTOM_CSS = """
<style>
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
div[data-testid="stMetric"] {
    background-color: #f8fafc;
    border: 1px solid #e2e8f0;
    border-radius: 10px;
    padding: 0.75rem 1rem;
}
.mfdt-hero {
    background: linear-gradient(135deg, #0f2942 0%, #1f4e79 100%);
    color: #ffffff;
    padding: 1.2rem 1.5rem;
    border-radius: 12px;
    margin-bottom: 1rem;
}
.mfdt-hero h1 {
    margin: 0 0 0.25rem 0;
    font-size: 1.75rem;
    font-weight: 700;
    color: #ffffff;
}
.mfdt-hero p {
    margin: 0;
    font-size: 0.92rem;
    color: #dbeafe;
}
.mfdt-badges {
    margin-top: 0.7rem;
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
}
.mfdt-badge {
    background: rgba(255, 255, 255, 0.14);
    border: 1px solid rgba(255, 255, 255, 0.22);
    border-radius: 999px;
    padding: 0.18rem 0.7rem;
    font-size: 0.78rem;
    font-weight: 600;
    color: #f8fafc;
}
</style>
"""


@st.cache_resource(show_spinner="Preparing database...")
def _workspace() -> dict:
    return prepare_workspace()


@st.cache_data(ttl=120, show_spinner=False)
def _load() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, str]:
    return load_holdings(), load_scores(), load_alerts(), data_source()


def _month(df: pd.DataFrame, as_of: str) -> pd.DataFrame:
    if df.empty:
        return df
    return df[pd.to_datetime(df["as_of_date"]).dt.strftime("%Y-%m-%d") == as_of]


def _pct(x) -> str:
    return "n/a" if pd.isna(x) else f"{x:.1%}"


def _style_status(df: pd.DataFrame, col: str = "Status"):
    rev = {v: k for k, v in STATUS_LABELS.items()}
    return df.style.map(
        lambda v: f"background-color:{STATUS_COLORS.get(rev.get(v, v), '#fff')};color:white;font-weight:600"
        if rev.get(v, v) in STATUS_COLORS else "",
        subset=[col],
    )


def _sidebar_upload() -> None:
    st.sidebar.header("Add a month of data")
    month = st.sidebar.text_input("Month (YYYY-MM)", value=str(pd.Timestamp.today().strftime("%Y-%m")))
    up = st.sidebar.file_uploader("AMC portfolio file (.xlsx / .xls / .csv)", type=["xlsx", "xls", "csv"])
    if up is not None and st.sidebar.button("Ingest file"):
        try:
            ts = pd.Timestamp(month + "-01")
        except ValueError:
            st.sidebar.error("Use the format YYYY-MM")
            return
        folder = DISCLOSURES_DIR / ts.strftime("%Y-%m")
        folder.mkdir(parents=True, exist_ok=True)
        (folder / Path(up.name).name).write_bytes(up.getbuffer())
        from src.pipeline import backfill

        with st.spinner("Parsing, scoring, retraining..."):
            res = backfill()
        st.cache_data.clear()
        st.sidebar.success(f"Done: {res}")
        st.rerun()


def render() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    _workspace()
    holdings, scores, alerts, source = _load()

    if holdings.empty or scores.empty:
        st.title("Mutual Fund Drift Tracker")
        st.error("No data available yet.")
        return

    if ENABLE_UPLOAD:
        _sidebar_upload()

    months = sorted(pd.to_datetime(scores["as_of_date"]).dt.strftime("%Y-%m-%d").unique(), reverse=True)
    st.sidebar.subheader("Portfolio Filters")
    as_of = st.sidebar.selectbox("Month", months, index=0)
    ms, mh = _month(scores, as_of), _month(holdings, as_of)
    funds = ms.sort_values("fund_name")["fund_name"].tolist()
    fund = st.sidebar.selectbox("Fund", funds, index=0)
    row = ms[ms["fund_name"] == fund].iloc[0]
    code = str(row["scheme_code"])
    cur_f = mh[mh["scheme_code"].astype(str) == code]

    meta = load_meta()
    shap_badge = "TreeSHAP Active" if meta else "Rule Attribution"
    if source == "real":
        badges = (
            f'<span class="mfdt-badge">Public AMFI Disclosures</span>'
            f'<span class="mfdt-badge">{scores["scheme_code"].nunique()} Funds Tracked</span>'
            f'<span class="mfdt-badge">{len(months)} Monthly Snapshots</span>'
            f'<span class="mfdt-badge">{len(holdings):,} Equity Holdings</span>'
            f'<span class="mfdt-badge">{shap_badge}</span>'
        )
    else:
        badges = '<span class="mfdt-badge">Synthetic Demo Workspace</span>'

    st.markdown(
        f"""
        <div class="mfdt-hero">
            <h1>Mutual Fund Portfolio Drift &amp; Style Purity Tracker</h1>
            <p>Monitors SEBI market-cap mandate adherence, peer style purity, sector concentration, and explainable SHAP drift drivers across Indian equity mutual funds.</p>
            <div class="mfdt-badges">{badges}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if source in ("demo", "mixed"):
        st.warning("**SYNTHETIC DEMO DATA.** Fund names (\"DEMO ...\") and holdings are fictional and generated to "
                   "exercise the system. Nothing here describes a real fund. Add real AMC disclosures to "
                   "`data/disclosures/<YYYY-MM>/` (see README) to replace it.", icon="⚠️")

    st.sidebar.markdown("---")
    st.sidebar.markdown(f"**Selected Fund Snapshot ({pd.Timestamp(as_of).strftime('%b %Y')})**")
    st.sidebar.caption(f"Category: **{row['sebi_category']}**")
    st.sidebar.caption(f"Status: **{STATUS_LABELS.get(row['status'], row['status'])}**")
    if pd.notna(row["headroom"]):
        st.sidebar.caption(f"Floor headroom: **{row['headroom'] * 100:+.1f} pp**")
    if pd.notna(row["breach_risk"]):
        st.sidebar.caption(f"Next-month risk: **{row['breach_risk']:.1%}**")

    tabs = st.tabs(["Overview", "Mandate vs actual", "Early warning & SHAP", "Overlap & month-over-month",
                    "Concentration", "Alerts", "Methodology & data quality"])

    # ------------------------------------------------------------------ overview
    with tabs[0]:
        c = st.columns(5)
        counts = ms["status"].value_counts()
        c[0].metric("Funds scored", len(ms))
        c[1].metric("In breach", int(counts.get("breach", 0)))
        c[2].metric("At risk", int(counts.get("at_risk", 0)))
        c[3].metric("Unverified", int(counts.get("unverified", 0)))
        c[4].metric("Style watch", int(counts.get("watch", 0)))

        flagged = ms[ms["status"].isin(["breach", "at_risk", "unverified"])].sort_values("headroom")
        if not flagged.empty:
            top_names = ", ".join(f"{r['fund_name']} ({STATUS_LABELS.get(r['status'], r['status'])})" for _, r in flagged.head(5).iterrows())
            st.info(f"**Analyst Attention ({pd.Timestamp(as_of).strftime('%b %Y')}):** {len(flagged)} fund(s) flagged for mandate breach or floor pressure: {top_names}.")

        view = ms.assign(
            _r=ms["status"].map(STATUS_RANK),
            _status_label=ms["status"].map(lambda s: STATUS_LABELS.get(s, s)),
        ).sort_values(["_r", "headroom"], ascending=[False, True])
        table = view[["fund_name", "sebi_category", "_status_label", "headroom", "mandate_adherence",
                      "style_purity_score", "breach_risk"]].rename(columns={
            "fund_name": "Fund", "sebi_category": "Category", "_status_label": "Status", "headroom": "Headroom to floor",
            "mandate_adherence": "Mandate adherence", "style_purity_score": "Style purity",
            "breach_risk": "Next-month risk"})
        st.dataframe(_style_status(table, "Status").format(
            {"Headroom to floor": _pct, "Mandate adherence": "{:.2f}", "Style purity": "{:.2f}",
             "Next-month risk": _pct}, na_rep="n/a"), width="stretch", hide_index=True)

        mandated_ms = ms[ms["headroom"].notna()].copy()
        if not mandated_ms.empty:
            st.subheader("Mandate headroom vs. style purity")
            mandated_ms["headroom_pp"] = mandated_ms["headroom"] * 100.0
            figq = px.scatter(
                mandated_ms,
                x="headroom_pp",
                y="style_purity_score",
                color="status",
                color_discrete_map=STATUS_COLORS,
                hover_name="fund_name",
                hover_data={"sebi_category": True, "headroom_pp": ":.1f", "style_purity_score": ":.2f", "status": False},
                labels={"headroom_pp": "Headroom above binding floor (pp of NAV)", "style_purity_score": "Style purity (0 to 1)"},
            )
            figq.add_vline(x=0, line_dash="dash", line_color="#d62728", annotation_text="Breach line (0 pp)")
            figq.add_hline(y=STYLE_PURITY_THRESHOLD, line_dash="dot", line_color="#888",
                           annotation_text=f"Purity threshold ({STYLE_PURITY_THRESHOLD:.2f})")
            figq.update_traces(marker=dict(size=12, line=dict(width=1, color="white")))
            figq.update_layout(height=360, margin=dict(l=0, r=0, t=20, b=0))
            st.plotly_chart(figq, width="stretch")

        st.subheader("Status by month")
        heat = scores.assign(m=pd.to_datetime(scores["as_of_date"]).dt.strftime("%Y-%m"),
                             v=scores["status"].map(STATUS_RANK))
        piv = heat.pivot(index="fund_name", columns="m", values="v")
        scale = [[0, STATUS_COLORS["ok"]], [.25, STATUS_COLORS["watch"]], [.5, STATUS_COLORS["at_risk"]],
                 [.75, STATUS_COLORS["unverified"]], [1, STATUS_COLORS["breach"]]]
        fig = go.Figure(go.Heatmap(z=piv.values, x=piv.columns, y=piv.index, colorscale=scale, zmin=0, zmax=4,
                                   showscale=False, xgap=2, ygap=2,
                                   hovertemplate="%{y}<br>%{x}<extra></extra>"))
        fig.update_layout(height=max(260, 28 * len(piv)), margin=dict(l=0, r=0, t=10, b=0))
        st.plotly_chart(fig, width="stretch")
        st.caption("Green = compliant, yellow = style watch, orange = at risk, purple = unverified, red = mandate breach.")

    # ------------------------------------------------------------------ mandate
    with tabs[1]:
        st.subheader(f"{fund}  |  {row['sebi_category']}")
        floors = CATEGORY_MANDATES.get(row["sebi_category"], {})
        a, b, d = st.columns(3)
        a.metric("Status", STATUS_LABELS.get(str(row["status"]), str(row["status"])))
        if floors:
            a2 = f"{row['tier_share']:.1%} {row['required_tier']}-cap vs {row['required_floor']:.0%} floor"
            b.metric("Binding floor", a2)
            d.metric("Headroom", _pct(row["headroom"]), delta=None if pd.isna(row["headroom_change"])
                     else f"{row['headroom_change'] * 100:+.1f} pp vs last month")
        else:
            b.metric("Binding floor", "none for this category")
            d.metric("Style purity", "n/a" if pd.isna(row["style_purity_score"]) else f"{row['style_purity_score']:.2f}")
        mix = cur_f.groupby("cap_tier")["pct_of_nav"].sum().reset_index()
        figm = px.bar(mix, x="cap_tier", y="pct_of_nav", color="cap_tier", color_discrete_map=TIER_COLORS,
                      labels={"pct_of_nav": "% of NAV", "cap_tier": "Cap tier"}, title="Holdings by cap tier")
        for t, fl in floors.items():
            figm.add_hline(y=fl * 100, line_dash="dash", annotation_text=f"{t} floor {fl:.0%}")
        st.plotly_chart(figm, width="stretch")
        if floors:
            hist = scores[scores["scheme_code"].astype(str) == code].sort_values("as_of_date")
            figh = px.line(hist, x="as_of_date", y=hist["headroom"] * 100, markers=True,
                           labels={"y": "Headroom (pp of NAV)", "as_of_date": "Month"},
                           title="Headroom above the binding floor (below 0 = breach)")
            figh.add_hline(y=0, line_color="red")
            st.plotly_chart(figh, width="stretch")

    # ------------------------------------------------------------------ SHAP
    with tabs[2]:
        st.subheader("Early warning: next-month mandate drift & SHAP attribution")
        st.info(shap_status_message())
        ex = explain_fund_drift(code, as_of)
        st.caption(ex["note"])
        stocks = ex["stocks"]
        if ex["method"] == "shap":
            r1, r2, r3 = st.columns(3)
            r1.metric("Predicted drift risk (next month)", _pct(ex["risk"]))
            r2.metric("Model baseline (log-odds)", f"{ex['base_value']:.2f}")
            r3.metric("Binding headroom", _pct(row["headroom"]))
            f = ex["features"]
            col_left, col_right = st.columns(2)
            with col_left:
                figf = px.bar(
                    f.iloc[::-1], x="shap", y="feature", orientation="h",
                    color=(f.iloc[::-1]["shap"] > 0).map({True: "pushes toward drift", False: "pushes toward compliance"}),
                    color_discrete_map={"pushes toward drift": "#d62728", "pushes toward compliance": "#2ca02c"},
                    title="Fund-level feature SHAP contributions",
                    labels={"shap": "SHAP (log-odds)", "feature": "Feature"},
                )
                st.plotly_chart(figf, width="stretch")
            with col_right:
                if not stocks.empty:
                    top_st = stocks.reindex(stocks["shap_value"].abs().sort_values(ascending=False).index).head(12)
                    figs = px.bar(
                        top_st.iloc[::-1], x="shap_value", y="stock_name", orientation="h",
                        color="cap_tier", color_discrete_map=TIER_COLORS,
                        hover_data={"pct_of_nav": ":.2f", "weight_change": ":+.2f", "off_mandate": True},
                        title="Top stocks driving SHAP attribution",
                        labels={"shap_value": "Allocated SHAP (log-odds)", "stock_name": "Stock", "cap_tier": "Cap tier"},
                    )
                    st.plotly_chart(figs, width="stretch")
        elif ex["method"] == "rule" and not stocks.empty:
            m1, m2, m3 = st.columns(3)
            if pd.notna(row["headroom"]):
                m1.metric("Binding headroom", _pct(row["headroom"]))
                m2.metric("Off-mandate equity share", _pct(row["off_mandate_share"]))
                m3.metric("MoM cap-tier shift", f"{row['mom_cap_shift']:.2f}")
                off = stocks[stocks["off_mandate"]].head(12)
                if not off.empty:
                    fig_rule = px.bar(
                        off.iloc[::-1], x="pct_of_nav", y="stock_name", orientation="h",
                        color="cap_tier", color_discrete_map=TIER_COLORS,
                        hover_data={"weight_change": ":+.2f", "sector": True},
                        title="Top off-mandate holdings driving floor pressure",
                        labels={"pct_of_nav": "% of NAV", "stock_name": "Stock", "cap_tier": "Cap tier"},
                    )
                    st.plotly_chart(fig_rule, width="stretch")
            else:
                m1.metric("Style purity", "n/a" if pd.isna(row["style_purity_score"]) else f"{row['style_purity_score']:.2f}")
                m2.metric("Top-5 weight", _pct(row["top5_weight"]))
                m3.metric("MoM sector shift", f"{row['mom_sector_shift']:.2f}")
                movers = stocks.assign(_abs=stocks["weight_change"].abs()).sort_values(
                    ["_abs", "pct_of_nav"], ascending=False).head(12)
                fig_rule = px.bar(
                    movers.iloc[::-1], x="pct_of_nav", y="stock_name", orientation="h",
                    color="cap_tier", color_discrete_map=TIER_COLORS,
                    hover_data={"weight_change": ":+.2f", "sector": True},
                    title="Largest holdings & month-over-month movers",
                    labels={"pct_of_nav": "% of NAV", "stock_name": "Stock", "cap_tier": "Cap tier"},
                )
                st.plotly_chart(fig_rule, width="stretch")
        st.subheader("Holdings, ranked by contribution")
        if not stocks.empty:
            show = stocks.rename(columns={"stock_name": "Stock", "sector": "Sector", "cap_tier": "Cap tier",
                                          "pct_of_nav": "% NAV", "prev_pct": "Prev % NAV",
                                          "weight_change": "Change (pp)", "off_mandate": "Off-mandate",
                                          "shap_value": "SHAP (allocated)"})
            st.dataframe(show.head(20).style.format(
                {"% NAV": "{:.2f}", "Prev % NAV": "{:.2f}", "Change (pp)": "{:+.2f}", "SHAP (allocated)": "{:+.3f}"},
                na_rep="-"), width="stretch", hide_index=True)
            if ex["method"] == "shap":
                st.caption("Stock-level values allocate each feature's SHAP to the holdings that drive it "
                           "(off-mandate weight, weight changes, top-5 weights). See Methodology.")

    # ------------------------------------------------------------------ overlap & MoM
    with tabs[3]:
        prev_d = (pd.Timestamp(as_of) - pd.DateOffset(months=1)).strftime("%Y-%m-%d")
        prev_h = _month(holdings, prev_d)
        prev_f = prev_h[prev_h["scheme_code"].astype(str) == code]
        k = st.columns(4)
        k[0].metric("Overlap with category peers", "n/a" if pd.isna(row["peer_holdings_overlap"]) else f"{row['peer_holdings_overlap']:.2f}")
        k[1].metric("Overlap with last month", f"{row['mom_overlap']:.2f}")
        k[2].metric("Top-20 churn", f"{row['churn_rate']:.0%}")
        k[3].metric("Cap-mix shift", f"{row['mom_cap_shift']:.2f}")
        if prev_f.empty:
            st.info("No previous month for this fund, so no changes to show.")
        else:
            chg = month_over_month_changes(cur_f, prev_f)
            chg = chg[chg["weight_change"].abs() > 0.01].head(25)
            st.dataframe(chg.rename(columns={"stock_name": "Stock", "pct_of_nav": "% NAV", "prev_pct": "Prev % NAV",
                                             "weight_change": "Change (pp)", "change_type": "Change"}),
                         width="stretch", hide_index=True)
        trend = scores[scores["scheme_code"].astype(str) == code].sort_values("as_of_date")
        st.plotly_chart(px.line(trend, x="as_of_date", y=["style_purity_score", "mom_overlap", "peer_holdings_overlap"],
                                markers=True, title="Style purity and overlap over time",
                                labels={"value": "score", "as_of_date": "Month", "variable": ""}),
                        width="stretch")

    # ------------------------------------------------------------------ concentration
    with tabs[4]:
        st.caption("Concentration is risk, not a mandate violation, and is kept out of the purity score.")
        conc = ms[["fund_name", "hhi_concentration", "top5_weight", "top_sector_weight"]].sort_values(
            "hhi_concentration", ascending=False)
        st.dataframe(conc.rename(columns={"fund_name": "Fund", "hhi_concentration": "Sector HHI",
                                          "top5_weight": "Top-5 % NAV", "top_sector_weight": "Top sector share"}),
                     width="stretch", hide_index=True)
        sec = cur_f.groupby("sector")["pct_of_nav"].sum().reset_index()
        st.plotly_chart(px.pie(sec, names="sector", values="pct_of_nav", title=f"Sector mix - {fund}", hole=.4),
                        width="stretch")

    # ------------------------------------------------------------------ alerts
    with tabs[5]:
        month_alerts = alerts[pd.to_datetime(alerts["as_of_date"]).dt.strftime("%Y-%m-%d") == as_of] if not alerts.empty else alerts
        if month_alerts.empty:
            st.success("No alerts for this month.")
        else:
            st.dataframe(month_alerts[["severity", "alert_type", "fund_name", "message"]],
                         width="stretch", hide_index=True)
        if not alerts.empty:
            st.download_button("Download all alerts (CSV)", alerts.to_csv(index=False), "alerts.csv", "text/csv")

    # ------------------------------------------------------------------ methodology
    with tabs[6]:
        st.markdown(f"""
**What is flagged.** For categories with SEBI cap-tier floors (Large 80% large-cap, Mid 65% mid-cap, Small 65%
small-cap, Large & Mid 35%/35%, Multi 25% each), a **breach** is a shortfall above {MANDATE_TOLERANCE * 100:.0f} pp of NAV against any floor.
*Headroom* is the margin above the tightest floor. **At risk** means headroom is under {WARN_HEADROOM * 100:.0f} pp and falling, or model risk >= {RISK_THRESHOLD:.0%}.
**Unverified** means a possible breach where too many holdings could not be matched to a cap tier to be sure.

**Style purity** (0 to 1) blends overlap with category peers (0.30), sector mix vs peers (0.25), cap mix vs peers (0.20)
and mandate adherence (0.25). Funds with fewer than two same-category peers are judged on mandate alone.
Flexi/ELSS funds have no tier floor; a low purity there means "different from peers", not "violating".

**Early-warning model.** XGBoost predicts *next month's* mandate breach (or mandate floor pressure when fewer than 3
confirmed breaches exist in early history) from headroom, its momentum, off-mandate share, turnover and concentration.
It is validated out-of-time (train on the past, test on the next month). Exact TreeSHAP then explains each prediction,
and stock-level numbers allocate each feature's SHAP to the holdings that drive it.

**Limitations.** (1) Cap tiers use NSE/AMFI half-yearly lists; SEBI allows time to rebalance after reclassification, so
a "breach" right after a list change can be passive. (2) Only equity-share ISINs (INE...01...) are analysed; overseas,
debt and derivative sleeves are ignored, which lowers equity coverage for some funds. (3) Portfolios are month-end
snapshots; intra-month changes are invisible. (4) Treat the model's probability as an analytical screen to investigate,
not a regulatory verdict.
""")
        if meta:
            st.json({k: meta[k] for k in meta if k != "features"})
        st.subheader("Data quality for this month")
        dq = ms[["fund_name", "equity_coverage", "unclassified_share", "dq_flag"]].rename(columns={
            "fund_name": "Fund", "equity_coverage": "Equity coverage (% NAV)", "unclassified_share": "Unclassified share",
            "dq_flag": "Issue"})
        st.dataframe(dq.style.format({"Equity coverage (% NAV)": "{:.1%}", "Unclassified share": "{:.1%}"}),
                     width="stretch", hide_index=True)


render()
