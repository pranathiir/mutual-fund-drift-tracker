# Mutual Fund Drift Tracker

Do Indian equity mutual funds still hold what their SEBI category promises?

Every month each AMC publishes its full portfolio. This project parses those public disclosures, checks each
fund against its category's cap-tier floors (e.g. a *Large Cap* fund must keep >= 80% of NAV in large-cap stocks),
scores how far funds drift in style, **warns a month ahead** when a fund is heading towards a breach, and explains
*which holdings* are driving the risk using SHAP.

> It is an analytical screen built on public data. It is **not** a regulatory compliance determination.

## What it does

| Stage | What happens |
|---|---|
| **Ingest** | Parses AMC portfolio workbooks (one sheet per scheme, or several per sheet; `.xlsx`/`.xls`/`.csv`/`.zip`). Keeps equity-share ISINs only, converts lakhs to crore, matches schemes to `config/funds.yaml`. |
| **Classify** | Maps each stock to large/mid/small using the NSE/AMFI list *that was in force for that month* (ISIN, then name, then fuzzy name). Unmatched holdings stay `other` and are reported, never guessed. |
| **Score** | Mandate breach (rule on % of NAV), headroom to the binding floor, style purity vs. category peers, month-over-month drift, concentration (HHI, top-N), data-quality guards. |
| **Warn** | XGBoost predicts *next month's* breach, validated out-of-time. SHAP explains each prediction; values are allocated to individual stocks (see Methodology in the dashboard). |
| **Alert** | Month-over-month transitions: `new_breach`, `ongoing_breach`, `at_risk`, `recovered`, `unverified`, `style_watch`, `data_quality` -> database, `reports/alerts_YYYY-MM.md`, optional email. |
| **Serve** | Streamlit dashboard: status heatmap, headroom trend, SHAP, overlap, concentration, alerts, methodology. |

## Quick start (Windows PowerShell)

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements-dev.txt
pytest                                   # 42 tests
python -m src.pipeline bootstrap         # builds the DB (demo data if you have no files yet)
streamlit run dashboard/app.py
```

With no real files, the app loads a **clearly labelled synthetic demo** (fictional "DEMO ..." funds; a warning banner
says so on every page). It exists so you can see every feature work offline. Nothing in it describes a real fund.

## Using real data

1. Download the monthly portfolio statements for the funds you track (AMFI's *Portfolio Disclosure* page links to each
   AMC; they appear by about the 10th of the next month).
2. Put them in `data/disclosures/<YYYY-MM>/` (folder name = the month the portfolio is *as of*).
3. See what the parser finds: `python -m src.ingest --list-schemes data/disclosures/2025-11/hdfc.xlsx`
4. Edit `config/funds.yaml` so each fund's `match` phrases fit the names you see (funds get renamed).
5. Put the half-yearly NSE/AMFI cap lists in `data/reference/` (add older lists for older months).
6. `python -m src.pipeline backfill`, then run the dashboard. Real data automatically replaces the demo set.

Check the **data-quality panel** after the first run: unclassified share and equity coverage tell you whether the
parser and cap lists fit your files. AMC files I haven't seen may need small tweaks to the header aliases in
`src/amc_parser.py` (`HEADER_ALIASES`).

Optional automation: fill `config/sources.yaml` with the URL pattern for each AMC file; the monthly GitHub Action
downloads new files, rebuilds, and commits them so a hosted app picks them up.

## Deploy

**Streamlit Community Cloud (easiest, free):** push to GitHub, go to share.streamlit.io, *New app*, main file
`dashboard/app.py`. The app builds its own database on start-up from `data/disclosures/` (or shows the demo).

**Docker / Render:** `docker compose up --build` locally, or create a Render *Blueprint* from this repo
(`render.yaml`). The container runs `scripts/start.sh` (bootstrap, then serve) and has a health check.

Notes: SQLite on free hosts is ephemeral, which is fine because the database is rebuilt from the committed files.
Set `USE_POSTGRES=true` and `DATABASE_URL` if you want persistence. Leave `ENABLE_UPLOAD=false` on public
deployments (uploads write to the server).

## Security

* **Never commit `.env`.** `.gitignore` covers it. If a `.env` was ever pushed, treat its passwords as exposed:
  rotate the database password and the Gmail app password, and remove it from history
  (`git rm --cached .env`, then `git filter-repo`, or recreate the repo).
* TLS verification is never disabled (a test enforces it). If a corporate network breaks certificates, install
  `pip-system-certs` rather than turning verification off.

## Methodology and honest limitations

* **Breach** = shortfall above 1 pp of NAV against any floor (`MANDATE_TOLERANCE`). A breach is flagged only if it
  holds even when all unclassified holdings are assumed to be in the needed tier; otherwise it is `unverified`.
* **Cap lists change twice a year.** SEBI gives time to rebalance after reclassification, so a "breach" right after a
  list change can be passive. Use the right list for each month.
* Foreign, debt and derivative sleeves are ignored (equity-share ISINs only), so some funds show equity coverage
  below 100%.
* **The model learns from few events.** On the synthetic demo it scores well because the drift is scripted; that proves
  the pipeline works, not that it predicts real funds. Judge it on real history using the out-of-time AUC shown in the
  dashboard, and treat its output as a prompt to investigate.
* Stock-level SHAP values are an *allocation* of exact fund-level TreeSHAP values to the holdings that drive each
  feature; they sum back to the fund's total. They are not native per-stock SHAP.
* Month-end snapshots only; intra-month trading is invisible.

## Layout

```
config/            funds.yaml (tracked funds), sources.yaml (optional download URLs)
data/disclosures/  <YYYY-MM>/ AMC files (commit these)      data/reference/  cap lists
src/               amc_parser, cap_tiers, ingest, features, model, alerts, pipeline, demo_data, db, config
dashboard/app.py   Streamlit app          scheduler.py  APScheduler (15th of each month, previous month)
scripts/           start.sh, fetch_disclosures.py           tests/  42 tests, incl. one per bug fixed
```
