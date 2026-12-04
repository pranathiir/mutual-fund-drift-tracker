#!/bin/sh
# Container / hosted start-up: build the database from committed disclosures (or the labelled
# demo set if there are none), then serve the dashboard. Safe to run on every start.
set -e
python -m src.pipeline bootstrap
exec streamlit run dashboard/app.py \
  --server.address=0.0.0.0 \
  --server.port="${PORT:-8501}"
