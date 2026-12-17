#!/usr/bin/env bash
# One command: download data (if needed), train (if needed), start API + dashboard.
set -e
cd "$(dirname "$0")"
[ -f data/creditcard.csv ] || python scripts/download_data.py
[ -f models/fraud.joblib ] && [ -f models/news.joblib ] || python scripts/train.py all
uvicorn xai_detect.api:app --host 0.0.0.0 --port 8000 &
API_PID=$!
trap "kill $API_PID" EXIT
sleep 3
streamlit run dashboard/app.py --server.port 8501 --server.address 0.0.0.0
