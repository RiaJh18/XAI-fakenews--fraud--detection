"""Real-time transaction stream simulator.

Replays held-out test transactions to the running API at a fixed rate, as a payment
gateway would, and prints a live tally. Open the dashboard's "Live monitor" tab to watch.

    python scripts/stream_simulator.py --rate 5 --n 500
"""
import argparse
import sys
import time
from pathlib import Path

import pandas as pd
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from xai_detect.config import API_URL, MODEL_DIR  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rate", type=float, default=5, help="transactions per second")
    ap.add_argument("--n", type=int, default=300, help="how many transactions to send")
    ap.add_argument("--api", default=API_URL)
    ap.add_argument("--shuffle", action="store_true")
    a = ap.parse_args()
    df = pd.read_csv(MODEL_DIR / "sample_transactions.csv")
    if a.shuffle:
        df = df.sample(frac=1, random_state=0)
    df = df.head(a.n)
    tp = fp = fn = tn = 0
    gap = 1.0 / a.rate
    for i, row in enumerate(df.itertuples(index=False), 1):
        t0 = time.time()
        body = {k: float(getattr(row, k)) for k in df.columns if k != "Class"}
        body["true_label"] = "fraud" if row.Class == 1 else "legitimate"
        r = requests.post(f"{a.api}/predict/txn", json=body, timeout=30).json()
        flagged, fraud = r["label"] == "flag_for_review", row.Class == 1
        tp += flagged and fraud; fp += flagged and not fraud; fn += (not flagged) and fraud; tn += (not flagged) and not fraud
        if flagged or fraud:
            tag = "CAUGHT " if flagged and fraud else ("FALSE ALARM" if flagged else "MISSED ")
            top = ", ".join(f["feature"] for f in r["explanation"].get("top_features", [])[:3])
            print(f"#{i:4d} amount={row.Amount:9.2f} score={r['fraud_score']:.3f} {tag}  {top}")
        if i % 100 == 0:
            print(f"--- {i} sent | caught {tp} | missed {fn} | false alarms {fp} | legit passed {tn}")
        time.sleep(max(0.0, gap - (time.time() - t0)))
    print(f"\nDONE: {len(df)} transactions | caught {tp} | missed {fn} | false alarms {fp} | legit passed {tn}")


if __name__ == "__main__":
    main()
