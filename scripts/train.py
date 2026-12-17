"""Train, evaluate and save the models.

    python scripts/train.py news            # HyCRED (TF-IDF + metadata + credit history)
    python scripts/train.py news --transformer   # + RoBERTa embeddings (needs requirements-transformer.txt)
    python scripts/train.py fraud           # HACS
    python scripts/train.py all
Add --fast for a quick smoke run.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from xai_detect.config import DATA_DIR, MODEL_DIR, SEED  # noqa: E402
from xai_detect.fraud import HACS  # noqa: E402
from xai_detect.news import HyCRED, load_liar  # noqa: E402


def report(y, p, thr):
    yh = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, yh).ravel()
    return {"accuracy": accuracy_score(y, yh), "precision": precision_score(y, yh, zero_division=0),
            "recall": recall_score(y, yh), "f1": f1_score(y, yh), "roc_auc": roc_auc_score(y, p),
            "pr_auc": average_precision_score(y, p), "fpr": fp / (fp + tn), "threshold": thr,
            "tp": int(tp), "fp": int(fp), "fn": int(fn), "tn": int(tn)}


def train_news(args):
    tr, va, te = (load_liar(DATA_DIR / f"liar_{s}.tsv") for s in ("train", "valid", "test"))
    t0 = time.time()
    m = HyCRED(use_transformer=args.transformer, fast=args.fast).fit(tr, va)
    res = report(te.y.values, m.predict_proba(te), m.threshold)
    res.update(train_seconds=round(time.time() - t0, 1), n_train=len(tr), n_test=len(te), transformer=args.transformer)
    save("news", m, res)
    cols = ["text", "speaker", "party", "state", "job", "context", "subject", "label"]
    te[cols].sample(60, random_state=SEED).rename(columns={"label": "true_label"}).to_csv(
        MODEL_DIR / "sample_news.csv", index=False)


def train_fraud(args):
    d = pd.read_csv(DATA_DIR / "creditcard.csv")
    tr, t = train_test_split(d, test_size=.30, stratify=d.Class, random_state=SEED)
    va, te = train_test_split(t, test_size=.50, stratify=t.Class, random_state=SEED)
    t0 = time.time()
    m = HACS(fast=args.fast).fit(tr, va)
    res = report(te.Class.values, m.predict_proba(te), m.threshold)
    res.update(train_seconds=round(time.time() - t0, 1), n_train=len(tr), n_test=len(te))
    save("fraud", m, res)
    # replay file for the real-time simulator: all test frauds + legit sample, time-ordered
    s = pd.concat([te[te.Class == 1], te[te.Class == 0].sample(2000, random_state=SEED)]).sort_values("Time")
    s.to_csv(MODEL_DIR / "sample_transactions.csv", index=False)


def save(name, m, res):
    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(m, MODEL_DIR / f"{name}.joblib", compress=3)
    (MODEL_DIR / f"{name}_metrics.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"\n[{name}] test metrics")
    for k, v in res.items():
        print(f"  {k:15s} {v:.4f}" if isinstance(v, (float, np.floating)) else f"  {k:15s} {v}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("module", choices=["news", "fraud", "all"])
    ap.add_argument("--transformer", action="store_true", help="add RoBERTa embeddings to HyCRED")
    ap.add_argument("--fast", action="store_true", help="smaller models for a quick test")
    a = ap.parse_args()
    if a.module in ("news", "all"):
        train_news(a)
    if a.module in ("fraud", "all"):
        train_fraud(a)
