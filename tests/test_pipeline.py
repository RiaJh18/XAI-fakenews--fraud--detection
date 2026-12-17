"""End-to-end tests on small synthetic data (no downloads needed) — run by GitHub Actions."""
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

TMP = Path(tempfile.mkdtemp())
os.environ["MODEL_DIR"] = str(TMP)
os.environ["DATABASE_URL"] = f"sqlite:///{TMP / 'test.db'}"

from fastapi.testclient import TestClient  # noqa: E402

from xai_detect.fraud import HACS  # noqa: E402
from xai_detect.news import HyCRED  # noqa: E402

rng = np.random.RandomState(0)


def synthetic_txn(n, fraud_rate=.02):
    y = (rng.rand(n) < fraud_rate).astype(int)
    d = pd.DataFrame(rng.randn(n, 28), columns=[f"V{i}" for i in range(1, 29)])
    d.loc[y == 1, ["V14", "V4", "V12"]] += np.array([-4, 3, -3])
    d["Amount"] = rng.exponential(80, n); d["Time"] = np.sort(rng.uniform(0, 172800, n)); d["Class"] = y
    return d


def synthetic_news(n):
    fake_w, real_w = ["hoax", "billion", "never", "doubled", "secret"], ["percent", "report", "since", "budget", "data"]
    rows = []
    for i in range(n):
        y = int(rng.rand() < .45)
        words = rng.choice(fake_w if y else real_w, 4).tolist() + rng.choice(["the", "says", "state", "tax"], 4).tolist()
        rows.append(dict(label=rng.choice(["false", "pants-fire"]) if y else rng.choice(["true", "half-true"]),
                         text=" ".join(words), speaker=f"sp{rng.randint(20)}", party=rng.choice(["democrat", "republican"]),
                         state="texas", job="senator", context="a speech", subject="economy,taxes", y=y))
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def client():
    tx = synthetic_txn(4000)
    joblib.dump(HACS(fast=True).fit(tx.iloc[:3000], tx.iloc[3000:]), TMP / "fraud.joblib")
    nw = synthetic_news(600)
    joblib.dump(HyCRED(fast=True).fit(nw.iloc[:450], nw.iloc[450:]), TMP / "news.joblib")
    from xai_detect.api import app
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health").json()
    assert r["status"] == "ok" and all(r["models_loaded"].values())


def test_news_prediction_and_explanation(client):
    r = client.post("/predict/news", json={"text": "secret hoax doubled billion", "speaker": "sp1", "party": "democrat"})
    assert r.status_code == 200
    j = r.json()
    assert j["label"] in {"potentially_fake", "authentic"} and 0 <= j["probability_fake"] <= 1
    assert j["explanation"]["top_tokens"] and j["explanation"]["top_features"]


def test_txn_prediction_flags_fraud_pattern(client):
    base = {f"V{i}": 0.0 for i in range(1, 29)} | {"Amount": 50.0, "Time": 1000.0}
    fraud = base | {"V14": -6.0, "V4": 5.0, "V12": -5.0}
    a = client.post("/predict/txn", json=base).json()
    b = client.post("/predict/txn", json=fraud).json()
    assert b["fraud_score"] > a["fraud_score"]
    assert b["label"] == "flag_for_review" and b["explanation"]["top_features"]


def test_validation_rejects_missing_fields(client):
    assert client.post("/predict/txn", json={"Amount": 1.0}).status_code == 422
    assert client.post("/predict/news", json={"text": ""}).status_code == 422


def test_history_explain_stats(client):
    h = client.get("/history").json()
    assert len(h) >= 3
    e = client.get(f"/explain/{h[0]['id']}").json()
    assert "explanation" in e and "input" in e
    assert client.get("/stats").status_code == 200
    assert client.get("/explain/999999").status_code == 404
