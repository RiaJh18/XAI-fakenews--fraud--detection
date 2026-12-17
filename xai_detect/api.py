"""FastAPI inference service for both modules.

Run:  uvicorn xai_detect.api:app --reload
Docs: http://localhost:8000/docs
"""
from __future__ import annotations

import json
import time
from contextlib import asynccontextmanager
from typing import Optional

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, create_model

from . import __version__, db
from .config import MODEL_DIR

MODELS: dict = {}


@asynccontextmanager
async def lifespan(_app):
    db.engine()
    for n in ("news", "fraud"):
        try:
            model(n)
        except HTTPException:
            pass
    yield


app = FastAPI(title="XAI Fake-News & Fraud Detection API", version=__version__, lifespan=lifespan,
              description="HyCRED (fake news) and HACS (financial fraud) with SHAP explanations.")
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


def model(name: str):
    if name not in MODELS:
        path = MODEL_DIR / f"{name}.joblib"
        if not path.exists():
            raise HTTPException(503, f"Model '{name}' not trained yet. Run: python scripts/train.py {name}")
        MODELS[name] = joblib.load(path)
    return MODELS[name]


class NewsIn(BaseModel):
    text: str = Field(..., min_length=3, examples=["Says the unemployment rate has doubled in the last five years."])
    speaker: Optional[str] = Field(None, examples=["barack-obama"])
    party: Optional[str] = Field(None, examples=["democrat"])
    state: Optional[str] = None
    job: Optional[str] = None
    context: Optional[str] = Field(None, examples=["a speech"])
    subject: Optional[str] = Field(None, examples=["economy,jobs"])
    true_label: Optional[str] = None


TxnIn = create_model("TxnIn", Time=(float, ...), Amount=(float, Field(..., ge=0)),
                     **{f"V{i}": (float, ...) for i in range(1, 29)}, true_label=(Optional[str], None))


@app.get("/health")
def health():
    return {"status": "ok", "version": __version__,
            "models_loaded": {n: (MODEL_DIR / f"{n}.joblib").exists() for n in ("news", "fraud")}}


@app.post("/predict/news")
def predict_news(item: NewsIn, explain: bool = True):
    m = model("news")
    t0 = time.perf_counter()
    payload = item.model_dump(exclude={"true_label"}, exclude_none=True)
    p = float(m.predict_proba(pd.DataFrame([payload]))[0])
    label = "potentially_fake" if p >= m.threshold else "authentic"
    exp = m.explain(payload) if explain else {}
    ms = (time.perf_counter() - t0) * 1000
    rec = db.save(module="news", label=label, score=p, threshold=m.threshold, latency_ms=ms,
                  input_json=json.dumps(payload), explanation_json=json.dumps(exp), true_label=item.true_label)
    return {"id": rec.id, "label": label, "probability_fake": round(p, 4), "threshold": round(m.threshold, 4),
            "latency_ms": round(ms, 1), "explanation": exp,
            "note": "Model prediction for human review, not a verified fact-check."}


@app.post("/predict/txn")
def predict_txn(item: TxnIn, explain: bool = True):  # type: ignore[valid-type]
    m = model("fraud")
    t0 = time.perf_counter()
    payload = item.model_dump(exclude={"true_label"})
    p = float(m.predict_proba(pd.DataFrame([payload]))[0])
    label = "flag_for_review" if p >= m.threshold else "legitimate"
    exp = m.explain(payload) if (explain and label == "flag_for_review") else {}
    ms = (time.perf_counter() - t0) * 1000
    rec = db.save(module="txn", label=label, score=p, threshold=m.threshold, latency_ms=ms,
                  input_json=json.dumps(payload), explanation_json=json.dumps(exp), true_label=item.true_label)
    return {"id": rec.id, "label": label, "fraud_score": round(p, 4), "threshold": round(m.threshold, 4),
            "latency_ms": round(ms, 1), "explanation": exp,
            "note": "Flagged transactions need analyst review; this is not confirmed fraud."}


@app.get("/explain/{pid}")
def explain(pid: int):
    rec = db.get(pid)
    if not rec:
        raise HTTPException(404, "prediction not found")
    if not rec["explanation"]:
        name = "news" if rec["module"] == "news" else "fraud"
        rec["explanation"] = model(name).explain(rec["input"])
    return rec


@app.get("/history")
def history(module: Optional[str] = Query(None, pattern="^(news|txn)$"), limit: int = Query(100, le=1000)):
    return db.history(module, limit)


@app.get("/stats")
def stats():
    return db.stats()


@app.get("/metrics")
def metrics():
    out = {}
    for n in ("news", "fraud"):
        f = MODEL_DIR / f"{n}_metrics.json"
        if f.exists():
            out[n] = json.loads(f.read_text())
    return out
