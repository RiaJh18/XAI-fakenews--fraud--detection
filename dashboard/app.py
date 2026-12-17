"""Streamlit dashboard for the XAI detection platform.

    streamlit run dashboard/app.py
Needs the API running (uvicorn xai_detect.api:app).
"""
import os
import sys
import time
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from xai_detect.config import API_URL, MODEL_DIR  # noqa: E402

API = os.getenv("API_URL", API_URL)
st.set_page_config(page_title="XAI Fake-News & Fraud Detection", page_icon="🛡️", layout="wide")


def api(method, path, **kw):
    try:
        r = requests.request(method, f"{API}{path}", timeout=60, **kw)
        r.raise_for_status()
        return r.json()
    except requests.RequestException as e:
        st.error(f"API not reachable at {API} ({e}). Start it with: uvicorn xai_detect.api:app")
        st.stop()


def shap_chart(feats, key="shap"):
    if not feats:
        return
    df = pd.DataFrame(feats).set_index("feature")[[key]].iloc[::-1]
    st.bar_chart(df, horizontal=True, height=40 + 28 * len(df))


st.title("🛡️ Integrated XAI Framework — Fake News & Financial Fraud")
h = api("GET", "/health")
c1, c2, c3 = st.columns(3)
c1.metric("API", h["status"]); c2.metric("News model", "ready" if h["models_loaded"]["news"] else "missing")
c3.metric("Fraud model", "ready" if h["models_loaded"]["fraud"] else "missing")

tab_news, tab_txn, tab_live, tab_hist, tab_about = st.tabs(
    ["📰 News check", "💳 Transaction check", "📡 Live monitor", "🗂 History", "ℹ️ Model info"])

# ---------------- News ----------------
with tab_news:
    samples = pd.read_csv(MODEL_DIR / "sample_news.csv") if (MODEL_DIR / "sample_news.csv").exists() else None
    if samples is not None and st.button("Load a random LIAR test statement"):
        st.session_state.news = samples.sample(1).iloc[0].fillna("").to_dict()
    s = st.session_state.get("news", {})
    text = st.text_area("Statement / headline", s.get("text", ""), height=100)
    cols = st.columns(3)
    speaker = cols[0].text_input("Speaker (e.g. barack-obama)", s.get("speaker", ""))
    party = cols[1].text_input("Party", s.get("party", ""))
    context = cols[2].text_input("Context / venue", s.get("context", ""))
    cols = st.columns(3)
    subject = cols[0].text_input("Subject(s), comma separated", s.get("subject", ""))
    state = cols[1].text_input("State", s.get("state", ""))
    job = cols[2].text_input("Speaker job", s.get("job", ""))
    if s.get("true_label"):
        st.caption(f"PolitiFact verdict for this sample: **{s['true_label']}**")
    if st.button("Analyse statement", type="primary", disabled=len(text.strip()) < 3):
        body = {k: v for k, v in dict(text=text, speaker=speaker, party=party, context=context,
                                      subject=subject, state=state, job=job).items() if v}
        r = api("POST", "/predict/news", json=body)
        fake = r["label"] == "potentially_fake"
        (st.error if fake else st.success)(
            f"**{'POTENTIALLY FAKE' if fake else 'AUTHENTIC'}** — P(fake) = {r['probability_fake']:.3f} "
            f"(threshold {r['threshold']:.2f}) · {r['latency_ms']:.0f} ms · id {r['id']}")
        a, b = st.columns(2)
        with a:
            st.subheader("Words that drove the decision")
            tk = pd.DataFrame(r["explanation"]["top_tokens"])
            if len(tk):
                st.bar_chart(tk.set_index("token")[["weight"]].iloc[::-1], horizontal=True)
                st.caption("Positive → pushes towards fake, negative → towards authentic.")
        with b:
            st.subheader("SHAP: meta-learner features")
            shap_chart(r["explanation"]["top_features"])
        st.caption(r["note"])

# ---------------- Transaction ----------------
with tab_txn:
    tx = pd.read_csv(MODEL_DIR / "sample_transactions.csv") if (MODEL_DIR / "sample_transactions.csv").exists() else None
    if tx is None:
        st.info("Train the fraud model first: python scripts/train.py fraud")
    else:
        b1, b2 = st.columns(2)
        if b1.button("Load random legitimate transaction"):
            st.session_state.tx = tx[tx.Class == 0].sample(1).iloc[0].to_dict()
        if b2.button("Load random fraudulent transaction"):
            st.session_state.tx = tx[tx.Class == 1].sample(1).iloc[0].to_dict()
        t = st.session_state.get("tx")
        if t:
            st.write(f"Amount **{t['Amount']:.2f}**, Time **{t['Time']:.0f}s**, true label: "
                     f"**{'fraud' if t['Class'] == 1 else 'legitimate'}**")
            with st.expander("All 30 input features"):
                st.dataframe(pd.DataFrame([t]).drop(columns="Class"), hide_index=True)
            if st.button("Score transaction", type="primary"):
                body = {k: float(v) for k, v in t.items() if k != "Class"}
                r = api("POST", "/predict/txn", json=body)
                flag = r["label"] == "flag_for_review"
                (st.error if flag else st.success)(
                    f"**{'FLAG FOR REVIEW' if flag else 'LEGITIMATE'}** — score {r['fraud_score']:.4f} "
                    f"(threshold {r['threshold']:.3f}) · {r['latency_ms']:.0f} ms · id {r['id']}")
                if flag:
                    st.subheader("Why it was flagged (SHAP)")
                    shap_chart(r["explanation"]["top_features"])
                st.caption(r["note"])

# ---------------- Live ----------------
with tab_live:
    st.write("Start the stream in a terminal: `python scripts/stream_simulator.py --rate 5`")
    auto = st.toggle("Auto-refresh every 2 s", value=False)
    rows = api("GET", "/history", params={"module": "txn", "limit": 300})
    if rows:
        df = pd.DataFrame(rows)
        flagged = df[df.label == "flag_for_review"]
        k = st.columns(4)
        k[0].metric("Transactions (last 300)", len(df)); k[1].metric("Flagged", len(flagged))
        if df.true_label.notna().any():
            caught = ((df.label == "flag_for_review") & (df.true_label == "fraud")).sum()
            k[2].metric("Frauds caught", f"{caught}/{(df.true_label == 'fraud').sum()}")
            k[3].metric("False alarms", int(((df.label == "flag_for_review") & (df.true_label == "legitimate")).sum()))
        st.line_chart(df.iloc[::-1].reset_index(drop=True)[["score"]], height=220)
        st.dataframe(flagged[["id", "created_at", "score", "true_label", "latency_ms"]], hide_index=True)
        pick = st.number_input("Explain prediction id", min_value=0, value=int(flagged.id.iloc[0]) if len(flagged) else 0)
        if pick and st.button("Show explanation"):
            shap_chart(api("GET", f"/explain/{int(pick)}")["explanation"].get("top_features"))
    else:
        st.info("No transactions yet.")
    if auto:
        time.sleep(2); st.rerun()

# ---------------- History ----------------
with tab_hist:
    mod = st.radio("Module", ["all", "news", "txn"], horizontal=True)
    rows = api("GET", "/history", params={"limit": 500} | ({} if mod == "all" else {"module": mod}))
    st.dataframe(pd.DataFrame(rows), hide_index=True)
    st.subheader("Summary"); st.dataframe(pd.DataFrame(api("GET", "/stats")), hide_index=True)

# ---------------- About ----------------
with tab_about:
    st.markdown("""
**HyCRED (fake news):** TF-IDF word + char model → out-of-fold probability, plus source/context metadata and
train-only speaker credit history → XGBoost meta-learner. Optional RoBERTa embeddings (`--transformer`).

**HACS (fraud):** Isolation Forest score + autoencoder reconstruction error → cost-sensitive XGBoost,
soft-voted with Random Forest; threshold tuned on validation F1.

**Explanations:** token contributions (text) and TreeSHAP (both modules).
""")
    st.subheader("Held-out test metrics")
    st.json(api("GET", "/metrics"))
