# Integrated XAI Framework — Fake News & Financial Fraud Detection

Real-time implementation of the M.Tech work by **Riya Jhadbade**:

- **HyCRED** for fake news. It stacks a TF-IDF text model with source/context metadata and *train-only* speaker credit history, using an XGBoost meta-learner. RoBERTa embeddings are optional.
- **HACS** for card fraud. It feeds Isolation Forest and autoencoder anomaly scores into a cost-sensitive XGBoost, soft-votes it with a Random Forest, and uses a validation-tuned threshold.
- **Explainable AI**: every decision comes with its reasons (token contributions + TreeSHAP).
- **FastAPI** service, **SQLite/PostgreSQL** prediction log, **Streamlit** dashboard, and a **live transaction stream simulator**.

```
 news / txn ──► FastAPI (/predict/news, /predict/txn) ──► HyCRED | HACS ──► SHAP explanation
                        │                                                     │
                        └──────────► SQLite / PostgreSQL audit log ◄──────────┘
                                             │
                           Streamlit dashboard (check, live monitor, history)
```

## Results on held-out test data (CPU, default settings)

| Module | Dataset | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---|---|---|---|---|---|
| HyCRED (no transformer) | LIAR test (1,283) | 0.655 | 0.617 | 0.536 | 0.574 | 0.712 | 0.658 |
| HACS | Credit-card test (42,722; 74 frauds) | 0.9996 | 0.952 | 0.811 | 0.876 | 0.966 | 0.834 |

HACS caught 60 of 74 test frauds, with 3 false alarms among 42,648 legitimate transactions.

Speed: about 30 ms per legitimate transaction and about 140 ms per flagged transaction (the flagged time includes the SHAP explanation). Measured on a 2-core CPU.

Your exact numbers will vary slightly by machine and library version.

---

## Option 1 — Run in GitHub Codespaces (no installation)

1. Push this folder to a GitHub repository (see the end of this file).
2. On the repository page: **Code ▸ Codespaces ▸ Create codespace on main**. Dependencies install automatically.
3. In the Codespace terminal:
   ```bash
   ./run_all.sh
   ```
   This downloads the data, trains both models (~4 min), and starts the API (port 8000) and the dashboard (port 8501). The dashboard opens in a browser tab.
4. To start the **real-time stream**, open a second terminal:
   ```bash
   python scripts/stream_simulator.py --rate 5 --n 500
   ```
   Then open the dashboard's **📡 Live monitor** tab and switch on auto-refresh.

## Option 2 — Run on your laptop

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python scripts/download_data.py      # LIAR + credit-card data into ./data
python scripts/train.py all          # trains and saves models into ./models
uvicorn xai_detect.api:app --reload  # API → http://localhost:8000/docs
streamlit run dashboard/app.py       # in a 2nd terminal → http://localhost:8501
python scripts/stream_simulator.py   # in a 3rd terminal (live stream)
```

If the credit-card mirror is unavailable, download `creditcard.csv` from
[Kaggle](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) and put it in `data/`.

## Option 3 — Docker (with PostgreSQL)

Train the models first (Option 2, up to the `train.py` step). Then:

```bash
docker compose up --build
```

- API: http://localhost:8000/docs
- Dashboard: http://localhost:8501

## GitHub Actions

- Every push runs **`pytest`**. The tests train tiny models on synthetic data, so they need no downloads.
- **Actions ▸ CI ▸ Run workflow** does the full job: it downloads the data, trains both models and uploads them as a downloadable `trained-models` artifact.

## API reference

| Method | Endpoint | Body / params | Returns |
|---|---|---|---|
| GET | `/health` | – | status, which models are loaded |
| POST | `/predict/news` | `text` (required), optional `speaker, party, state, job, context, subject` | label, P(fake), threshold, top tokens, SHAP features |
| POST | `/predict/txn` | `Time, Amount, V1…V28` | `legitimate` / `flag_for_review`, score, SHAP features |
| GET | `/explain/{id}` | – | stored input + explanation |
| GET | `/history?module=txn&limit=100` | – | recent predictions |
| GET | `/stats` | – | counts and average latency |
| GET | `/metrics` | – | test metrics saved at training time |

Example:

```bash
curl -X POST localhost:8000/predict/news -H "content-type: application/json" \
  -d '{"text":"Says the unemployment rate has doubled in five years.","speaker":"rick-perry","party":"republican"}'
```

## Optional: RoBERTa transformer features

```bash
pip install -r requirements-transformer.txt
python scripts/train.py news --transformer
```

This adds mean-pooled `roberta-base` embeddings as another stacked view. It is slower; a GPU is recommended.

The thesis also fine-tunes the top 4 RoBERTa layers and late-fuses that model with the stack. That fine-tuned model reaches 0.670 accuracy and 0.724 ROC-AUC on LIAR. The service here uses the lighter stack, so that it runs in real time on a CPU.

## Project structure

```
xai_detect/        config.py · news.py (HyCRED) · fraud.py (HACS) · db.py · api.py (FastAPI)
dashboard/app.py   Streamlit dashboard
scripts/           download_data.py · train.py · stream_simulator.py
tests/             end-to-end API tests (synthetic data)
.github/workflows  CI (tests + manual training job)
.devcontainer/     GitHub Codespaces setup
Dockerfile, docker-compose.yml, run_all.sh
```

## Important design notes

- **No label leakage.** LIAR's bundled credit-history columns contain the speaker's verdicts *including the test statements*, so they are not used. Speaker history is recomputed from training labels only, with out-of-fold counts for the training rows.
- **No test-set tuning.** All scalers, vocabularies, early stopping and thresholds are fitted on the training or validation splits only.
- **Human in the loop.** Outputs are *"potentially fake"* or *"flag for review"*. They are not verdicts.
- **Autoencoder.** HACS uses scikit-learn's `MLPRegressor` (30-20-8-20-30) as the autoencoder, so the service needs no PyTorch.

## Pushing to GitHub

```bash
git init && git add . && git commit -m "XAI fake news & fraud detection – real-time implementation"
git branch -M main
git remote add origin https://github.com/<your-username>/xai-fakenews-fraud-detection.git
git push -u origin main
```

`data/` and `models/` are git-ignored, because they are large. Use `run_all.sh` or the Actions training job to regenerate them.

## Datasets

- LIAR — W. Y. Wang, ACL 2017.
- Credit Card Fraud Detection — ULB Machine Learning Group & Worldline (A. Dal Pozzolo et al., IEEE TNNLS 2018).

Both are used for research purposes only.
