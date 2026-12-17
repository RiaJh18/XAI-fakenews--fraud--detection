"""HyCRED – Hybrid Credibility-aware Ensemble Detector for fake news.

Text views (TF-IDF word + char, optional RoBERTa embeddings) are turned into out-of-fold
probabilities, concatenated with source/context metadata and train-only speaker credit
history, and combined by an XGBoost meta-learner. The decision threshold is tuned on the
validation split. Explanations: per-token contributions of the linear text model and
TreeSHAP values of the meta-learner.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from .config import LIAR_COLUMNS, LIAR_FAKE, LIAR_LABELS, SEED

META_FIELDS = [("party", 10), ("state", 30), ("job", 40), ("context", 40), ("speaker", 100)]
INPUT_FIELDS = ["text", "speaker", "party", "state", "job", "context", "subject"]


def load_liar(path) -> pd.DataFrame:
    d = pd.read_csv(path, sep="\t", header=None, names=LIAR_COLUMNS, quoting=3)
    d = d.dropna(subset=["text", "label"]).fillna("none")
    d["y"] = d.label.isin(LIAR_FAKE).astype(int)
    return d.reset_index(drop=True)


def normalise_input(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for c in INPUT_FIELDS:
        if c not in df:
            df[c] = "none"
        df[c] = df[c].fillna("none").astype(str)
        if c != "text":
            df[c] = df[c].str.strip().str.lower().replace("", "none")
    return df


class TransformerEmbedder:
    """Mean-pooled RoBERTa embeddings (optional; needs `pip install -r requirements-transformer.txt`)."""

    def __init__(self, name: str = "roberta-base", max_len: int = 64):
        self.name, self.max_len, self._m = name, max_len, None

    def _load(self):
        if self._m is None:
            import torch
            from transformers import AutoModel, AutoTokenizer
            self._torch = torch
            self._tok = AutoTokenizer.from_pretrained(self.name)
            self._m = AutoModel.from_pretrained(self.name).eval()

    def __call__(self, texts, bs: int = 32) -> np.ndarray:
        self._load()
        out = []
        with self._torch.no_grad():
            for i in range(0, len(texts), bs):
                e = self._tok(list(texts[i:i + bs]), padding=True, truncation=True,
                              max_length=self.max_len, return_tensors="pt")
                h = self._m(**e).last_hidden_state
                m = e["attention_mask"].unsqueeze(-1).float()
                out.append(((h * m).sum(1) / m.sum(1)).numpy())
        return np.vstack(out)

    def __getstate__(self):  # never pickle the network itself
        return {"name": self.name, "max_len": self.max_len, "_m": None}


class HyCRED:
    def __init__(self, use_transformer: bool = False, fast: bool = False):
        self.use_transformer, self.fast = use_transformer, fast
        self.embedder = TransformerEmbedder() if use_transformer else None

    # ---------------- feature builders ----------------
    def _fit_meta(self, tr):
        self.meta_vocab = {c: sorted(tr[c].value_counts().index[:k]) for c, k in META_FIELDS}
        subj = pd.Series([s for x in tr.subject for s in x.split(",")]).value_counts()
        self.subjects = list(subj.index[:50])
        self.meta_names = [f"{c}={v}" for c, vs in self.meta_vocab.items() for v in vs] + \
                          [f"subject={s}" for s in self.subjects]

    def _meta(self, d) -> np.ndarray:
        cols = [(d[c].values == v).astype(float) for c, vs in self.meta_vocab.items() for v in vs]
        sl = d.subject.str.split(",")
        cols += [sl.apply(lambda z, s=s: float(s in z)).values for s in self.subjects]
        return np.column_stack(cols)

    @staticmethod
    def _credit_from(table: pd.DataFrame, speakers) -> np.ndarray:
        c = table.reindex(speakers).fillna(0).values.astype(float)
        tot = c.sum(1, keepdims=True)
        return np.column_stack([np.log1p(c), np.log1p(tot), c[:, :3].sum(1) / np.maximum(tot[:, 0], 1),
                                (c + 1) / (tot + 6)])

    credit_names = [f"log_n_{l}" for l in LIAR_LABELS] + ["log_n_total", "speaker_fake_ratio"] + \
                   [f"smoothed_{l}" for l in LIAR_LABELS]

    def _credit_table(self, d):
        return pd.crosstab(d.speaker, d.label).reindex(columns=LIAR_LABELS, fill_value=0)

    def _text(self, texts):
        return hstack([self.tf_word.transform(texts), self.tf_char.transform(texts)]).tocsr()

    # ---------------- training ----------------
    def fit(self, train: pd.DataFrame, valid: pd.DataFrame):
        tr, va = normalise_input(train), normalise_input(valid)
        ytr, yva = train.y.values, valid.y.values
        tr["label"], va["label"] = train.label.values, valid.label.values
        skf = StratifiedKFold(3 if self.fast else 5, shuffle=True, random_state=SEED)
        self.tf_word = TfidfVectorizer(ngram_range=(1, 2), min_df=2, sublinear_tf=True, max_features=50000)
        self.tf_char = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), min_df=3, sublinear_tf=True,
                                       max_features=80000)
        self.tf_word.fit(tr.text); self.tf_char.fit(tr.text)
        Wtr = self._text(tr.text)
        self.lr_text = LogisticRegression(C=2, max_iter=3000, class_weight="balanced")
        oof = [cross_val_predict(self.lr_text, Wtr, ytr, cv=skf, method="predict_proba")[:, 1]]
        self.lr_text.fit(Wtr, ytr)
        names = ["p_text_tfidf"]
        if self.use_transformer:
            Etr = self.embedder(tr.text.values)
            self.lr_emb = LogisticRegression(C=.5, max_iter=3000, class_weight="balanced")
            oof.append(cross_val_predict(self.lr_emb, Etr, ytr, cv=skf, method="predict_proba")[:, 1])
            self.lr_emb.fit(Etr, ytr)
            names.append("p_text_roberta")
        self._fit_meta(tr)
        # train-only credit history; out-of-fold for training rows (no statement sees its own label)
        Ctr = np.zeros((len(tr), len(self.credit_names)))
        for a, b in StratifiedKFold(5, shuffle=True, random_state=1).split(tr, ytr):
            Ctr[b] = self._credit_from(self._credit_table(tr.iloc[a]), tr.speaker.iloc[b])
        self.credit_table = self._credit_table(tr)
        self.feature_names = names + self.meta_names + self.credit_names
        Ztr = np.column_stack(oof + [self._meta(tr), Ctr])
        Zva = self._z(va)
        self.meta_model = xgb.XGBClassifier(
            n_estimators=200 if self.fast else 800, max_depth=4, learning_rate=.03, subsample=.9,
            colsample_bytree=.7, eval_metric="auc", early_stopping_rounds=60, n_jobs=-1, random_state=SEED)
        self.meta_model.fit(Ztr, ytr, eval_set=[(Zva, yva)], verbose=False)
        pv = self.meta_model.predict_proba(Zva)[:, 1]
        ts = np.linspace(.2, .8, 61)
        self.threshold = float(ts[np.argmax([f1_score(yva, (pv >= t).astype(int), average="macro") for t in ts])])
        return self

    # ---------------- inference ----------------
    def _z(self, d) -> np.ndarray:
        parts = [self.lr_text.predict_proba(self._text(d.text))[:, 1]]
        if self.use_transformer:
            parts.append(self.lr_emb.predict_proba(self.embedder(d.text.values))[:, 1])
        return np.column_stack(parts + [self._meta(d), self._credit_from(self.credit_table, d.speaker)])

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return self.meta_model.predict_proba(self._z(normalise_input(df)))[:, 1]

    def explain(self, item: dict, k: int = 8) -> dict:
        import shap
        d = normalise_input(pd.DataFrame([item]))
        z = self._z(d)
        sv = shap.TreeExplainer(self.meta_model).shap_values(z)[0]
        idx = np.argsort(-np.abs(sv))[:k]
        feats = [{"feature": self.feature_names[i], "value": round(float(z[0, i]), 4),
                  "shap": round(float(sv[i]), 4)} for i in idx if abs(sv[i]) > 1e-6]
        # exact token contributions of the word-level part of the linear text model
        x = self.tf_word.transform(d.text).tocoo()
        coef = self.lr_text.coef_[0][: len(self.tf_word.vocabulary_)]
        vocab = self.tf_word.get_feature_names_out()
        contrib = sorted(((vocab[j], float(v * coef[j])) for j, v in zip(x.col, x.data)), key=lambda t: -abs(t[1]))
        tokens = [{"token": t, "weight": round(w, 4), "pushes": "fake" if w > 0 else "authentic"} for t, w in contrib[:k]]
        return {"top_tokens": tokens, "top_features": feats}
