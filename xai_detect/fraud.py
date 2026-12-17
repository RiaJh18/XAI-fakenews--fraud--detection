"""HACS – Hybrid Anomaly-augmented Cost-Sensitive fraud detector.

Isolation Forest score + autoencoder reconstruction error are added as features to a
cost-sensitive XGBoost model, which is soft-voted with a Random Forest. The threshold
that maximises F1 on the validation split is used for decisions. Explanations: TreeSHAP
values of the XGBoost component.
"""
from __future__ import annotations

import warnings

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.exceptions import ConvergenceWarning
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.metrics import precision_recall_curve
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

from .config import FRAUD_FEATURES, SEED


def engineer(df: pd.DataFrame) -> np.ndarray:
    missing = [c for c in FRAUD_FEATURES if c not in df]
    if missing:
        raise ValueError(f"missing transaction fields: {missing}")
    X = df[[f"V{i}" for i in range(1, 29)]].astype(float).copy()
    X["LogAmount"] = np.log1p(df.Amount.astype(float).clip(lower=0))
    X["Hour"] = (df.Time.astype(float) % 86400) / 3600.0
    return X.values


BASE_NAMES = [f"V{i}" for i in range(1, 29)] + ["LogAmount", "Hour"]


class HACS:
    def __init__(self, fast: bool = False):
        self.fast = fast
        self.feature_names = BASE_NAMES + ["IF_anomaly_score", "AE_log_recon_error"]

    def _augment(self, Xs):
        a = -self.iso.score_samples(Xs)
        e = ((self.ae.predict(Xs) - Xs) ** 2).mean(1)
        return np.column_stack([Xs, a, np.log1p(e)])

    def fit(self, train: pd.DataFrame, valid: pd.DataFrame):
        ytr, yva = train.Class.values, valid.Class.values
        self.scaler = StandardScaler().fit(engineer(train))
        Xtr, Xva = self.scaler.transform(engineer(train)), self.scaler.transform(engineer(valid))
        rng = np.random.RandomState(SEED)
        self.iso = IsolationForest(n_estimators=100 if self.fast else 200, contamination=float(ytr.mean()),
                                   random_state=SEED, n_jobs=-1).fit(Xtr)
        legit = Xtr[ytr == 0]
        legit = legit[rng.choice(len(legit), min(len(legit), 60000), replace=False)]
        self.ae = MLPRegressor(hidden_layer_sizes=(20, 8, 20), max_iter=15 if self.fast else 40,
                               early_stopping=True, random_state=SEED)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            self.ae.fit(legit, legit)
        Atr, Ava = self._augment(Xtr), self._augment(Xva)
        spw = float(np.sqrt((ytr == 0).sum() / max((ytr == 1).sum(), 1)))
        self.xgb = xgb.XGBClassifier(n_estimators=150 if self.fast else 600, max_depth=6, learning_rate=.05,
                                     subsample=.9, colsample_bytree=.8, scale_pos_weight=spw,
                                     eval_metric="aucpr", early_stopping_rounds=50, n_jobs=-1, random_state=SEED)
        self.xgb.fit(Atr, ytr, eval_set=[(Ava, yva)], verbose=False)
        self.rf = RandomForestClassifier(n_estimators=50 if self.fast else 200, n_jobs=-1, random_state=SEED).fit(Xtr, ytr)
        pv = self._score(Xva, Ava)
        pr, rc, th = precision_recall_curve(yva, pv)
        f = 2 * pr * rc / (pr + rc + 1e-12)
        self.threshold = float(th[np.argmax(f[:-1])])
        # single-item real-time scoring is faster without thread start-up overhead
        self.rf.n_jobs = self.iso.n_jobs = 1
        self.xgb.set_params(n_jobs=1)
        return self

    def _score(self, Xs, As):
        return (self.xgb.predict_proba(As)[:, 1] + self.rf.predict_proba(Xs)[:, 1]) / 2

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        Xs = self.scaler.transform(engineer(df))
        return self._score(Xs, self._augment(Xs))

    def explain(self, item: dict, k: int = 8) -> dict:
        import shap
        Xs = self.scaler.transform(engineer(pd.DataFrame([item])))
        A = self._augment(Xs)
        sv = shap.TreeExplainer(self.xgb).shap_values(A)[0]
        idx = np.argsort(-np.abs(sv))[:k]
        return {"top_features": [{"feature": self.feature_names[i], "scaled_value": round(float(A[0, i]), 4),
                                  "shap": round(float(sv[i]), 4),
                                  "pushes": "fraud" if sv[i] > 0 else "legitimate"} for i in idx]}
