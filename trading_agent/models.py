from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

try:
    import xgboost as xgb
except Exception:  # pragma: no cover
    xgb = None

from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split


class SignalModel:
    def __init__(self, use_xgboost: bool = True):
        self.use_xgboost = use_xgboost and xgb is not None
        self.model = None
        self.feature_names = []

    def fit(self, X: pd.DataFrame, y: pd.Series):
        features = [c for c in X.columns if c != "timestamp"]
        self.feature_names = features
        X_f = X[features].fillna(0)
        y_f = y.fillna(0)

        if self.use_xgboost:
            self.model = xgb.XGBClassifier(
                n_estimators=150,
                max_depth=4,
                learning_rate=0.05,
                objective="binary:logistic",
                random_state=42,
            )
        else:
            self.model = LogisticRegression(max_iter=2000)

        self.model.fit(X_f, (y_f > 0).astype(int))
        return self.model

    def predict_proba(self, X: pd.DataFrame) -> float:
        if self.model is None:
            return 0.5

        X_f = X[self.feature_names].fillna(0)
        pred = self.model.predict_proba(X_f)[0]
        return float(pred[1] if len(pred) > 1 else pred[0])

    def predict_direction(self, X: pd.DataFrame) -> str:
        prob = self.predict_proba(X)
        return "buy" if prob >= 0.55 else "sell" if prob <= 0.45 else "hold"
