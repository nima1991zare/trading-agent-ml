from __future__ import annotations

from typing import Optional, List

import pandas as pd
import numpy as np

try:
    import xgboost as xgb
    from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
except ImportError:  # pragma: no cover
    xgb = None

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


class EnsembleSignalModel:
    """Ensemble ML model combining multiple strategies for robust signals.
    
    Combines:
    - XGBoost (gradient boosting)
    - Random Forest (bagging)
    - Logistic Regression (linear baseline)
    
    Uses voting to reduce overfitting and false signals.
    """

    def __init__(self, use_xgboost: bool = True, use_ensemble: bool = True):
        self.use_xgboost = use_xgboost and xgb is not None
        self.use_ensemble = use_ensemble
        self.models = {}
        self.scaler = StandardScaler()
        self.feature_names: List[str] = []
        self.feature_importance = {}

    def fit(self, X: pd.DataFrame, y: pd.Series):
        """Train ensemble models."""
        feature_columns = [
            col for col in X.columns
            if col not in {"timestamp", "target_next_return", "target_next_direction", "target_3h_return", "target_3h_direction"}
        ]
        self.feature_names = feature_columns
        X_clean = X[feature_columns].fillna(0).replace([np.inf, -np.inf], 0)
        y_clean = y.fillna(0)

        # Normalize features
        X_scaled = self.scaler.fit_transform(X_clean)
        X_scaled_df = pd.DataFrame(X_scaled, columns=feature_columns)

        # Train Logistic Regression (baseline)
        self.models["logistic"] = LogisticRegression(max_iter=2000, random_state=42)
        self.models["logistic"].fit(X_scaled_df, (y_clean > 0).astype(int))

        # Train Random Forest
        self.models["rf"] = RandomForestClassifier(
            n_estimators=100,
            max_depth=6,
            min_samples_split=10,
            random_state=42,
            n_jobs=-1,
        )
        self.models["rf"].fit(X_clean, (y_clean > 0).astype(int))
        self.feature_importance["rf"] = dict(
            zip(feature_columns, self.models["rf"].feature_importances_)
        )

        # Train XGBoost (if available)
        if self.use_xgboost:
            self.models["xgb"] = xgb.XGBClassifier(
                n_estimators=200,
                max_depth=4,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="binary:logistic",
                random_state=42,
                verbosity=0,
            )
            self.models["xgb"].fit(X_clean, (y_clean > 0).astype(int))
            self.feature_importance["xgb"] = dict(
                zip(feature_columns, self.models["xgb"].feature_importances_)
            )

        return self

    def predict_proba(self, X: pd.DataFrame) -> float:
        """Get probability of UP direction using ensemble voting.
        
        Returns average probability from all trained models.
        """
        if not self.models:
            return 0.5

        feature_columns = [col for col in self.feature_names if col in X.columns]
        if not feature_columns:
            return 0.5

        X_clean = X[feature_columns].fillna(0).replace([np.inf, -np.inf], 0)
        predictions = []

        # Logistic regression prediction
        X_scaled = self.scaler.transform(X_clean)
        X_scaled_df = pd.DataFrame(X_scaled, columns=feature_columns)
        lr_pred = self.models["logistic"].predict_proba(X_scaled_df)[0]
        predictions.append(float(lr_pred[1]) if len(lr_pred) > 1 else 0.5)

        # Random Forest prediction
        rf_pred = self.models["rf"].predict_proba(X_clean)[0]
        predictions.append(float(rf_pred[1]) if len(rf_pred) > 1 else 0.5)

        # XGBoost prediction (if available)
        if "xgb" in self.models:
            xgb_pred = self.models["xgb"].predict_proba(X_clean)[0]
            predictions.append(float(xgb_pred[1]) if len(xgb_pred) > 1 else 0.5)

        # Return average probability
        return np.mean(predictions)

    def predict_direction(self, X: pd.DataFrame) -> str:
        """Predict BUY, SELL, or HOLD.
        
        Uses conservative thresholds to reduce false signals.
        """
        prob = self.predict_proba(X)
        # Conservative thresholds
        if prob >= 0.60:  # Strong bullish (was 0.55)
            return "buy"
        elif prob <= 0.40:  # Strong bearish (was 0.45)
            return "sell"
        else:
            return "hold"

    def get_feature_importance(self) -> dict:
        """Get feature importance ranking."""
        if "xgb" in self.feature_importance:
            return self.feature_importance["xgb"]
        elif "rf" in self.feature_importance:
            return self.feature_importance["rf"]
        return {}

    def confidence_level(self, X: pd.DataFrame) -> float:
        """Get model confidence (how far from 0.5)."""
        prob = self.predict_proba(X)
        return abs(prob - 0.5) * 2  # Returns 0-1, where 1 is max confidence
