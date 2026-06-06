"""
behavioral_model.py
Model 2 — Random Forest Behavioral Classifier
"""
import logging

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

logger = logging.getLogger(__name__)

# Behavioral feature columns used by this model
BEHAVIORAL_FEATURES = [
    "verified_purchase",
    "reviewer_review_count",
    "account_age_days",
    "days_since_purchase",
    "burst_score",
    "avg_rating_given",
    "rating",
    "rating_deviation",
    "helpful_votes",
    "total_votes",
    "helpfulness_ratio",
    "has_media",
]


class BehavioralModel:
    """
    Random Forest classifier trained on reviewer behavioural and metadata features.
    Ignores raw text — complements the NLPModel.
    """

    def __init__(self, n_estimators: int = 200, max_depth: int = 10, random_state: int = 42):
        self.feature_cols = BEHAVIORAL_FEATURES
        self.pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("clf", RandomForestClassifier(
                n_estimators=n_estimators,
                max_depth=max_depth,
                class_weight="balanced",
                random_state=random_state,
                n_jobs=-1,
            )),
        ])
        self._fitted = False

    # --- Fit / Predict ---

    def fit(self, feature_df: pd.DataFrame, labels) -> "BehavioralModel":
        X = self._select(feature_df)
        logger.info(f"Training BehavioralModel on {len(X):,} samples × {X.shape[1]} features …")
        self.pipeline.fit(X, labels)
        self._fitted = True

        # Log feature importances
        rf = self.pipeline.named_steps["clf"]
        importances = sorted(
            zip(self.feature_cols, rf.feature_importances_),
            key=lambda x: x[1], reverse=True,
        )
        logger.info("Top-5 behavioral feature importances:")
        for name, imp in importances[:5]:
            logger.info(f"  {name}: {imp:.4f}")
        return self

    def predict(self, feature_df: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        return self.pipeline.predict(self._select(feature_df))

    def predict_proba(self, feature_df: pd.DataFrame) -> np.ndarray:
        self._check_fitted()
        return self.pipeline.predict_proba(self._select(feature_df))

    def fake_score(self, feature_df: pd.DataFrame) -> np.ndarray:
        return self.predict_proba(feature_df)[:, 1]

    # --- Persistence ---

    def save(self, path: str) -> None:
        joblib.dump((self.pipeline, self.feature_cols), path)
        logger.info(f"BehavioralModel saved → {path}")

    @classmethod
    def load(cls, path: str) -> "BehavioralModel":
        model = cls()
        model.pipeline, model.feature_cols = joblib.load(path)
        model._fitted = True
        logger.info(f"BehavioralModel loaded ← {path}")
        return model

    # --- Helpers ---

    def _select(self, df: pd.DataFrame) -> pd.DataFrame:
        available = [c for c in self.feature_cols if c in df.columns]
        missing = [c for c in self.feature_cols if c not in df.columns]
        if missing:
            logger.warning(f"Missing behavioral columns (filled with 0): {missing}")
            for c in missing:
                df = df.copy()
                df[c] = 0
        return df[self.feature_cols]

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError("BehavioralModel must be fitted before prediction.")
