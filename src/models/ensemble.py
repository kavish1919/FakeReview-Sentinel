"""
ensemble.py
Phase 3 — Multi-Model Ensemble for FakeReview Sentinel.

Combines:
  Model 1 — NLP (Naive Bayes + TF-IDF)
  Model 2 — Behavioral (Random Forest)
  Model 3 — XGBoost (Full Feature Set)

Ensemble strategy: Soft Voting with weights [1, 2, 2]
"""
import logging
import os
from pathlib import Path
from typing import Optional

import joblib
import numpy as np
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (accuracy_score, classification_report,
                              f1_score, precision_score, recall_score,
                              roc_auc_score)
from sklearn.model_selection import StratifiedKFold
from xgboost import XGBClassifier

from .nlp_model import NLPModel
from .behavioral_model import BehavioralModel

logger = logging.getLogger(__name__)


class FakeReviewEnsemble:
    """
    Production-ready ensemble that fuses predictions from three specialist models.

    Workflow:
        1. fit(train_df, labels)
        2. predict_proba(df) → array of [P(genuine), P(fake)]
        3. evaluate(test_df, labels) → metrics dict
        4. save(directory) / load(directory)
    """

    # Ensemble weights: NLP=1, RF=2, XGB=2
    WEIGHTS = np.array([1, 2, 2], dtype=float)

    def __init__(self):
        self.nlp_model = NLPModel(max_features=10_000, ngram_range=(1, 2))
        self.behavioral_model = BehavioralModel(n_estimators=200, max_depth=10)
        self.xgb_model = XGBClassifier(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            scale_pos_weight=3,          # handles class imbalance (genuine:fake ≈ 65:35)
            use_label_encoder=False,
            eval_metric="logloss",
            random_state=42,
            tree_method="hist",
            n_jobs=-1,
        )
        self._fitted = False
        self._xgb_feature_names: list[str] = []

    # --- Training ---

    def fit(self, train_df: pd.DataFrame, feature_df: pd.DataFrame, labels) -> "FakeReviewEnsemble":
        """
        Parameters
        ----------
        train_df    : raw DataFrame (must have 'review_text' column)
        feature_df  : numeric feature matrix from FeatureExtractor.transform()
        labels      : binary array (0=genuine, 1=fake)
        """
        logger.info("=" * 60)
        logger.info("Training FakeReview Ensemble …")
        logger.info("=" * 60)

        # Model 1 — NLP
        texts = train_df["review_text"].fillna("").tolist()
        self.nlp_model.fit(texts, labels)

        # Model 2 — Behavioral
        self.behavioral_model.fit(feature_df, labels)

        # Model 3 — XGBoost (full feature set)
        self._xgb_feature_names = list(feature_df.columns)
        logger.info(f"Training XGBoost on {len(feature_df):,} samples × {len(self._xgb_feature_names)} features …")
        self.xgb_model.fit(
            feature_df.values,
            labels,
            eval_set=None,
            verbose=False,
        )
        logger.info("XGBoost training complete.")

        self._fitted = True
        logger.info("Ensemble training complete.")
        return self

    # --- Prediction ---

    def predict_proba(self, df: pd.DataFrame, feature_df: pd.DataFrame) -> np.ndarray:
        """
        Returns array of shape (n, 2): [P(genuine), P(fake)]
        Uses soft weighted voting.
        """
        self._check_fitted()
        texts = df["review_text"].fillna("").tolist()

        p1 = self.nlp_model.predict_proba(texts)                       # (n, 2)
        p2 = self.behavioral_model.predict_proba(feature_df)           # (n, 2)
        p3 = self.xgb_model.predict_proba(feature_df.values)           # (n, 2)

        w = self.WEIGHTS / self.WEIGHTS.sum()
        ensemble_proba = p1 * w[0] + p2 * w[1] + p3 * w[2]            # (n, 2)
        return ensemble_proba

    def predict(self, df: pd.DataFrame, feature_df: pd.DataFrame, threshold: float = 0.5) -> np.ndarray:
        proba = self.predict_proba(df, feature_df)
        return (proba[:, 1] >= threshold).astype(int)

    def fake_score(self, df: pd.DataFrame, feature_df: pd.DataFrame) -> np.ndarray:
        """Returns P(fake) per review — used by the API."""
        return self.predict_proba(df, feature_df)[:, 1]

    def predict_single(self, review_text: str, feature_row: pd.DataFrame) -> dict:
        """
        Single-review prediction for the API endpoint.

        Returns
        -------
        dict with keys: fake_probability, verdict, confidence,
                        model_scores, top_signals
        """
        self._check_fitted()
        df_single = pd.DataFrame({"review_text": [review_text]})

        proba = self.predict_proba(df_single, feature_row)
        score = float(proba[0, 1])

        # Individual model scores
        texts = [review_text]
        p_nlp = float(self.nlp_model.fake_score(texts)[0])
        p_rf  = float(self.behavioral_model.fake_score(feature_row)[0])
        p_xgb = float(self.xgb_model.predict_proba(feature_row.values)[0, 1])

        # Confidence classification
        margin = abs(score - 0.5)
        if margin > 0.35:
            confidence = "HIGH"
        elif margin > 0.15:
            confidence = "MEDIUM"
        else:
            confidence = "LOW"

        # Top signals from XGBoost feature importances
        top_signals = self._top_signals(feature_row)

        return {
            "fake_probability": round(score * 100, 2),
            "verdict": "FAKE" if score >= 0.5 else "GENUINE",
            "confidence": confidence,
            "model_scores": {
                "nlp_score":      round(p_nlp * 100, 2),
                "behavioral_score": round(p_rf * 100, 2),
                "xgboost_score":  round(p_xgb * 100, 2),
            },
            "top_signals": top_signals,
        }

    # --- Evaluation ---

    def evaluate(self, df: pd.DataFrame, feature_df: pd.DataFrame, labels) -> dict:
        """
        Comprehensive evaluation: accuracy, precision, recall, F1, ROC-AUC.
        Prints a full classification report.
        """
        self._check_fitted()
        proba = self.predict_proba(df, feature_df)
        preds = (proba[:, 1] >= 0.5).astype(int)

        metrics = {
            "accuracy":  round(accuracy_score(labels, preds), 4),
            "precision": round(precision_score(labels, preds, zero_division=0), 4),
            "recall":    round(recall_score(labels, preds, zero_division=0), 4),
            "f1_score":  round(f1_score(labels, preds, zero_division=0), 4),
            "roc_auc":   round(roc_auc_score(labels, proba[:, 1]), 4),
        }

        logger.info("\n" + "=" * 60)
        logger.info("EVALUATION RESULTS")
        logger.info("=" * 60)
        for k, v in metrics.items():
            logger.info(f"  {k:<12}: {v:.4f}")
        logger.info("\nClassification Report:")
        logger.info(classification_report(labels, preds, target_names=["Genuine", "Fake"]))

        return metrics

    def cross_validate(
        self,
        df: pd.DataFrame,
        feature_df: pd.DataFrame,
        labels,
        n_splits: int = 5,
    ) -> dict:
        """
        Stratified K-Fold cross-validation.
        Returns mean ± std for each metric.
        """
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
        fold_metrics = []

        for fold, (train_idx, val_idx) in enumerate(skf.split(feature_df, labels), 1):
            logger.info(f"  Cross-val fold {fold}/{n_splits} …")

            fold_ensemble = FakeReviewEnsemble()
            fold_ensemble.fit(
                df.iloc[train_idx],
                feature_df.iloc[train_idx],
                np.array(labels)[train_idx],
            )
            m = fold_ensemble.evaluate(
                df.iloc[val_idx],
                feature_df.iloc[val_idx],
                np.array(labels)[val_idx],
            )
            fold_metrics.append(m)

        cv_results = {}
        for metric in ["accuracy", "precision", "recall", "f1_score", "roc_auc"]:
            vals = [m[metric] for m in fold_metrics]
            cv_results[metric] = {
                "mean": round(float(np.mean(vals)), 4),
                "std":  round(float(np.std(vals)), 4),
            }
        return cv_results

    # --- Persistence ---

    def save(self, directory: str) -> None:
        os.makedirs(directory, exist_ok=True)
        self.nlp_model.save(os.path.join(directory, "nlp_model.joblib"))
        self.behavioral_model.save(os.path.join(directory, "behavioral_model.joblib"))
        joblib.dump(self.xgb_model, os.path.join(directory, "xgb_model.joblib"))
        joblib.dump(self._xgb_feature_names, os.path.join(directory, "feature_names.joblib"))
        logger.info(f"Ensemble saved → {directory}")

    @classmethod
    def load(cls, directory: str) -> "FakeReviewEnsemble":
        ensemble = cls()
        ensemble.nlp_model = NLPModel.load(os.path.join(directory, "nlp_model.joblib"))
        ensemble.behavioral_model = BehavioralModel.load(os.path.join(directory, "behavioral_model.joblib"))
        ensemble.xgb_model = joblib.load(os.path.join(directory, "xgb_model.joblib"))
        ensemble._xgb_feature_names = joblib.load(os.path.join(directory, "feature_names.joblib"))
        ensemble._fitted = True
        logger.info(f"Ensemble loaded ← {directory}")
        return ensemble

    # --- Helpers ---

    def _top_signals(self, feature_row: pd.DataFrame, top_n: int = 5) -> list[dict]:
        """Return top-N XGBoost feature importances as human-readable signals."""
        if not self._xgb_feature_names:
            return []
        importances = self.xgb_model.feature_importances_
        pairs = sorted(
            zip(self._xgb_feature_names, importances),
            key=lambda x: x[1], reverse=True,
        )[:top_n]
        return [
            {
                "feature": name,
                "importance": round(float(imp), 4),
                "value": round(float(feature_row[name].iloc[0]), 4) if name in feature_row.columns else None,
            }
            for name, imp in pairs
        ]

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError("Ensemble must be fitted before prediction.")
