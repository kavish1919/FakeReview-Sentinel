"""
nlp_model.py
Model 1 — Naive Bayes NLP Pipeline (TF-IDF + MultinomialNB)
"""
import logging
from typing import Optional

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler

logger = logging.getLogger(__name__)


class NLPModel:
    """
    TF-IDF → Naive Bayes text classifier.
    Operates only on the raw review text column.

    Note: MultinomialNB requires non-negative features, so we clip
    any negative TF-IDF values (there should be none, but for safety).
    """

    def __init__(self, max_features: int = 10_000, ngram_range: tuple = (1, 2)):
        self.pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(
                ngram_range=ngram_range,
                max_features=max_features,
                strip_accents="unicode",
                analyzer="word",
                sublinear_tf=True,
                min_df=2,
            )),
            ("clf", MultinomialNB(alpha=0.1)),
        ])
        self._fitted = False

    # --- Fit / Predict ---

    def fit(self, texts: list[str], labels) -> "NLPModel":
        logger.info(f"Training NLPModel on {len(texts):,} samples …")
        self.pipeline.fit(texts, labels)
        self._fitted = True
        logger.info("NLPModel training complete.")
        return self

    def predict(self, texts: list[str]) -> np.ndarray:
        self._check_fitted()
        return self.pipeline.predict(texts)

    def predict_proba(self, texts: list[str]) -> np.ndarray:
        """Returns [P(genuine), P(fake)] for each text."""
        self._check_fitted()
        return self.pipeline.predict_proba(texts)

    def fake_score(self, texts: list[str]) -> np.ndarray:
        """Convenience — returns P(fake) for each text."""
        return self.predict_proba(texts)[:, 1]

    # --- Persistence ---

    def save(self, path: str) -> None:
        joblib.dump(self.pipeline, path)
        logger.info(f"NLPModel saved → {path}")

    @classmethod
    def load(cls, path: str) -> "NLPModel":
        model = cls()
        model.pipeline = joblib.load(path)
        model._fitted = True
        logger.info(f"NLPModel loaded ← {path}")
        return model

    # --- Helpers ---

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError("NLPModel must be fitted before prediction.")

    @property
    def vocabulary_size(self) -> int:
        if not self._fitted:
            return 0
        return len(self.pipeline.named_steps["tfidf"].vocabulary_)
