"""
feature_extractor.py
Phase 2 — Multi-Signal Feature Engineering for FakeReview Sentinel.

Extracts 3 layers of features:
  Layer 1 — Textual / NLP features
  Layer 2 — Reviewer Behavioural features
  Layer 3 — Product / Metadata features
"""
import logging
import re
import warnings
from typing import Optional

import nltk
import numpy as np
import pandas as pd
import textstat
from nltk import pos_tag, word_tokenize
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

warnings.filterwarnings("ignore")
logger = logging.getLogger(__name__)

# NLTK downloads
for _pkg in ["punkt", "averaged_perceptron_tagger", "stopwords"]:
    try:
        nltk.data.find(_pkg)
    except LookupError:
        nltk.download(_pkg, quiet=True)

_VADER = SentimentIntensityAnalyzer()

# Category mapping for ordinal encoding
CATEGORY_MAP = {
    "Electronics": 0,
    "Books": 1,
    "Clothing": 2,
    "Home & Kitchen": 3,
    "Sports": 4,
    "Other": 5,
}
PRICE_TIER_MAP = {"budget": 0, "mid": 1, "premium": 2}


class FeatureExtractor:
    """
    Transforms raw review DataFrames into a numeric feature matrix.

    Usage
    -----
    extractor = FeatureExtractor()
    extractor.fit(train_df)          # compute corpus-level stats
    X_train = extractor.transform(train_df)
    X_test  = extractor.transform(test_df)

    # Single-review prediction (API usage):
    features = extractor.transform_single(review_text, metadata_dict)
    """

    def __init__(self):
        self._corpus_avg_len: float = 0.0
        self._is_fitted: bool = False

    # --- Fit ---

    def fit(self, df: pd.DataFrame) -> "FeatureExtractor":
        """Compute corpus-level statistics needed for relative features."""
        lengths = df["review_text"].fillna("").apply(lambda t: len(t.split()))
        self._corpus_avg_len = float(lengths.mean())
        self._is_fitted = True
        logger.info(f"FeatureExtractor fitted. Corpus avg length: {self._corpus_avg_len:.1f} words")
        return self

    # --- Transform ---

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Returns a numeric feature DataFrame (one row per review).
        Column names are preserved for SHAP interpretability.
        """
        if not self._is_fitted:
            logger.warning("FeatureExtractor not fitted — using default corpus avg length = 50.")
            self._corpus_avg_len = 50.0

        records = []
        for _, row in df.iterrows():
            records.append(self._extract_row(row))

        feature_df = pd.DataFrame(records)
        logger.info(f"Extracted {feature_df.shape[1]} features for {len(feature_df):,} reviews.")
        return feature_df

    def transform_single(self, review_text: str, metadata: dict) -> pd.DataFrame:
        """
        Extract features for a single review (used by the Flask API).

        Parameters
        ----------
        review_text : str
            Raw review text.
        metadata : dict
            Keys: verified_purchase, reviewer_review_count, account_age_days,
                  days_since_purchase, burst_score, avg_rating_given,
                  helpful_votes, total_votes, helpfulness_ratio, has_media,
                  category, price, price_tier, rating, product_avg_rating,
                  rating_deviation
        """
        if not self._is_fitted:
            self._corpus_avg_len = 50.0

        row = pd.Series({
            "review_text": review_text,
            **{k: metadata.get(k, 0) for k in [
                "verified_purchase", "reviewer_review_count", "account_age_days",
                "days_since_purchase", "burst_score", "avg_rating_given",
                "helpful_votes", "total_votes", "helpfulness_ratio", "has_media",
                "category", "price", "price_tier", "rating",
                "product_avg_rating", "rating_deviation",
            ]},
        })
        return pd.DataFrame([self._extract_row(row)])

    # --- Core feature builder ---

    def _extract_row(self, row: pd.Series) -> dict:
        text = str(row.get("review_text", ""))
        feats = {}

        # --- Layer 1: Textual / NLP ---
        feats.update(self._text_features(text))

        # --- Layer 2: Behavioural ---
        feats["verified_purchase"]      = int(row.get("verified_purchase", 0))
        feats["reviewer_review_count"]  = int(row.get("reviewer_review_count", 1))
        feats["account_age_days"]       = int(row.get("account_age_days", 0))
        feats["days_since_purchase"]    = int(row.get("days_since_purchase", 0))
        feats["burst_score"]            = float(row.get("burst_score", 0))
        feats["avg_rating_given"]       = float(row.get("avg_rating_given", 3.0))

        # --- Layer 3: Metadata ---
        feats["helpful_votes"]      = int(row.get("helpful_votes", 0))
        feats["total_votes"]        = int(row.get("total_votes", 0))
        feats["helpfulness_ratio"]  = float(row.get("helpfulness_ratio", 0.0))
        feats["has_media"]          = int(row.get("has_media", 0))
        feats["category_encoded"]   = CATEGORY_MAP.get(str(row.get("category", "Other")), 5)
        feats["price"]              = float(row.get("price", 0.0))
        feats["price_tier_encoded"] = PRICE_TIER_MAP.get(str(row.get("price_tier", "mid")), 1)
        feats["rating"]             = int(row.get("rating", 3))
        feats["product_avg_rating"] = float(row.get("product_avg_rating", 3.0))
        feats["rating_deviation"]   = float(row.get("rating_deviation", 0.0))

        return feats

    # --- Layer 1 helpers ---

    def _text_features(self, text: str) -> dict:
        words = text.split() if text else []
        word_count = len(words)
        char_count = len(text)

        feats = {}

        # Basic length
        feats["review_word_count"]      = word_count
        feats["review_char_count"]      = char_count
        feats["avg_word_length"]        = (
            np.mean([len(w) for w in words]) if words else 0.0
        )
        feats["length_deviation"]       = abs(word_count - self._corpus_avg_len)

        # Sentiment (VADER)
        vader_scores = _VADER.polarity_scores(text)
        feats["sentiment_compound"]  = vader_scores["compound"]
        feats["sentiment_positive"]  = vader_scores["pos"]
        feats["sentiment_negative"]  = vader_scores["neg"]
        feats["sentiment_neutral"]   = vader_scores["neu"]

        # Readability
        feats["flesch_reading_ease"]    = textstat.flesch_reading_ease(text) if text else 0.0
        feats["flesch_kincaid_grade"]   = textstat.flesch_kincaid_grade(text) if text else 0.0
        feats["gunning_fog"]            = textstat.gunning_fog(text) if text else 0.0

        # Keyword overuse (product name repetition proxy)
        feats["keyword_overuse_ratio"]  = self._keyword_overuse(words)

        # Exclamation & capitalisation abuse
        feats["exclamation_count"]      = text.count("!")
        feats["question_count"]         = text.count("?")
        feats["caps_ratio"]             = (
            sum(1 for c in text if c.isupper()) / max(char_count, 1)
        )

        # POS distribution
        pos_feats = self._pos_features(text, words)
        feats.update(pos_feats)

        # Repetition score (fraction of unique words)
        feats["unique_word_ratio"]      = (
            len(set(w.lower() for w in words)) / max(word_count, 1)
        )

        return feats

    def _keyword_overuse(self, words: list[str], top_n: int = 3) -> float:
        """
        Ratio of the top-N most frequent words to total words.
        A genuine review has varied vocabulary; fake ones repeat keywords.
        """
        if not words:
            return 0.0
        freq: dict[str, int] = {}
        for w in words:
            freq[w.lower()] = freq.get(w.lower(), 0) + 1
        top_counts = sorted(freq.values(), reverse=True)[:top_n]
        return sum(top_counts) / max(len(words), 1)

    def _pos_features(self, text: str, words: list[str]) -> dict:
        """Return POS-tag distribution features."""
        if not words or not text:
            return {
                "pos_adj_ratio": 0.0,
                "pos_noun_ratio": 0.0,
                "pos_verb_ratio": 0.0,
                "pos_adv_ratio": 0.0,
            }
        try:
            tags = pos_tag(word_tokenize(text[:500]))   # cap for speed
            total = max(len(tags), 1)
            adj   = sum(1 for _, t in tags if t.startswith("JJ"))
            noun  = sum(1 for _, t in tags if t.startswith("NN"))
            verb  = sum(1 for _, t in tags if t.startswith("VB"))
            adv   = sum(1 for _, t in tags if t.startswith("RB"))
            return {
                "pos_adj_ratio":  adj  / total,
                "pos_noun_ratio": noun / total,
                "pos_verb_ratio": verb / total,
                "pos_adv_ratio":  adv  / total,
            }
        except Exception:
            return {
                "pos_adj_ratio": 0.0,
                "pos_noun_ratio": 0.0,
                "pos_verb_ratio": 0.0,
                "pos_adv_ratio": 0.0,
            }

    # --- Feature names ---

    @property
    def feature_names(self) -> list[str]:
        """
        Returns ordered list of feature names matching transform() output columns.
        Useful for SHAP plots and serialisation.
        """
        dummy = pd.DataFrame([{
            "review_text": "sample review text here",
            "verified_purchase": 1, "reviewer_review_count": 10,
            "account_age_days": 200, "days_since_purchase": 5,
            "burst_score": 1.0, "avg_rating_given": 4.0,
            "helpful_votes": 2, "total_votes": 5,
            "helpfulness_ratio": 0.4, "has_media": 0,
            "category": "Electronics", "price": 99.0,
            "price_tier": "mid", "rating": 4,
            "product_avg_rating": 3.8, "rating_deviation": 0.2,
        }])
        self._corpus_avg_len = self._corpus_avg_len or 50.0
        self._is_fitted = True
        return list(self.transform(dummy).columns)


# --- CLI demo ---
if __name__ == "__main__":
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

    from src.ingestion.data_loader import DataLoader

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    loader = DataLoader("data/sample_dataset.csv")
    df = loader.load(nrows=1000)

    extractor = FeatureExtractor()
    extractor.fit(df)
    features = extractor.transform(df)

    print(f"\nFeature matrix shape: {features.shape}")
    print(f"Feature names ({len(features.columns)}):")
    for i, col in enumerate(features.columns, 1):
        print(f"  {i:2d}. {col}")
    print("\nSample row:")
    print(features.head(1).T)
