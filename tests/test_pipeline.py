"""
test_pipeline.py
Unit and Integration tests for FakeReview Sentinel.
"""
import os
import sys
import pytest
import pandas as pd
from pathlib import Path

# Setup paths for tests
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.preprocessing.text_cleaner import TextCleaner
from src.features.feature_extractor import FeatureExtractor
from src.models.ensemble import FakeReviewEnsemble


@pytest.fixture
def sample_reviews():
    return pd.DataFrame([
        {
            "review_text": "This product is AMAZING! Best purchase EVER! I love it!",
            "verified_purchase": 0,
            "reviewer_review_count": 1,
            "burst_score": 15.0,
            "is_fake": 1
        },
        {
            "review_text": "Decent quality for the price. The packaging was slightly damaged, but the item itself works fine.",
            "verified_purchase": 1,
            "reviewer_review_count": 45,
            "burst_score": 0.5,
            "is_fake": 0
        }
    ])


def test_text_cleaner():
    cleaner = TextCleaner()
    raw = "<b>AMAZING!</b> Buy at https://spam.com It's great."
    cleaned = cleaner.clean(raw)
    
    assert "<" not in cleaned
    assert "https" not in cleaned
    assert "amazing" in cleaned


def test_feature_extractor(sample_reviews):
    extractor = FeatureExtractor()
    extractor.fit(sample_reviews)
    features = extractor.transform(sample_reviews)
    
    assert "review_word_count" in features.columns
    assert "sentiment_compound" in features.columns
    assert len(features) == 2
    
    # Check single extraction
    single = extractor.transform_single("Great product!", {"verified_purchase": 1})
    assert len(single) == 1
    assert "verified_purchase" in single.columns


def test_ensemble_pipeline(sample_reviews):
    extractor = FeatureExtractor()
    extractor.fit(sample_reviews)
    X = extractor.transform(sample_reviews)
    y = sample_reviews["is_fake"].values
    
    ensemble = FakeReviewEnsemble()
    
    # We reduce parameters for quick testing
    ensemble.xgb_model.set_params(n_estimators=10)
    ensemble.behavioral_model.pipeline.named_steps["clf"].set_params(n_estimators=10)
    
    ensemble.fit(sample_reviews, X, y)
    
    preds = ensemble.predict(sample_reviews, X)
    assert len(preds) == 2
    
    proba = ensemble.predict_proba(sample_reviews, X)
    assert proba.shape == (2, 2)
    assert (proba.sum(axis=1) - 1.0 < 1e-5).all()
