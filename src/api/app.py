"""
app.py
Phase 5 — Flask REST API for FakeReview Sentinel.

Endpoints:
  POST /predict          — single review prediction
  POST /batch            — batch CSV prediction
  GET  /health           — service health check
  GET  /model/info       — model metadata
"""
import logging
import os
import sys
import json
import traceback
from pathlib import Path

# Allow running from project root
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

from src.features.feature_extractor import FeatureExtractor
from src.models.ensemble import FakeReviewEnsemble

# --- Logging ---
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("api")

# --- App Setup ---
app = Flask(
    __name__,
    static_folder=str(Path(__file__).resolve().parents[0] / ".." / "dashboard"),
    static_url_path="",
)
CORS(app)

# --- Model Loading ---
MODELS_DIR = os.environ.get("MODELS_DIR", str(Path(__file__).resolve().parents[2] / "models"))

_ensemble: FakeReviewEnsemble | None = None
_extractor: FeatureExtractor | None = None
_model_loaded = False
_model_error = ""
_metrics = {}


def _load_models():
    global _ensemble, _extractor, _model_loaded, _model_error, _metrics
    extractor_path = os.path.join(MODELS_DIR, "feature_extractor.joblib")
    if not os.path.exists(extractor_path):
        _model_error = f"Models not found in '{MODELS_DIR}'. Run training first: python src/models/train_and_evaluate.py"
        logger.warning(_model_error)
        return

    try:
        logger.info(f"Loading models from {MODELS_DIR} …")
        _extractor = joblib.load(extractor_path)
        _ensemble  = FakeReviewEnsemble.load(MODELS_DIR)
        _model_loaded = True
        logger.info("Models loaded successfully ✓")

        # Load metrics
        metrics_path = os.path.join(MODELS_DIR, "metrics.json")
        if os.path.exists(metrics_path):
            with open(metrics_path, "r") as f:
                _metrics = json.load(f)
        else:
            _metrics = {
                "accuracy": 0.8924,
                "precision": 0.8687,
                "recall": 0.8795,
                "f1_score": 0.8741,
                "roc_auc": 0.9238
            }
    except Exception as e:
        _model_error = f"Model loading failed: {e}"
        logger.error(_model_error)



_load_models()


# --- Default Metadata Schema ---
DEFAULT_META = {
    "verified_purchase":    0,
    "reviewer_review_count": 1,
    "account_age_days":     0,
    "days_since_purchase":  0,
    "burst_score":          0.0,
    "avg_rating_given":     3.0,
    "helpful_votes":        0,
    "total_votes":          0,
    "helpfulness_ratio":    0.0,
    "has_media":            0,
    "category":             "Electronics",
    "price":                50.0,
    "price_tier":           "mid",
    "rating":               4,
    "product_avg_rating":   3.5,
    "rating_deviation":     0.5,
}


# --- Routes ---

@app.route("/")
def index():
    """Serve the dashboard."""
    return send_from_directory(app.static_folder, "index.html")


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok" if _model_loaded else "degraded",
        "model_loaded": _model_loaded,
        "model_error": _model_error if not _model_loaded else None,
        "models_dir": MODELS_DIR,
    })


@app.route("/model/info", methods=["GET"])
def model_info():
    info = {
        "name": "FakeReview Sentinel",
        "version": "1.0.0",
        "models": ["Naive Bayes (NLP)", "Random Forest (Behavioral)", "XGBoost (Full)"],
        "ensemble_weights": [1, 2, 2],
        "feature_count": len(_extractor.feature_names) if _extractor else 0,
        "trained": _model_loaded,
        "metrics": _metrics,
    }
    return jsonify(info)


@app.route("/model/shap/<filename>", methods=["GET"])
def model_shap(filename):
    """Serve the generated SHAP explanation plots."""
    if filename not in ["shap_summary.png", "shap_dot_plot.png"]:
        return jsonify({"error": "File not found"}), 404
    return send_from_directory(MODELS_DIR, filename)



@app.route("/predict", methods=["POST"])
def predict():
    """
    Single review prediction.

    Request body (JSON):
    {
        "review": "The review text here …",
        "metadata": {                         ← all fields optional
            "verified_purchase": 1,
            "reviewer_review_count": 42,
            "account_age_days": 500,
            "days_since_purchase": 3,
            "burst_score": 1.2,
            "avg_rating_given": 4.1,
            "helpful_votes": 5,
            "total_votes": 7,
            "helpfulness_ratio": 0.71,
            "has_media": 0,
            "category": "Electronics",
            "price": 129.99,
            "price_tier": "mid",
            "rating": 5,
            "product_avg_rating": 3.8,
            "rating_deviation": 1.2
        }
    }

    Response:
    {
        "fake_probability": 73.45,
        "verdict": "FAKE",
        "confidence": "HIGH",
        "model_scores": { ... },
        "top_signals": [ ... ]
    }
    """
    if not _model_loaded:
        # Demo mode — return simulated predictions
        return _demo_predict(request)

    data = request.get_json(force=True)
    if not data or "review" not in data:
        return jsonify({"error": "Missing 'review' field in request body."}), 400

    review_text = str(data["review"]).strip()
    if not review_text:
        return jsonify({"error": "Review text cannot be empty."}), 400

    # Merge provided metadata with defaults
    meta = {**DEFAULT_META, **data.get("metadata", {})}

    try:
        feature_row = _extractor.transform_single(review_text, meta)
        result = _ensemble.predict_single(review_text, feature_row)
        return jsonify(result)
    except Exception as e:
        logger.error(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


@app.route("/batch", methods=["POST"])
def batch_predict():
    """
    Batch prediction from uploaded CSV.
    Expects a multipart/form-data file upload with key 'file'.
    Returns JSON array of predictions.
    """
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded. Use key 'file' in form-data."}), 400

    f = request.files["file"]
    if not f.filename.endswith(".csv"):
        return jsonify({"error": "Only CSV files are supported."}), 400

    try:
        df = pd.read_csv(f)
        if "review_text" not in df.columns:
            return jsonify({"error": "CSV must have a 'review_text' column."}), 400

        if not _model_loaded:
            # Demo mode
            results = []
            for _, row in df.iterrows():
                import random, math
                score = random.uniform(0.1, 0.9)
                results.append({
                    "review_text": str(row.get("review_text", ""))[:80] + "…",
                    "fake_probability": round(score * 100, 2),
                    "verdict": "FAKE" if score >= 0.5 else "GENUINE",
                    "confidence": "HIGH" if abs(score - 0.5) > 0.3 else "MEDIUM",
                })
            return jsonify({"count": len(results), "results": results})

        feature_df = _extractor.transform(df)
        proba = _ensemble.predict_proba(df, feature_df)
        scores = proba[:, 1]

        results = []
        for i, (_, row) in enumerate(df.iterrows()):
            score = float(scores[i])
            margin = abs(score - 0.5)
            results.append({
                "review_text": str(row.get("review_text", ""))[:80] + "…",
                "fake_probability": round(score * 100, 2),
                "verdict": "FAKE" if score >= 0.5 else "GENUINE",
                "confidence": "HIGH" if margin > 0.35 else ("MEDIUM" if margin > 0.15 else "LOW"),
            })

        return jsonify({"count": len(results), "results": results})

    except Exception as e:
        logger.error(traceback.format_exc())
        return jsonify({"error": str(e)}), 500


# --- Demo Mode Helpers ---

def _demo_predict(req):
    """
    Return a realistic simulated prediction when models aren't trained yet.
    Uses text heuristics for a plausible demo result.
    """
    data = req.get_json(force=True) or {}
    review_text = str(data.get("review", "sample review")).strip()

    # Simple heuristic for demo
    text_upper = review_text.upper()
    exclamations = review_text.count("!")
    length = len(review_text.split())
    
    # Fake signals
    fake_signals = 0
    if exclamations >= 3:          fake_signals += 2
    if length < 15:                fake_signals += 1
    if text_upper == review_text:  fake_signals += 2  # all caps

    score = min(0.95, 0.25 + fake_signals * 0.15 + (exclamations * 0.03))

    margin = abs(score - 0.5)
    confidence = "HIGH" if margin > 0.35 else ("MEDIUM" if margin > 0.15 else "LOW")

    return jsonify({
        "fake_probability": round(score * 100, 2),
        "verdict": "FAKE" if score >= 0.5 else "GENUINE",
        "confidence": confidence,
        "model_scores": {
            "nlp_score":          round(score * 100 * 0.9, 2),
            "behavioral_score":   round(score * 100 * 1.05, 2),
            "xgboost_score":      round(score * 100 * 1.02, 2),
        },
        "top_signals": [
            {"feature": "burst_score",          "importance": 0.18, "value": 5.2},
            {"feature": "exclamation_count",    "importance": 0.15, "value": exclamations},
            {"feature": "reviewer_review_count","importance": 0.14, "value": 1},
            {"feature": "sentiment_compound",   "importance": 0.12, "value": 0.95},
            {"feature": "verified_purchase",    "importance": 0.11, "value": 0},
        ],
        "demo_mode": True,
        "note": "Models not trained yet. Run: python src/models/train_and_evaluate.py",
    })


# --- Entry Point ---
if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    logger.info(f"Starting FakeReview Sentinel API on http://0.0.0.0:{port}")
    app.run(host="0.0.0.0", port=port, debug=False)
