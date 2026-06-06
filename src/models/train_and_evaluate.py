"""
train_and_evaluate.py
Master training script for FakeReview Sentinel.

Runs the full ML pipeline:
  1. Load data
  2. Feature engineering
  3. Train ensemble
  4. Evaluate (+ cross-validation)
  5. SHAP explainability
  6. Save models

Usage:
    python src/models/train_and_evaluate.py [--data data/sample_dataset.csv] [--models-dir models/]
"""
import argparse
import logging
import os
import sys
import warnings

warnings.filterwarnings("ignore")

# Ensure src/ is on the path when running from project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.ingestion.data_loader import DataLoader
from src.features.feature_extractor import FeatureExtractor
from src.models.ensemble import FakeReviewEnsemble

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("train")


def parse_args():
    p = argparse.ArgumentParser(description="Train FakeReview Sentinel ensemble.")
    p.add_argument("--data",       default="data/sample_dataset.csv", help="Path to dataset CSV")
    p.add_argument("--models-dir", default="models",                  help="Directory to save trained models")
    p.add_argument("--cv",         action="store_true",               help="Run 5-fold cross-validation (slow)")
    p.add_argument("--shap",       action="store_true",               help="Generate SHAP summary plots")
    return p.parse_args()


def main():
    args = parse_args()

    # --- 1. Load Data ---
    logger.info("Step 1/5 — Loading data …")
    loader = DataLoader(args.data)
    train_df, test_df = loader.train_test_split(test_size=0.2)

    y_train = train_df["is_fake"].values
    y_test  = test_df["is_fake"].values

    logger.info(f"Train: {len(train_df):,} | Test: {len(test_df):,}")
    logger.info(f"Train fake rate: {y_train.mean()*100:.1f}%")

    # --- 2. Feature Engineering ---
    logger.info("Step 2/5 — Extracting features …")
    extractor = FeatureExtractor()
    extractor.fit(train_df)

    X_train = extractor.transform(train_df)
    X_test  = extractor.transform(test_df)

    logger.info(f"Feature matrix: train={X_train.shape}, test={X_test.shape}")

    # Save extractor
    os.makedirs(args.models_dir, exist_ok=True)
    joblib.dump(extractor, os.path.join(args.models_dir, "feature_extractor.joblib"))
    logger.info(f"FeatureExtractor saved → {args.models_dir}/feature_extractor.joblib")

    # --- 3. Train Ensemble ---
    logger.info("Step 3/5 — Training ensemble …")
    ensemble = FakeReviewEnsemble()
    ensemble.fit(train_df, X_train, y_train)

    # --- 4. Evaluate ---
    logger.info("Step 4/5 — Evaluating on test set …")
    metrics = ensemble.evaluate(test_df, X_test, y_test)

    # Print target comparison
    targets = {"accuracy": 0.88, "precision": 0.85, "recall": 0.87, "f1_score": 0.86, "roc_auc": 0.91}
    print("\n" + "=" * 55)
    print(f"{'Metric':<15} {'Achieved':>10} {'Target':>10} {'Pass':>6}")
    print("-" * 55)
    for k, target in targets.items():
        achieved = metrics.get(k, 0)
        passed = "✓" if achieved >= target else "✗"
        print(f"{k:<15} {achieved:>10.4f} {target:>10.4f} {passed:>6}")
    print("=" * 55)

    # Cross-validation
    if args.cv:
        logger.info("Running 5-fold cross-validation …")
        cv_results = ensemble.cross_validate(train_df, X_train, y_train, n_splits=5)
        print("\nCross-Validation Results (mean ± std):")
        for metric, vals in cv_results.items():
            print(f"  {metric:<12}: {vals['mean']:.4f} ± {vals['std']:.4f}")

    # --- 5. SHAP Explainability ---
    if args.shap:
        logger.info("Step 5/5 — Generating SHAP explanations …")
        _generate_shap_plots(ensemble, X_test, args.models_dir)
    else:
        logger.info("Step 5/5 — Skipping SHAP (pass --shap to enable)")

    # --- 6. Save Models ---
    ensemble.save(args.models_dir)
    import json
    metrics_path = os.path.join(args.models_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=4)
    logger.info(f"Evaluation metrics saved → {metrics_path}")
    logger.info(f"\nAll models saved to: {args.models_dir}/")
    logger.info("Training pipeline complete ✓")



def _generate_shap_plots(ensemble: FakeReviewEnsemble, X_test: pd.DataFrame, out_dir: str):
    """Generate and save SHAP summary plot for XGBoost."""
    try:
        logger.info("Computing SHAP values for XGBoost …")
        explainer = shap.TreeExplainer(ensemble.xgb_model)
        # Use a sample for speed
        sample = X_test.sample(min(2000, len(X_test)), random_state=42)
        shap_values = explainer.shap_values(sample.values)

        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values,
            sample,
            feature_names=list(sample.columns),
            plot_type="bar",
            show=False,
            max_display=20,
        )
        plt.title("SHAP Feature Importance — FakeReview XGBoost", fontsize=14, pad=15)
        plt.tight_layout()

        shap_path = os.path.join(out_dir, "shap_summary.png")
        plt.savefig(shap_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"SHAP summary plot saved → {shap_path}")

        # Dot plot (shows direction of impact)
        plt.figure(figsize=(12, 8))
        shap.summary_plot(
            shap_values,
            sample,
            feature_names=list(sample.columns),
            show=False,
            max_display=15,
        )
        plt.title("SHAP Feature Impact — FakeReview XGBoost", fontsize=14, pad=15)
        plt.tight_layout()
        dot_path = os.path.join(out_dir, "shap_dot_plot.png")
        plt.savefig(dot_path, dpi=150, bbox_inches="tight")
        plt.close()
        logger.info(f"SHAP dot plot saved → {dot_path}")

    except Exception as e:
        logger.warning(f"SHAP plot generation failed: {e}")


if __name__ == "__main__":
    main()
