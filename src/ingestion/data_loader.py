"""
data_loader.py
Data Ingestion Layer for FakeReview Sentinel.

Supports:
  - CSV file loading with schema validation
  - Simulated streaming (batch iteration) to mimic Kafka-style ingestion
"""
import logging
import os
from pathlib import Path
from typing import Generator, Optional

import pandas as pd

logger = logging.getLogger(__name__)

# Expected schema columns and types
REQUIRED_COLUMNS = [
    "review_id", "reviewer_id", "product_id", "review_text",
    "rating", "product_avg_rating", "rating_deviation",
    "verified_purchase", "reviewer_review_count", "account_age_days",
    "days_since_purchase", "burst_score", "avg_rating_given",
    "helpful_votes", "total_votes", "helpfulness_ratio",
    "has_media", "category", "price", "price_tier", "review_date",
]


class DataLoader:
    """
    Handles loading review data from CSV files or simulated streaming pipelines.
    """

    def __init__(self, data_path: str):
        self.data_path = Path(data_path)
        if not self.data_path.exists():
            raise FileNotFoundError(f"Dataset not found: {self.data_path}")
        logger.info(f"DataLoader initialized — source: {self.data_path}")

    # --- CSV Batch Load ---

    def load(self, nrows: Optional[int] = None) -> pd.DataFrame:
        """Load the full CSV into a DataFrame and validate schema."""
        logger.info(f"Loading data from {self.data_path} …")
        df = pd.read_csv(self.data_path, nrows=nrows)
        df = self._validate_schema(df)
        df = self._cast_types(df)
        logger.info(f"Loaded {len(df):,} rows, {len(df.columns)} columns.")
        return df

    def _validate_schema(self, df: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
        if missing:
            raise ValueError(f"Missing required columns: {missing}")
        extra = [c for c in df.columns if c not in REQUIRED_COLUMNS and c != "is_fake"]
        if extra:
            logger.warning(f"Extra columns found (ignored): {extra}")
        return df

    def _cast_types(self, df: pd.DataFrame) -> pd.DataFrame:
        int_cols = ["rating", "verified_purchase", "reviewer_review_count",
                    "account_age_days", "days_since_purchase", "helpful_votes",
                    "total_votes", "has_media"]
        float_cols = ["product_avg_rating", "rating_deviation", "burst_score",
                      "avg_rating_given", "helpfulness_ratio", "price"]

        for c in int_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0).astype(int)
        for c in float_cols:
            if c in df.columns:
                df[c] = pd.to_numeric(df[c], errors="coerce").fillna(0.0)

        if "review_date" in df.columns:
            df["review_date"] = pd.to_datetime(df["review_date"], errors="coerce")

        return df

    # --- Simulated Streaming (Kafka-style) ---

    def stream(self, batch_size: int = 500) -> Generator[pd.DataFrame, None, None]:
        """
        Yield successive batches to simulate a Kafka consumer pipeline.
        Each batch represents a micro-batch of incoming reviews.
        """
        df = self.load()
        total = len(df)
        logger.info(f"Streaming {total:,} reviews in batches of {batch_size} …")
        for start in range(0, total, batch_size):
            batch = df.iloc[start : start + batch_size].copy()
            logger.debug(f"  Yielding batch [{start}:{start+batch_size}]")
            yield batch

    # --- Train / Test Split ---

    def train_test_split(
        self, test_size: float = 0.2, random_state: int = 42
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Return stratified train / test DataFrames."""
        from sklearn.model_selection import train_test_split

        df = self.load()
        if "is_fake" not in df.columns:
            raise ValueError("Dataset must have an 'is_fake' label column for splitting.")

        train_df, test_df = train_test_split(
            df,
            test_size=test_size,
            stratify=df["is_fake"],
            random_state=random_state,
        )
        logger.info(
            f"Split → Train: {len(train_df):,} | Test: {len(test_df):,} | "
            f"Fake% (train): {train_df['is_fake'].mean()*100:.1f}%"
        )
        return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


# --- CLI Quick-check ---
if __name__ == "__main__":
    import sys

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")

    csv_path = sys.argv[1] if len(sys.argv) > 1 else "data/sample_dataset.csv"
    loader = DataLoader(csv_path)
    df = loader.load()
    print(df.head())
    print(f"\nShape: {df.shape}")
    if "is_fake" in df.columns:
        print(f"Fake rate: {df['is_fake'].mean()*100:.1f}%")
