"""
generate_sample_dataset.py
Generates a realistic synthetic Amazon-style review dataset for FakeReview Sentinel.
Run this script once to produce data/sample_dataset.csv
"""
import random
import numpy as np
import pandas as pd
from datetime import datetime, timedelta

random.seed(42)
np.random.seed(42)

# ── Vocabulary pools ──────────────────────────────────────────────────────────
CATEGORIES = ["Electronics", "Books", "Clothing", "Home & Kitchen", "Sports"]

GENUINE_TEMPLATES = [
    "I bought this {product} about {days} days ago and it works perfectly. {positive}. Would recommend.",
    "Decent {product} for the price. {positive}. Some minor issues with {minor_issue} but nothing major.",
    "My {relation} got this {product} and loves it. {positive}. Shipping was fast too.",
    "Been using this {product} for {days} days. {positive}. The build quality is solid.",
    "Not bad. {positive}. The {minor_issue} could be better but overall good value.",
    "This {product} exceeded my expectations. {positive}. Packaging was great.",
    "Average {product}. Does the job. {positive}. Not sure about the long-term durability.",
    "Returned my old {product} and got this one. {positive}. Much better choice.",
]

FAKE_TEMPLATES = [
    "AMAZING {product}!!! Best {product} EVER! {positive}! {positive}! Buy this {product} NOW! {product} {product}!",
    "This {product} is the best {product} I have ever used in my life! {positive}! Absolutely love this {product}!",
    "WOW! Just WOW! This {product} is incredible! {positive}! {positive}! 5 stars is not enough for this {product}!",
    "Perfect {product}! {positive}! {positive}! Everyone should buy this {product}! Best purchase ever!",
    "I love this {product} so much! {positive}! {positive}! This {product} changed my life! Highly recommend!",
]

POSITIVES = [
    "The battery life is excellent", "Setup was easy", "Very comfortable to use",
    "Great sound quality", "Beautiful design", "Works as described",
    "Value for money", "Fast delivery", "Sturdy construction", "Easy to clean",
]
MINOR_ISSUES = ["packaging", "instructions", "cable length", "color accuracy", "charging speed"]
PRODUCTS = ["product", "item", "device", "gadget", "unit", "thing"]
RELATIONS = ["wife", "husband", "friend", "colleague", "parent", "sibling"]


def make_review_text(is_fake: bool) -> str:
    templates = FAKE_TEMPLATES if is_fake else GENUINE_TEMPLATES
    t = random.choice(templates)
    return t.format(
        product=random.choice(PRODUCTS),
        days=random.randint(3, 180),
        positive=random.choice(POSITIVES),
        minor_issue=random.choice(MINOR_ISSUES),
        relation=random.choice(RELATIONS),
    )


# ── Row generator ─────────────────────────────────────────────────────────────
def generate_row(review_id: int) -> dict:
    is_fake = random.random() < 0.35        # ~35 % fake

    # Dates
    account_created = datetime(2015, 1, 1) + timedelta(days=random.randint(0, 3000))
    if is_fake:
        review_date = account_created + timedelta(days=random.randint(0, 30))
    else:
        review_date = account_created + timedelta(days=random.randint(30, 2000))

    purchase_date = review_date - timedelta(days=random.randint(0 if is_fake else 1, 10))

    # Reviewer behaviour
    if is_fake:
        reviewer_review_count = random.randint(1, 5)
        avg_rating_given = round(random.uniform(4.5, 5.0), 1)
        burst_score = round(random.uniform(5, 20), 1)
        verified_purchase = random.random() < 0.25
    else:
        reviewer_review_count = random.randint(5, 300)
        avg_rating_given = round(random.uniform(3.0, 4.5), 1)
        burst_score = round(random.uniform(0, 3), 1)
        verified_purchase = random.random() < 0.80

    # Review content
    rating = random.randint(4, 5) if is_fake else random.randint(1, 5)
    product_avg_rating = round(random.uniform(3.0, 4.5), 1)
    rating_deviation = abs(rating - product_avg_rating)

    helpful_votes = random.randint(0, 2) if is_fake else random.randint(0, 50)
    total_votes = helpful_votes + random.randint(0, 10)
    helpfulness_ratio = helpful_votes / total_votes if total_votes > 0 else 0.0

    category = random.choice(CATEGORIES)
    price = round(random.uniform(5, 500), 2)
    price_tier = "budget" if price < 50 else ("mid" if price < 200 else "premium")

    review_text = make_review_text(is_fake)
    has_media = random.random() < (0.05 if is_fake else 0.20)

    # --- Introduce Realistic Noise ---
    # To prevent the model from getting 100% accuracy, we introduce a ~10% overlap
    # This simulates real-world noise where some genuine users act like bots,
    # and some bots act like genuine users.
    if random.random() < 0.12:
        is_fake = not is_fake

    return {
        "review_id": f"R{review_id:06d}",
        "reviewer_id": f"U{random.randint(1, 30000):06d}",
        "product_id": f"P{random.randint(1, 5000):05d}",
        "review_text": review_text,
        "rating": rating,
        "product_avg_rating": product_avg_rating,
        "rating_deviation": round(rating_deviation, 2),
        "verified_purchase": int(verified_purchase),
        "reviewer_review_count": reviewer_review_count,
        "account_age_days": (review_date - account_created).days,
        "days_since_purchase": (review_date - purchase_date).days,
        "burst_score": burst_score,
        "avg_rating_given": avg_rating_given,
        "helpful_votes": helpful_votes,
        "total_votes": total_votes,
        "helpfulness_ratio": round(helpfulness_ratio, 4),
        "has_media": int(has_media),
        "category": category,
        "price": price,
        "price_tier": price_tier,
        "review_date": review_date.strftime("%Y-%m-%d"),
        "is_fake": int(is_fake),
    }


# ── Main ──────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import os

    n_reviews = 50_000
    print(f"Generating {n_reviews:,} synthetic reviews …")
    rows = [generate_row(i) for i in range(1, n_reviews + 1)]
    df = pd.DataFrame(rows)

    out_path = os.path.join(os.path.dirname(__file__), "sample_dataset.csv")
    df.to_csv(out_path, index=False)

    n_fake = df["is_fake"].sum()
    print(f"Dataset saved → {out_path}")
    print(f"  Total reviews : {len(df):,}")
    print(f"  Fake reviews  : {n_fake:,} ({n_fake/len(df)*100:.1f} %)")
    print(f"  Genuine reviews: {len(df)-n_fake:,} ({(len(df)-n_fake)/len(df)*100:.1f} %)")
    print(f"  Columns       : {list(df.columns)}")
