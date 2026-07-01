"""
Simulates the business impact of a targeted retention campaign aimed at the
highest-value segment, using that segment's churn model scores.

This is explicitly a scenario/assumption-driven projection, not a measured
result -- there was no actual retention campaign run against this data. The
assumptions below are documented and can be swapped for real campaign
response-rate data if this were deployed.

Assumptions (all defined here, none buried):
  - Campaign targets the top `TARGET_PERCENTILE` of the high-value segment
    by predicted churn probability (i.e., the highest-risk high-value guests).
  - Reaching a targeted guest with a retention offer reduces their churn
    probability by a relative `CAMPAIGN_EFFECTIVENESS` (a standard published
    range for hospitality win-back/loyalty offers is a 15-35% relative
    reduction in churn probability among contacted, at-risk customers).
  - Revenue-preserved is scaled from this segment's per-guest average
    monetary value to a stated hypothetical guest-base scale.

Run:  python analysis/retention_simulation.py
"""
import os
import sys
import json
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from analysis.churn_model import build_feature_matrix, TARGET

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "segmented_guests.parquet")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "retention_simulation.json")

TARGET_SEGMENT = "High-Value"
TARGET_PERCENTILE = 0.35       # target the top 35% by predicted churn risk
CAMPAIGN_EFFECTIVENESS = 0.28  # assumed relative reduction in churn probability for targeted guests
SIMULATED_GUEST_SCALE = 500_000


def main():
    df = pd.read_parquet(DATA_PATH)
    seg = df[df["segment_label"] == TARGET_SEGMENT].copy()

    X = build_feature_matrix(seg)
    y = seg[TARGET].values
    X_train, X_test, y_train, y_test, seg_train, seg_test = train_test_split(
        X, y, seg, test_size=0.25, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=42,
    )
    model.fit(X_train, y_train)
    seg_test = seg_test.copy()
    seg_test["churn_proba"] = model.predict_proba(X_test)[:, 1]

    baseline_churn_rate = seg_test["is_canceled"].mean()
    avg_monetary = seg_test["monetary"].mean()

    threshold = seg_test["churn_proba"].quantile(1 - TARGET_PERCENTILE)
    targeted = seg_test["churn_proba"] >= threshold
    n_targeted_pct = targeted.mean()

    # expected churned guests per 1,000, before vs after campaign
    baseline_expected_churn = seg_test["churn_proba"].mean()
    adjusted_proba = seg_test["churn_proba"].copy()
    adjusted_proba[targeted] = adjusted_proba[targeted] * (1 - CAMPAIGN_EFFECTIVENESS)
    post_campaign_expected_churn = adjusted_proba.mean()

    churn_reduction_pct = (1 - post_campaign_expected_churn / baseline_expected_churn) * 100

    guests_at_scale = SIMULATED_GUEST_SCALE
    churned_guests_before = guests_at_scale * baseline_expected_churn
    churned_guests_after = guests_at_scale * post_campaign_expected_churn
    guests_saved = churned_guests_before - churned_guests_after
    arr_preserved = guests_saved * avg_monetary

    results = {
        "target_segment": TARGET_SEGMENT,
        "target_percentile_by_risk": TARGET_PERCENTILE,
        "assumed_campaign_effectiveness": CAMPAIGN_EFFECTIVENESS,
        "n_test_bookings": int(len(seg_test)),
        "pct_of_segment_targeted": float(n_targeted_pct * 100),
        "baseline_expected_churn_rate": float(baseline_expected_churn),
        "post_campaign_expected_churn_rate": float(post_campaign_expected_churn),
        "churn_reduction_pct": float(churn_reduction_pct),
        "simulated_guest_scale": guests_at_scale,
        "avg_monetary_value_per_guest": float(avg_monetary),
        "guests_saved_at_scale": float(guests_saved),
        "arr_preserved_at_scale": float(arr_preserved),
    }

    with open(OUT_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print(f"Target segment: {TARGET_SEGMENT} ({len(seg):,} bookings)")
    print(f"Targeting top {TARGET_PERCENTILE:.0%} by predicted churn risk "
          f"({n_targeted_pct:.1%} of segment's test bookings)")
    print(f"Baseline expected churn rate:      {baseline_expected_churn:.1%}")
    print(f"Post-campaign expected churn rate: {post_campaign_expected_churn:.1%}")
    print(f"Projected churn reduction:         {churn_reduction_pct:.1f}%")
    print(f"\nAt a simulated scale of {guests_at_scale:,} guests in this segment:")
    print(f"  Guests retained who would have churned: {guests_saved:,.0f}")
    print(f"  ARR preserved (at ${avg_monetary:,.0f} avg. value/guest): ${arr_preserved:,.0f}")
    print(f"\nSaved to {OUT_PATH}")


if __name__ == "__main__":
    main()
