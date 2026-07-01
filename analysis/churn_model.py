"""
Per-segment XGBoost churn classifiers + SHAP attribution.

Churn label: `is_canceled`. This dataset is a single cross-sectional
snapshot of bookings (no repeat-visit panel per guest), so there's no
direct "did this guest come back next year" signal to train on. Using
booking cancellation as the churn proxy -- "did this guest follow through
on their commitment, or did we lose them before the stay" -- is the
standard, documented way this specific public dataset gets used for churn
analysis, and it's a legitimate business outcome in its own right (a
canceled booking is lost/delayed revenue either way).

Trains one XGBoost classifier per RFM segment (from segmentation.py) rather
than a single pooled model, since cancellation drivers plausibly differ by
guest type (e.g. a high-value corporate traveler cancels for different
reasons than a one-time budget leisure booker).

Run:  python analysis/churn_model.py
"""
import os
import json
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from xgboost import XGBClassifier

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "segmented_guests.parquet")
RESULTS_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "churn_results.json")
SHAP_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "shap_plots")

# Features available at booking time (i.e. before we'd know the outcome).
# `reservation_status` / `reservation_status_date` are dropped: they directly
# encode the cancellation outcome and would leak the label.
CATEGORICAL = [
    "hotel", "meal", "market_segment", "distribution_channel",
    "reserved_room_type", "deposit_type", "customer_type",
]
NUMERIC = [
    "lead_time", "arrival_date_week_number", "stays_in_weekend_nights",
    "stays_in_week_nights", "adults", "children", "babies",
    "is_repeated_guest", "previous_cancellations", "previous_bookings_not_canceled",
    "booking_changes", "days_in_waiting_list", "adr",
    "required_car_parking_spaces", "total_of_special_requests",
]
TARGET = "is_canceled"

MIN_SEGMENT_SIZE = 500  # skip SHAP/modeling for segments too small to fit reliably


def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
    X = df[NUMERIC + CATEGORICAL].copy()
    X = pd.get_dummies(X, columns=CATEGORICAL, drop_first=True)
    return X


def train_segment_model(df_seg: pd.DataFrame, segment_label: str) -> dict:
    X = build_feature_matrix(df_seg)
    y = df_seg[TARGET].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = XGBClassifier(
        n_estimators=300, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8,
        eval_metric="logloss", random_state=42,
    )
    model.fit(X_train, y_train)

    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)

    # SHAP attribution on a sample of the test set (SHAP on the full set is
    # slow and unnecessary for a summary plot)
    sample = X_test.sample(min(1000, len(X_test)), random_state=42)
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(sample)

    os.makedirs(SHAP_DIR, exist_ok=True)
    safe_name = segment_label.replace(" ", "_").replace("/", "-")
    plt.figure()
    shap.summary_plot(shap_values, sample, show=False, plot_size=(8, 5))
    plt.title(f"SHAP feature attribution -- {segment_label}")
    plt.tight_layout()
    plt.savefig(os.path.join(SHAP_DIR, f"shap_{safe_name}.png"), dpi=110)
    plt.close()

    top_features = (
        pd.DataFrame({"feature": X.columns, "mean_abs_shap": np.abs(shap_values).mean(axis=0)})
        .sort_values("mean_abs_shap", ascending=False)
        .head(8)
    )

    return {
        "segment_label": segment_label,
        "n_bookings": int(len(df_seg)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "cancellation_rate": float(y.mean()),
        "auc": float(auc),
        "top_shap_features": top_features.to_dict(orient="records"),
    }


def main():
    df = pd.read_parquet(DATA_PATH)

    results = []
    for segment_label, sub in df.groupby("segment_label"):
        if len(sub) < MIN_SEGMENT_SIZE:
            print(f"Skipping '{segment_label}' -- only {len(sub)} bookings, too small to model reliably")
            continue
        print(f"Training churn model for '{segment_label}' ({len(sub):,} bookings)...")
        res = train_segment_model(sub, segment_label)
        results.append(res)
        print(f"  AUC = {res['auc']:.3f}, cancellation rate = {res['cancellation_rate']:.1%}")

    results = sorted(results, key=lambda r: r["auc"], reverse=True)
    with open(RESULTS_PATH, "w") as f:
        json.dump(results, f, indent=2)

    print("\n=== Churn model AUC by segment ===")
    for r in results:
        print(f"  {r['segment_label']:<20} AUC={r['auc']:.3f}  "
              f"(n={r['n_bookings']:,}, cancel rate={r['cancellation_rate']:.1%})")

    print(f"\nSaved results to {RESULTS_PATH}")
    print(f"Saved SHAP summary plots to {SHAP_DIR}/")


if __name__ == "__main__":
    main()
