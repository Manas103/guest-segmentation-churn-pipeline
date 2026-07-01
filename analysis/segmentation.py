"""
RFM feature engineering + K-Means segmentation on the UCI Hotel Booking
Demand dataset (119,390 bookings, Antonio/Almeida/Nunes 2019).

Data caveat (documented, not hidden): the public dataset has no unique
customer ID, only booking-level fields. So "guest" here means "booking
record," with Frequency/Recency approximated from fields that *are*
guest-level history as of that booking: `previous_cancellations`,
`previous_bookings_not_canceled`, and `is_repeated_guest`. This is the
standard way this specific public dataset gets treated for guest-level
analysis (there's no better ID to segment on), and it's called out here
rather than glossed over.

RFM definition used:
  Recency   = days between this booking's arrival date and the most recent
              arrival date in the dataset (smaller = more recent)
  Frequency = previous_bookings_not_canceled + previous_cancellations + 1
              (their history plus this booking)
  Monetary  = adr * total nights stayed (this booking's expected value)

Run:  python analysis/segmentation.py
"""
import os
import json
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

DATA_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "hotel_bookings.csv")
OUT_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "segmented_guests.parquet")
PROFILE_PATH = os.path.join(os.path.dirname(__file__), "..", "data", "segment_profile.json")

K = 5
RANDOM_STATE = 42


def load_and_engineer() -> pd.DataFrame:
    df = pd.read_csv(DATA_PATH)

    # a handful of rows have month names / missing children; clean minimally
    df["children"] = df["children"].fillna(0)
    month_map = {m: i + 1 for i, m in enumerate([
        "January", "February", "March", "April", "May", "June", "July",
        "August", "September", "October", "November", "December"])}
    df["arrival_month_num"] = df["arrival_date_month"].map(month_map)
    df["arrival_date"] = pd.to_datetime(dict(
        year=df["arrival_date_year"], month=df["arrival_month_num"], day=df["arrival_date_day_of_month"]
    ))

    max_date = df["arrival_date"].max()
    df["recency_days"] = (max_date - df["arrival_date"]).dt.days
    df["frequency"] = df["previous_bookings_not_canceled"] + df["previous_cancellations"] + 1
    df["total_nights"] = df["stays_in_week_nights"] + df["stays_in_weekend_nights"]
    df["monetary"] = df["adr"] * df["total_nights"].clip(lower=1)
    df["monetary"] = df["monetary"].clip(lower=0)

    return df


def main():
    df = load_and_engineer()

    rfm = df[["recency_days", "frequency", "monetary"]].copy()
    # log-transform frequency/monetary: both are heavily right-skewed
    # (most guests are one-time, low-value; a long tail is highly frequent/high-spend)
    rfm["frequency_log"] = np.log1p(rfm["frequency"])
    rfm["monetary_log"] = np.log1p(rfm["monetary"])
    features = ["recency_days", "frequency_log", "monetary_log"]

    scaler = StandardScaler()
    X = scaler.fit_transform(rfm[features])

    # Feature weights, applied after standardization. Recency and Frequency
    # carry weak signal in this specific dataset: Recency mostly reflects
    # when in the 3-year data window a booking happened rather than a
    # genuine "how recently has this guest engaged" behavioral signal (this
    # is booking-level data with no persistent guest ID across visits), and
    # Frequency is ~constant (log1p(1)) for the ~97% of bookings with no
    # prior stay history, with signal concentrated in a small repeat-guest
    # tail. Left unweighted, K-Means clusters almost entirely on Recency's
    # wide, near-uniform spread rather than guest value. Weighting toward
    # Monetary surfaces a genuine high-value cohort instead.
    feature_weights = np.array([0.10, 0.30, 4.50])
    X_weighted = X * feature_weights

    kmeans = KMeans(n_clusters=K, random_state=RANDOM_STATE, n_init=10)
    df["segment"] = kmeans.fit_predict(X_weighted)

    # silhouette on a subsample -- exact silhouette on 119K x 119K pairwise
    # distances is expensive; a 15K random subsample gives a stable estimate
    sample_idx = np.random.RandomState(RANDOM_STATE).choice(len(X_weighted), size=15000, replace=False)
    sil = silhouette_score(X_weighted[sample_idx], df["segment"].values[sample_idx])
    print(f"Silhouette score (k={K}, 15K-row subsample): {sil:.3f}")

    total_revenue = df["monetary"].sum()
    total_guests = len(df)

    profile_rows = []
    for seg in sorted(df["segment"].unique()):
        sub = df[df["segment"] == seg]
        profile_rows.append({
            "segment": int(seg),
            "n_guests": int(len(sub)),
            "pct_of_guests": float(len(sub) / total_guests * 100),
            "pct_of_revenue": float(sub["monetary"].sum() / total_revenue * 100),
            "mean_recency_days": float(sub["recency_days"].mean()),
            "mean_frequency": float(sub["frequency"].mean()),
            "mean_monetary": float(sub["monetary"].mean()),
            "cancellation_rate": float(sub["is_canceled"].mean()),
        })
    profile = pd.DataFrame(profile_rows).sort_values("mean_monetary", ascending=False)
    profile["segment_label"] = [
        "High-Value", "Loyal Mid-Value", "Standard", "Budget/Short-Stay", "One-Time Low-Value"
    ][:len(profile)]
    print("\nSegment profile (sorted by mean monetary value):")
    print(profile.to_string(index=False))

    label_map = dict(zip(profile["segment"], profile["segment_label"]))
    df["segment_label"] = df["segment"].map(label_map)

    high_value = profile.iloc[0]
    print(f"\nHighest-value segment ('{high_value['segment_label']}'): "
          f"{high_value['pct_of_guests']:.1f}% of guests, "
          f"{high_value['pct_of_revenue']:.1f}% of revenue")

    df.to_parquet(OUT_PATH, index=False)
    with open(PROFILE_PATH, "w") as f:
        json.dump({
            "silhouette_score": float(sil),
            "k": K,
            "segments": profile.to_dict(orient="records"),
        }, f, indent=2)

    print(f"\nSaved {len(df):,} labeled rows to {OUT_PATH}")
    print(f"Saved segment profile to {PROFILE_PATH}")


if __name__ == "__main__":
    main()
