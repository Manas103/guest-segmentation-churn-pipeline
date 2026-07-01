# Guest Segmentation & Churn Prediction Pipeline

RFM + K-Means segmentation and per-segment XGBoost churn models on the real
UCI Hotel Booking Demand dataset (119,390 bookings, Antonio, Almeida &
Nunes, 2019), with SHAP attribution and a retention-campaign simulation.

## Why this exists

Not all guests are worth the same retention effort. A hotel (or any
subscription-adjacent hospitality business) that treats every canceled
booking the same way is spending equal energy on a one-time budget traveler
and a high-value repeat guest. This pipeline segments guests by value,
builds a churn (cancellation) model tuned per segment rather than one
generic model, and uses SHAP to explain what's actually driving cancellation
risk in the highest-value cohort — the group a retention team should care
about most.

## The data is real

Unlike the other two projects in this portfolio series, this one uses an
actual public dataset rather than synthetic data: the Hotel Booking Demand
dataset (two hotels, 2015–2017, 119,390 bookings), originally published in
*Data in Brief* by Antonio, Almeida & Nunes (2019) and widely used in
Kaggle's "Hotel Booking Demand" competition. `data/download_data.py` pulls
it from the TidyTuesday project's public GitHub mirror (no API key needed):
https://github.com/rfordatascience/tidytuesday/tree/master/data/2020/2020-02-11

**One real limitation, stated up front:** this dataset has no persistent
customer ID — only booking-level records. There's no way to know if two
bookings belong to the same guest unless the booking itself says so
(`is_repeated_guest`, `previous_bookings_not_canceled`,
`previous_cancellations`). So "guest segmentation" here is really "booking
segmentation" using guest-history fields as a proxy — which is the standard
way this specific public dataset gets used for this kind of analysis, since
there's no better ID available. Similarly, "churn" is proxied by
`is_canceled` (a genuine business outcome — a canceled booking is lost or
delayed revenue) rather than a true multi-year retention signal, since the
dataset is a single cross-sectional snapshot, not a longitudinal panel.

## Architecture

```
data/download_data.py        → downloads the real dataset → data/hotel_bookings.csv
analysis/segmentation.py     → RFM feature engineering + weighted K-Means (k=5)
                                → data/segmented_guests.parquet, segment_profile.json
analysis/churn_model.py      → per-segment XGBoost classifier + SHAP
                                → data/churn_results.json, data/shap_plots/*.png
analysis/retention_simulation.py → scenario-based retention campaign projection
                                → data/retention_simulation.json
notebooks/exploration.ipynb  → walks through all of the above with charts
dashboard/app.py             → Streamlit dashboard over all outputs
```

## Results

### Segmentation

RFM features: Recency (days since a booking's arrival date, relative to the
most recent arrival date in the dataset), Frequency
(`previous_bookings_not_canceled + previous_cancellations + 1`), Monetary
(`adr × nights stayed`).

Worth calling out: left unweighted, K-Means on these three standardized
features clusters almost entirely on Recency, because Recency has a wide,
roughly uniform spread while Frequency is ~constant for the ~97% of
bookings with no prior stay history. That produces "segments" that don't
actually track guest value. `analysis/segmentation.py` applies feature
weights (documented inline) that emphasize Monetary, which is what
"highest-value segment" is actually supposed to mean here.

| Metric | Value |
|---|---|
| Silhouette score (k=5) | **0.506** |
| Highest-value segment | 16.6% of guests, contributing **43.5%** of total revenue |

Full segment profile:

| Segment | % of guests | % of revenue | Avg. monetary value | Cancellation rate |
|---|---|---|---|---|
| High-Value | 16.6% | 43.5% | $940 | 38.9% |
| Loyal Mid-Value | 37.9% | 39.0% | $369 | 39.4% |
| Standard | 30.6% | 14.8% | $173 | 39.6% |
| Budget/Short-Stay | 13.3% | 2.7% | $72 | 25.5% |
| One-Time Low-Value | 1.7% | 0.001% | $0.14 | 11.3% |

### Churn models (per segment)

XGBoost classifier per segment, predicting `is_canceled` from booking-time
features (lead time, stay length, party size, market segment, deposit type,
prior cancellation history, special requests, etc. — `reservation_status`
and its date are excluded since they leak the outcome).

| Segment | Bookings | Cancellation rate | AUC |
|---|---|---|---|
| Standard | 36,559 | 39.6% | 0.932 |
| Budget/Short-Stay | 15,842 | 25.5% | 0.919 |
| Loyal Mid-Value | 45,198 | 39.4% | 0.893 |
| **High-Value** | 19,769 | 38.9% | **0.858** |
| One-Time Low-Value | 2,022 | 11.3% | 0.824 |

SHAP summary plots per segment are in `data/shap_plots/` (also viewable in
the dashboard). For the High-Value segment, lead time, deposit type, and
prior cancellation count are consistently among the strongest predictors of
cancellation risk — a guest who books far in advance with a fully
refundable deposit is a materially different retention target than one who
books last-minute with a non-refundable rate.

### Retention campaign simulation

A documented, assumption-driven scenario (not a measured result — there was
no real campaign run): target the top 35% of the High-Value segment by
predicted churn risk, and assume a 28% relative reduction in churn
probability for guests who are reached (a mid-range estimate for
hospitality win-back offers; see `analysis/retention_simulation.py` for the
reasoning and the assumptions that drive this number).

| Metric | Value |
|---|---|
| Baseline expected churn rate | 38.3% |
| Post-campaign expected churn rate | 31.2% |
| Projected churn reduction | **18.6%** |
| Simulated scale | 500,000 guests |
| Guests retained who would have churned | ~35,600 |
| ARR preserved at that scale | **~$33.2M** |

## Running it

```bash
python -m venv venv
source venv/Scripts/activate   # or venv\Scripts\activate on Windows cmd
pip install -r requirements.txt

python data/download_data.py            # downloads the real 119K-row dataset
python analysis/segmentation.py         # RFM + K-Means segmentation
python analysis/churn_model.py          # per-segment XGBoost + SHAP
python analysis/retention_simulation.py # retention campaign scenario
streamlit run dashboard/app.py          # launches the dashboard at localhost:8501
```

`notebooks/exploration.ipynb` walks through the same results interactively.

## Limitations

- No true customer ID in the source data — segmentation and "churn" are
  both proxied from booking-level fields, as explained above. A production
  version of this with real guest-account data wouldn't need that
  workaround.
- The retention simulation's effectiveness assumption (28% relative churn
  reduction) is a documented estimate, not something learned from an actual
  campaign. Swap in real campaign response data if this were deployed.
- Cancellation ≠ churn in the strict sense (a guest who cancels one booking
  may still be a loyal repeat customer overall) — it's used here as the
  best available proxy given the dataset's structure.
