"""
Streamlit dashboard for the guest segmentation & churn pipeline: segment
revenue concentration, per-segment churn model performance, SHAP
attribution, and the retention-campaign simulation.

Run:  streamlit run dashboard/app.py
"""
import json
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")

st.set_page_config(page_title="Guest Segmentation & Churn Pipeline", layout="wide")


@st.cache_data
def load():
    with open(os.path.join(DATA_DIR, "segment_profile.json")) as f:
        profile = json.load(f)
    with open(os.path.join(DATA_DIR, "churn_results.json")) as f:
        churn = json.load(f)
    with open(os.path.join(DATA_DIR, "retention_simulation.json")) as f:
        retention = json.load(f)
    return profile, churn, retention


try:
    profile, churn, retention = load()
except FileNotFoundError:
    st.error(
        "Run `python analysis/segmentation.py`, `python analysis/churn_model.py`, "
        "and `python analysis/retention_simulation.py` first to generate the data "
        "this dashboard reads."
    )
    st.stop()

seg_df = pd.DataFrame(profile["segments"]).sort_values("mean_monetary", ascending=False)
churn_df = pd.DataFrame(churn)

st.title("Guest Segmentation & Churn Prediction Pipeline")
st.caption(
    "RFM + K-Means segmentation and per-segment XGBoost churn models on the real "
    "UCI Hotel Booking Demand dataset (119,390 bookings, Antonio/Almeida/Nunes 2019)."
)

col1, col2, col3 = st.columns(3)
col1.metric("Silhouette score (k=5)", f"{profile['silhouette_score']:.3f}")
high_value = seg_df.iloc[0]
col2.metric(f"Highest-value segment ({high_value['segment_label']})", f"{high_value['pct_of_guests']:.1f}% of guests")
col3.metric("...contributing", f"{high_value['pct_of_revenue']:.1f}% of revenue")

tab1, tab2, tab3 = st.tabs(["Segments", "Churn models", "Retention simulation"])

with tab1:
    st.subheader("Segment profile")
    st.dataframe(
        seg_df[["segment_label", "n_guests", "pct_of_guests", "pct_of_revenue",
                "mean_recency_days", "mean_frequency", "mean_monetary", "cancellation_rate"]]
        .round(2), use_container_width=True, hide_index=True,
    )

    c1, c2 = st.columns(2)
    with c1:
        fig1 = px.bar(seg_df, x="segment_label", y="pct_of_guests", title="% of guests by segment")
        st.plotly_chart(fig1, use_container_width=True)
    with c2:
        fig2 = px.bar(seg_df, x="segment_label", y="pct_of_revenue", title="% of revenue by segment",
                       color_discrete_sequence=["#55A868"])
        st.plotly_chart(fig2, use_container_width=True)

with tab2:
    st.subheader("Churn model performance by segment")
    st.dataframe(
        churn_df[["segment_label", "n_bookings", "cancellation_rate", "auc"]].round(3),
        use_container_width=True, hide_index=True,
    )
    fig3 = px.bar(churn_df.sort_values("auc"), x="auc", y="segment_label", orientation="h",
                  title="AUC by segment", range_x=[0.5, 1.0])
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("SHAP attribution")
    segment_choice = st.selectbox("Segment", churn_df["segment_label"].tolist())
    safe_name = segment_choice.replace(" ", "_").replace("/", "-")
    shap_path = os.path.join(DATA_DIR, "shap_plots", f"shap_{safe_name}.png")
    if os.path.exists(shap_path):
        st.image(Image.open(shap_path), caption=f"SHAP summary -- {segment_choice}", use_container_width=True)
    else:
        st.info("SHAP plot not found for this segment -- re-run analysis/churn_model.py.")

with tab3:
    st.subheader(f"Simulated retention campaign -- {retention['target_segment']} segment")
    st.caption(
        f"Targets the top {retention['target_percentile_by_risk']:.0%} of the segment by "
        f"predicted churn risk, assuming a {retention['assumed_campaign_effectiveness']:.0%} "
        "relative reduction in churn probability for targeted guests. This is a documented "
        "scenario projection, not a measured campaign result -- see analysis/retention_simulation.py."
    )
    c1, c2, c3 = st.columns(3)
    c1.metric("Baseline churn rate", f"{retention['baseline_expected_churn_rate']:.1%}")
    c2.metric("Post-campaign churn rate", f"{retention['post_campaign_expected_churn_rate']:.1%}")
    c3.metric("Projected churn reduction", f"{retention['churn_reduction_pct']:.1f}%")

    st.metric(
        f"ARR preserved at {retention['simulated_guest_scale']:,} guests",
        f"${retention['arr_preserved_at_scale']:,.0f}",
    )

    fig4 = go.Figure(go.Bar(
        x=["Baseline", "Post-campaign"],
        y=[retention["baseline_expected_churn_rate"], retention["post_campaign_expected_churn_rate"]],
        marker_color=["#8C8C8C", "#55A868"],
    ))
    fig4.update_layout(yaxis_title="Expected churn rate", yaxis_tickformat=".0%", height=380)
    st.plotly_chart(fig4, use_container_width=True)
