from __future__ import annotations

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "Data" / "Processed"

st.set_page_config(
    page_title="Customer Intelligence Platform",
    page_icon="◎",
    layout="wide",
)
st.title("Customer Intelligence, CLV & Churn Prediction")
st.caption("NovaRetail Group | Production snapshot: 12 September 2019")

customer_360 = pd.read_csv(DATA_DIR / "customer_360.csv")
segment_summary = pd.read_csv(DATA_DIR / "segment_summary.csv")
shap_importance = pd.read_csv(DATA_DIR / "shap_global_importance.csv")

segments = st.sidebar.multiselect(
    "RFM Segment",
    sorted(customer_360["rfm_segment"].dropna().unique()),
    default=sorted(customer_360["rfm_segment"].dropna().unique()),
)
risk = st.sidebar.multiselect(
    "Risk Band",
    ["Low", "Medium", "High", "Critical"],
    default=["Low", "Medium", "High", "Critical"],
)
filtered = customer_360[
    customer_360["rfm_segment"].isin(segments)
    & customer_360["risk_band"].isin(risk)
]

cols = st.columns(4)
cols[0].metric("Households", f"{filtered['customer_id'].nunique():,}")
cols[1].metric("Sales 26W", f"${filtered['monetary_26w'].sum()/1_000_000:.1f}M")
cols[2].metric("Predicted CLV 26W", f"${filtered['predicted_clv_26w'].sum()/1_000_000:.1f}M")
cols[3].metric("Average Churn Risk", f"{filtered['churn_probability'].mean():.1%}")

left, right = st.columns(2)
with left:
    fig = px.treemap(
        segment_summary,
        path=["rfm_segment"],
        values="predicted_clv_26w",
        color="average_churn_probability",
        color_continuous_scale=["#36D7B7", "#FFB547", "#FF5B72"],
        title="Segment Value and Risk Portfolio",
    )
    st.plotly_chart(fig, use_container_width=True)
with right:
    fig = px.scatter(
        filtered,
        x="predicted_clv_26w",
        y="churn_probability",
        color="risk_band",
        size="monetary_26w",
        hover_data=["customer_id", "rfm_segment", "recommended_action"],
        color_discrete_map={
            "Low": "#36D7B7",
            "Medium": "#4CA6FF",
            "High": "#FFB547",
            "Critical": "#FF5B72",
        },
        title="Household Value-Risk Matrix",
    )
    st.plotly_chart(fig, use_container_width=True)


fig = px.bar(
    shap_importance.head(10).sort_values("mean_abs_shap"),
    x="mean_abs_shap",
    y="feature",
    orientation="h",
    title="Top SHAP Churn Drivers",
    color_discrete_sequence=["#8B5CF6"],
)
st.plotly_chart(fig, use_container_width=True)

st.subheader("Prioritized Campaign Targets")
columns = [
    "customer_id",
    "rfm_segment",
    "clv_band",
    "risk_band",
    "predicted_clv_26w",
    "churn_probability",
    "recommended_action",
    "campaign_priority",
    "expected_incremental_margin",
]
st.dataframe(
    filtered[filtered["selected_for_campaign"] == 1][columns]
    .sort_values("expected_incremental_margin", ascending=False)
    .head(250),
    use_container_width=True,
)
