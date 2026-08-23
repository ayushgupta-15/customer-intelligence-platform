from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CONFIG, FEATURE_COLUMNS
from .sql_analytics import build_point_in_time_features_sql


def build_customer_snapshot(
    transactions: pd.DataFrame,
    demographics: pd.DataFrame,
    campaigns: pd.DataFrame,
    coupons: pd.DataFrame,
    coupon_redemptions: pd.DataFrame,
    cutoff: str | pd.Timestamp,
    horizon_days: int = 90,
    clv_horizon_weeks: int = 26,
    include_churn_target: bool = False,
    include_clv_target: bool = False,
) -> pd.DataFrame:
    """Create leakage-safe customer features as known at a point in time."""
    cutoff_ts = pd.Timestamp(cutoff).normalize()

    # 1. Build SQL-based point-in-time features
    snapshot = build_point_in_time_features_sql(
        transactions,
        campaigns,
        coupons,
        coupon_redemptions,
        cutoff_ts,
        window_days=CONFIG.feature_window_weeks * 7,
    )
    
    snapshot["snapshot_date"] = cutoff_ts

    # 2. Merge Demographics & Tenure
    demo_cols = demographics.copy()
    demo_cols = demo_cols.rename(columns={"household_key": "customer_id"})
    snapshot = snapshot.merge(demo_cols, on="customer_id", how="left")
    
    # Calculate tenure
    snapshot["tenure_days"] = (
        cutoff_ts - pd.to_datetime(snapshot["acquisition_date"])
    ).dt.days.clip(lower=0)
    
    snapshot["consent_flag"] = int(CONFIG.assume_all_consented)

    # Fill categorical nulls
    cat_fill = {
        "age_desc": "Unknown",
        "marital_status_code": "Unknown",
        "income_desc": "Unknown",
        "homeowner_desc": "Unknown",
        "hh_comp_desc": "Unknown",
        "household_size_desc": "Unknown",
        "kid_category_desc": "Unknown"
    }
    snapshot.fillna(cat_fill, inplace=True)

    # 3. Add Targets
    if include_churn_target:
        future_end = cutoff_ts + pd.Timedelta(days=horizon_days)
        future_orders = transactions[
            (transactions["timestamp"] > cutoff_ts) & (transactions["timestamp"] <= future_end)
        ]
        purchased = set(future_orders["household_key"].unique())
        snapshot["churn_90d"] = (~snapshot["customer_id"].isin(purchased)).astype(int)

    if include_clv_target:
        future_end = cutoff_ts + pd.Timedelta(days=clv_horizon_weeks * 7)
        future_orders = transactions[
            (transactions["timestamp"] > cutoff_ts) & (transactions["timestamp"] <= future_end)
        ]
        future_margin = future_orders.groupby("household_key", as_index=False).agg(
            future_gross_margin=("sales_value", "sum"),  # Net sales proxy for gross margin
            future_revenue=("sales_value", "sum"),
            future_orders=("basket_id", "nunique"),
        ).rename(columns={"household_key": "customer_id"})
        
        snapshot = snapshot.merge(future_margin, on="customer_id", how="left")
        snapshot[["future_gross_margin", "future_revenue", "future_orders"]] = snapshot[
            ["future_gross_margin", "future_revenue", "future_orders"]
        ].fillna(0)

    # 4. Final Feature Validation/Imputation
    for column in FEATURE_COLUMNS:
        if column in snapshot.columns:
            snapshot[column] = pd.to_numeric(snapshot[column], errors="coerce").fillna(0)
        else:
            snapshot[column] = 0.0

    return snapshot


def build_customer_360(
    production_snapshot: pd.DataFrame,
    rfm: pd.DataFrame,
    clv_scores: pd.DataFrame,
    churn_scores: pd.DataFrame,
    campaign_targets: pd.DataFrame,
) -> pd.DataFrame:
    base_columns = [
        "customer_id",
        "snapshot_date",
        "age_desc",
        "income_desc",
        "household_size_desc",
        "lifetime_orders",
        "lifetime_revenue",
        *FEATURE_COLUMNS,
    ]
    # Filter only available columns
    # Deduplicate in case of accidental overlap
    base_columns = list(dict.fromkeys(base_columns))
    base_columns = [c for c in base_columns if c in production_snapshot.columns]
    
    customer_360 = production_snapshot[base_columns].copy()
    customer_360 = (
        customer_360.merge(
            rfm[
                [
                    "customer_id",
                    "rfm_segment",
                    "rfm_score",
                    "recency_score",
                    "frequency_score",
                    "monetary_score",
                ]
            ],
            on="customer_id",
            how="left",
        )
        .merge(
            clv_scores[
                [
                    "customer_id",
                    "predicted_clv_26w",
                    "clv_band",
                    "clv_percentile",
                ]
            ],
            on="customer_id",
            how="left",
        )
        .merge(
            churn_scores[
                [
                    "customer_id",
                    "churn_probability",
                    "risk_band",
                    "risk_percentile",
                ]
            ],
            on="customer_id",
            how="left",
        )
        .merge(
            campaign_targets[
                [
                    "customer_id",
                    "recommended_action",
                    "campaign_priority",
                    "expected_incremental_margin",
                    "expected_roi",
                    "selected_for_campaign",
                ]
            ],
            on="customer_id",
            how="left",
        )
    )
    return customer_360


def validate_feature_matrix(frame: pd.DataFrame) -> list[str]:
    issues: list[str] = []
    missing = [column for column in FEATURE_COLUMNS if column not in frame.columns]
    if missing:
        issues.append(f"Missing feature columns: {missing}")
    if frame["customer_id"].duplicated().any():
        issues.append("Duplicate customer_id values found in snapshot.")
    numeric = frame[[column for column in FEATURE_COLUMNS if column in frame.columns]]
    if numeric.isna().any().any():
        issues.append("Feature matrix contains null values.")
    if np.isinf(numeric.to_numpy(dtype=float)).any():
        issues.append("Feature matrix contains infinite values.")
    return issues
