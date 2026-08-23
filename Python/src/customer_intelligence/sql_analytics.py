from __future__ import annotations

import duckdb
import pandas as pd


def build_point_in_time_features_sql(
    transactions: pd.DataFrame,
    campaigns: pd.DataFrame,
    coupons: pd.DataFrame,
    coupon_redemptions: pd.DataFrame,
    cutoff_ts: pd.Timestamp,
    window_days: int = 182,
) -> pd.DataFrame:
    """Builds point-in-time features using DuckDB for efficient SQL aggregations."""
    
    con = duckdb.connect()
    
    # Register dataframes
    con.register("tx", transactions)
    con.register("camp", campaigns)
    con.register("redempt", coupon_redemptions)
    
    cutoff_str = cutoff_ts.strftime("%Y-%m-%d %H:%M:%S")
    window_start_str = (cutoff_ts - pd.Timedelta(days=window_days)).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    
    query = f"""
    WITH eligible_tx AS (
        SELECT * FROM tx WHERE timestamp <= '{cutoff_str}'
    ),
    window_tx AS (
        SELECT * FROM tx WHERE timestamp > '{window_start_str}' AND timestamp <= '{cutoff_str}'
    ),
    lifetime_agg AS (
        SELECT 
            household_key,
            MIN(timestamp) as acquisition_date,
            MAX(timestamp) as last_order_date,
            COUNT(DISTINCT basket_id) as lifetime_orders,
            SUM(sales_value) as lifetime_revenue
        FROM eligible_tx
        GROUP BY household_key
    ),
    window_agg AS (
        SELECT 
            household_key,
            COUNT(DISTINCT basket_id) as frequency_26w,
            SUM(sales_value) as monetary_26w,
            SUM(retail_disc + coupon_disc + coupon_match_disc) as discount_amount_26w,
            COUNT(DISTINCT product_id) as category_diversity_26w
        FROM window_tx
        GROUP BY household_key
    ),
    intervals AS (
        SELECT 
            household_key,
            timestamp,
            LAG(timestamp) OVER (PARTITION BY household_key ORDER BY timestamp) as prev_ts
        FROM (SELECT DISTINCT household_key, basket_id, timestamp FROM window_tx)
    ),
    avg_intervals AS (
        SELECT 
            household_key,
            AVG(date_diff('day', prev_ts, timestamp)) as avg_purchase_interval_days
        FROM intervals
        WHERE prev_ts IS NOT NULL
        GROUP BY household_key
    ),
    coupon_redempt_window AS (
        SELECT * FROM redempt WHERE timestamp > '{window_start_str}' AND timestamp <= '{cutoff_str}'
    ),
    coupon_agg AS (
        SELECT 
            household_key,
            COUNT(coupon_upc) as coupon_redemptions_26w
        FROM coupon_redempt_window
        GROUP BY household_key
    )
    -- campaign_table in dunnhumby lacks explicit delivery timestamps,
    -- so we approximate exposure based on whether they were targeted at all.
    -- To keep it strictly point-in-time, we count campaigns they are in.
    -- (Assuming if they are in the table, they were exposed).
    -- In a real setup, we would join with campaign_desc and check start_date.
    
    SELECT 
        l.household_key as customer_id,
        l.acquisition_date,
        l.last_order_date,
        l.lifetime_orders,
        l.lifetime_revenue,
        COALESCE(w.frequency_26w, 0) as frequency_26w,
        COALESCE(w.monetary_26w, 0.0) as monetary_26w,
        COALESCE(w.discount_amount_26w, 0.0) as discount_amount_26w,
        COALESCE(w.category_diversity_26w, 0) as category_diversity_26w,
        COALESCE(w.monetary_26w / NULLIF(w.frequency_26w, 0), 0.0) as avg_basket_value_26w,
        COALESCE(w.discount_amount_26w / NULLIF(w.monetary_26w + w.discount_amount_26w, 0), 0.0) as discount_rate_26w,
        COALESCE(i.avg_purchase_interval_days, 30.0) as avg_purchase_interval_days,
        COALESCE(c.coupon_redemptions_26w, 0) as coupon_redemptions_26w,
        (SELECT COUNT(DISTINCT campaign) FROM camp WHERE camp.household_key = l.household_key) as campaign_exposure_26w,
        0 as coupon_exposure_26w,
        COALESCE(c.coupon_redemptions_26w / NULLIF(w.frequency_26w, 0), 0.0) as coupon_redemption_rate_26w
    FROM lifetime_agg l
    LEFT JOIN window_agg w ON l.household_key = w.household_key
    LEFT JOIN avg_intervals i ON l.household_key = i.household_key
    LEFT JOIN coupon_agg c ON l.household_key = c.household_key
    """
    
    df = con.execute(query).df()
    # Fill NAs
    df.fillna(0, inplace=True)
    return df


def calculate_cohort_retention_sql(transactions: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Calculates cohort retention matrix using DuckDB window functions.
    """
    con = duckdb.connect()
    con.register("tx", transactions)
    
    query = """
    WITH first_purchase AS (
        SELECT 
            household_key,
            date_trunc('month', MIN(timestamp)) as cohort_month
        FROM tx
        GROUP BY household_key
    ),
    monthly_activity AS (
        SELECT 
            household_key,
            date_trunc('month', timestamp) as activity_month
        FROM tx
        GROUP BY household_key, date_trunc('month', timestamp)
    ),
    cohort_activity AS (
        SELECT 
            f.cohort_month,
            m.activity_month,
            COUNT(DISTINCT m.household_key) as active_customers,
            date_diff('month', f.cohort_month, m.activity_month) as months_since_first_purchase
        FROM first_purchase f
        JOIN monthly_activity m ON f.household_key = m.household_key
        GROUP BY f.cohort_month, m.activity_month
    ),
    cohort_sizes AS (
        SELECT 
            cohort_month,
            COUNT(DISTINCT household_key) as cohort_size
        FROM first_purchase
        GROUP BY cohort_month
    )
    SELECT 
        c.cohort_month,
        c.months_since_first_purchase as cohort_index,
        s.cohort_size,
        c.active_customers,
        (c.active_customers * 100.0 / s.cohort_size) as retention_rate
    FROM cohort_activity c
    JOIN cohort_sizes s ON c.cohort_month = s.cohort_month
    ORDER BY c.cohort_month, c.months_since_first_purchase
    """
    
    cohort_long = con.execute(query).df()
    
    # Format dates as strings
    cohort_long['cohort_month'] = cohort_long['cohort_month'].dt.strftime('%Y-%m')
    
    # Create the matrix form
    cohort_matrix = cohort_long.pivot(
        index="cohort_month",
        columns="cohort_index",
        values="retention_rate"
    ).fillna(0)
    
    return cohort_long, cohort_matrix


def calculate_rfm_sql(transactions: pd.DataFrame, cutoff_ts: pd.Timestamp) -> pd.DataFrame:
    """
    Calculates RFM scores point-in-time using DuckDB NTILE.
    """
    con = duckdb.connect()
    con.register("tx", transactions)
    
    cutoff_str = cutoff_ts.strftime("%Y-%m-%d %H:%M:%S")
    window_start_str = (cutoff_ts - pd.Timedelta(days=182)).strftime(
        "%Y-%m-%d %H:%M:%S"
    )
    
    query = f"""
    WITH window_tx AS (
        SELECT * FROM tx WHERE timestamp > '{window_start_str}' AND timestamp <= '{cutoff_str}'
    ),
    rfm_raw AS (
        SELECT 
            household_key as customer_id,
            date_diff('day', MAX(timestamp), TIMESTAMP '{cutoff_str}') as recency_days,
            COUNT(DISTINCT basket_id) as frequency_26w,
            SUM(sales_value) as monetary_26w
        FROM window_tx
        GROUP BY household_key
    ),
    rfm_ranked AS (
        SELECT 
            customer_id,
            recency_days,
            frequency_26w,
            monetary_26w,
            -- For recency, lower is better, so rank descending
            NTILE(5) OVER (ORDER BY recency_days DESC) as recency_score,
            NTILE(5) OVER (ORDER BY frequency_26w ASC) as frequency_score,
            NTILE(5) OVER (ORDER BY monetary_26w ASC) as monetary_score
        FROM rfm_raw
    )
    SELECT 
        *,
        CAST(recency_score AS VARCHAR) || CAST(frequency_score AS VARCHAR) || CAST(monetary_score AS VARCHAR) as rfm_score
    FROM rfm_ranked
    """
    
    rfm = con.execute(query).df()
    
    # Add segmentation rules exactly as original analytics.py
    def segment(row):
        r, f, m = row["recency_score"], row["frequency_score"], row["monetary_score"]
        if r >= 4 and f >= 4 and m >= 4:
            return "Champions"
        if r >= 3 and f >= 3 and m >= 3:
            return "Loyal"
        if r >= 3 and f >= 1:
            return "Potential Loyalist"
        if r <= 2 and f >= 3:
            return "At Risk"
        if r <= 2 and f <= 2:
            return "Hibernating"
        return "Other"

    rfm["rfm_segment"] = rfm.apply(segment, axis=1)
    return rfm
