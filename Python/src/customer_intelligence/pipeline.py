from __future__ import annotations

import argparse
import logging
import platform
import sys

import joblib
import pandas as pd
import sklearn

from .analytics import summarize_segments
from .campaign import recommend_campaigns
from .config import CONFIG, FEATURE_COLUMNS, PROJECT_ROOT
from .data_generation import generate_all
from .data_ingestion import load_dunnhumby_data
from .data_quality import clean_dunnhumby_data, generate_data_quality_report
from .explainability import calculate_shap_outputs
from .features import (
    build_customer_360,
    build_customer_snapshot,
)
from .modeling import (
    build_drift_report,
    train_churn_models,
    train_clv_models,
)
from .sql_analytics import calculate_cohort_retention_sql, calculate_rfm_sql
from .sql_layer import build_sqlite_database
from .statistics import run_statistical_analysis
from .utils import ensure_directories, write_csv, write_json

logger = logging.getLogger(__name__)


def _executive_kpis(
    customer_360: pd.DataFrame,
    cohort_long: pd.DataFrame,
    churn_comparison: pd.DataFrame,
    clv_comparison: pd.DataFrame,
    campaign_summary: pd.DataFrame,
) -> pd.DataFrame:
    active = customer_360["frequency_26w"].gt(0)
    high_risk = customer_360["risk_band"].isin(["High", "Critical"])
    # Just grab any recent cohort for KPI purposes
    recent_cohorts = cohort_long[cohort_long["cohort_index"] == 3]
    champion_churn = churn_comparison.iloc[0]
    champion_clv = clv_comparison.iloc[0]
    values = [
        ("Households", customer_360["customer_id"].nunique(), "count"),
        ("Active Households 26W", int(active.sum()), "count"),
        ("Net Sales 26W", customer_360["monetary_26w"].sum(), "USD"),
        ("Predicted CLV 26W", customer_360["predicted_clv_26w"].sum(), "USD"),
        ("High/Critical Risk Households", int(high_risk.sum()), "count"),
        (
            "Revenue at Risk",
            customer_360.loc[high_risk, "monetary_26w"].sum(),
            "USD",
        ),
        (
            "Average Churn Probability",
            customer_360["churn_probability"].mean(),
            "percent",
        ),
        (
            "Average Cohort Retention",
            recent_cohorts["retention_rate"].mean() if len(recent_cohorts) > 0 else 0,
            "percent",
        ),
        ("Churn ROC-AUC", champion_churn["roc_auc"], "decimal"),
        ("Churn PR-AUC", champion_churn["pr_auc"], "decimal"),
        ("Lift at Top 10%", champion_churn["lift_at_10pct"], "multiple"),
        ("CLV Test MAE", champion_clv["mae"], "USD"),
        ("CLV Test R2", champion_clv["r2"], "decimal"),
        (
            "Campaign Budget Allocated",
            campaign_summary["allocated_budget"].sum(),
            "USD",
        ),
        (
            "Expected Incremental Margin",
            campaign_summary["expected_incremental_margin"].sum(),
            "USD",
        ),
    ]
    return pd.DataFrame(values, columns=["kpi", "value", "format"])


def run_pipeline(use_synthetic: bool = False, seed: int = CONFIG.seed) -> dict[str, object]:
    ensure_directories(PROJECT_ROOT)
    
    if use_synthetic:
        logger.warning("Using synthetic data generation for local development/testing ONLY.")
        logger.warning("Synthetic data is not used for reported portfolio results.")
        generated = generate_all(seed)
        # Adapt synthetic data strictly to map to the real Dunnhumby names to avoid breaking the pipeline downstream
        raise NotImplementedError("Synthetic adapter to Dunnhumby schema not implemented. Please use real data.")

    # 1. Ingestion
    logger.info("Loading Dunnhumby data")
    try:
        raw_data = load_dunnhumby_data(CONFIG.raw_dir)
    except FileNotFoundError as e:
        logger.error(str(e))
        logger.error("Please ensure the official Dunnhumby dataset is placed in Data/Raw/")
        sys.exit(1)

    # 2. Data Quality & Cleaning
    logger.info("Generating Data Quality Report")
    quality_report = generate_data_quality_report(
        raw_data["transaction_data"],
        raw_data["hh_demographic"],
        raw_data["product"],
        raw_data["campaign_desc"],
        raw_data["coupon"],
        raw_data["coupon_redempt"]
    )
    
    logger.info("Cleaning data based on exclusion rules")
    clean_data, exclusion_report = clean_dunnhumby_data(raw_data)
    
    # Extract specific tables for ease of use
    transactions = clean_data["transaction_data"]
    demographics = clean_data["hh_demographic"]
    campaigns = clean_data["campaign_table"]
    coupons = clean_data["coupon"]
    coupon_redemptions = clean_data["coupon_redempt"]
    
    # 3. SQL Analytics
    logger.info("Calculating Cohort Retention via SQL")
    cohort_long, cohort_matrix = calculate_cohort_retention_sql(transactions)
    
    logger.info("Calculating RFM Scores via SQL")
    rfm = calculate_rfm_sql(transactions, pd.Timestamp(CONFIG.production_cutoff))

    # 4. Modeling
    churn = train_churn_models(
        transactions, demographics, campaigns, coupons, coupon_redemptions
    )
    clv = train_clv_models(
        transactions, demographics, campaigns, coupons, coupon_redemptions
    )

    # 5. Snapshots and Explainability
    production_snapshot = build_customer_snapshot(
        transactions, demographics, campaigns, coupons, coupon_redemptions,
        cutoff=CONFIG.production_cutoff
    )
    
    shap_global, shap_local, shap_metadata = calculate_shap_outputs(
        churn.model,
        production_snapshot,
        churn.train_frame,
    )
    drift = build_drift_report(churn.test_frame, production_snapshot)
    
    # 6. Campaign Decision Engine
    campaign_targets, campaign_summary = recommend_campaigns(
        production_snapshot,
        rfm,
        clv.production_scored,
        churn.production_scored,
    )
    
    # 7. Customer 360
    customer_360 = build_customer_360(
        production_snapshot,
        rfm,
        clv.production_scored,
        churn.production_scored,
        campaign_targets,
    )
    segment_summary = summarize_segments(customer_360)
    executive_kpis = _executive_kpis(
        customer_360,
        cohort_long,
        churn.comparison,
        clv.comparison,
        campaign_summary,
    )
    
    # 8. Statistical Analysis
    stats_report = run_statistical_analysis(customer_360)

    # Output Artifacts
    processed_tables = {
        "customer_snapshot_features": production_snapshot,
        "rfm_scores": rfm,
        "cohort_retention_long": cohort_long,
        "cohort_retention_matrix": cohort_matrix,
        "churn_model_comparison": churn.comparison,
        "churn_test_predictions": churn.test_scored,
        "churn_predictions": churn.production_scored,
        "churn_calibration": churn.calibration,
        "churn_lift_curve": churn.lift,
        "fairness_audit": churn.fairness,
        "clv_model_comparison": clv.comparison,
        "clv_test_predictions": clv.test_scored,
        "clv_predictions": clv.production_scored,
        "shap_global_importance": shap_global,
        "shap_local_explanations": shap_local,
        "drift_monitoring": drift,
        "campaign_targets": campaign_targets,
        "campaign_summary": campaign_summary,
        "customer_360": customer_360,
        "segment_summary": segment_summary,
        "executive_kpis": executive_kpis,
        "data_quality_report": quality_report,
        "exclusion_report": exclusion_report,
        "statistical_analysis_report": stats_report,
    }
    
    for name, frame in processed_tables.items():
        write_csv(frame, CONFIG.processed_dir / f"{name}.csv")

    joblib.dump(
        {
            "model": churn.model,
            "features": FEATURE_COLUMNS,
            "threshold": churn.threshold,
            "snapshot_date": CONFIG.production_cutoff,
        },
        CONFIG.model_dir / "churn_champion.joblib",
        compress=3,
    )
    joblib.dump(
        {
            "model": clv.model,
            "features": FEATURE_COLUMNS,
            "snapshot_date": CONFIG.production_cutoff,
        },
        CONFIG.model_dir / "clv_champion.joblib",
        compress=3,
    )
    metadata = {
        "project": "Customer Intelligence, CLV & Churn Prediction Platform",
        "company": CONFIG.company_name,
        "seed": seed,
        "data_period": [CONFIG.data_start, CONFIG.data_end],
        "production_snapshot": CONFIG.production_cutoff,
        "churn_horizon_days": CONFIG.churn_horizon_days,
        "clv_horizon_weeks": CONFIG.clv_horizon_weeks,
        "churn_champion": str(churn.comparison.iloc[0]["model"]),
        "clv_champion": str(clv.comparison.iloc[0]["model"]),
        "churn_threshold": churn.threshold,
        "feature_columns": FEATURE_COLUMNS,
        "explainability": shap_metadata,
        "python_version": platform.python_version(),
        "sklearn_version": sklearn.__version__,
        "raw_rows": {name: len(frame) for name, frame in raw_data.items()},
    }
    write_json(metadata, CONFIG.model_dir / "model_metadata.json")
    
    # Rebuild SQLite Database for reporting
    build_sqlite_database(
        PROJECT_ROOT / "SQL" / "customer_intelligence.db",
        raw_data,
        {
            "customer_360": customer_360,
            "rfm_scores": rfm,
            "cohort_retention_long": cohort_long,
            "campaign_targets": campaign_targets,
            "executive_kpis": executive_kpis,
        },
    )
    
    return {
        "raw": raw_data,
        "processed": processed_tables,
        "metadata": metadata,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the customer intelligence platform.")
    parser.add_argument("--synthetic", action="store_true", help="Use legacy synthetic data generation")
    parser.add_argument("--seed", type=int, default=CONFIG.seed)
    args = parser.parse_args()
    
    # Configure logging
    logging.basicConfig(level=logging.INFO)
    
    outputs = run_pipeline(use_synthetic=args.synthetic, seed=args.seed)
    print(
        f"Pipeline complete: {len(outputs['raw'])} raw tables, "
        f"{len(outputs['processed'])} processed tables."
    )


if __name__ == "__main__":
    sys.exit(main())
