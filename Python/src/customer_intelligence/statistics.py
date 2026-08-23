from __future__ import annotations

import logging

import pandas as pd
from scipy.stats import f_oneway, pearsonr, ttest_ind

logger = logging.getLogger(__name__)


def run_statistical_analysis(customer_360: pd.DataFrame) -> pd.DataFrame:
    """
    Runs observational statistical analyses on the available data.
    Does NOT claim causality.
    """
    logger.info("Running Statistical Analysis")
    results = []

    # 1. Retention (Churn Probability) differences across RFM segments
    # One-way ANOVA
    if "rfm_segment" in customer_360.columns and "churn_probability" in customer_360.columns:
        segments = customer_360["rfm_segment"].unique()
        groups = [
            customer_360[customer_360["rfm_segment"] == seg]["churn_probability"].dropna()
            for seg in segments
        ]
        # Filter out empty groups
        groups = [g for g in groups if len(g) > 10]
        if len(groups) > 1:
            stat, pval = f_oneway(*groups)
            results.append(
                {
                    "analysis": "ANOVA: Churn Probability across RFM Segments",
                    "sample_size": sum(len(g) for g in groups),
                    "statistic": float(stat),
                    "p_value": float(pval),
                    "effect_size": None,
                    "insight": "Significant difference in expected churn risk based on RFM behavior" if pval < 0.05 else "No significant difference",
                }
            )

    # 2. Coupon Redemption vs Future Churn Probability
    # T-test: Redeemed any coupons vs None
    if "coupon_redemptions_26w" in customer_360.columns and "churn_probability" in customer_360.columns:
        redeemed = customer_360[customer_360["coupon_redemptions_26w"] > 0]["churn_probability"].dropna()
        no_redempt = customer_360[customer_360["coupon_redemptions_26w"] == 0]["churn_probability"].dropna()
        if len(redeemed) > 30 and len(no_redempt) > 30:
            stat, pval = ttest_ind(redeemed, no_redempt, equal_var=False)
            diff = float(redeemed.mean() - no_redempt.mean())
            results.append(
                {
                    "analysis": "T-Test: Churn Risk (Coupon Redeemers vs Non-Redeemers)",
                    "sample_size": len(redeemed) + len(no_redempt),
                    "statistic": float(stat),
                    "p_value": float(pval),
                    "effect_size": diff,  # absolute difference in probability
                    "insight": "Coupon redeemers have lower churn risk" if diff < 0 and pval < 0.05 else "No significant reduction in risk",
                }
            )

    # 3. Campaign Exposure vs CLV
    # Correlation
    if "campaign_exposure_26w" in customer_360.columns and "predicted_clv_26w" in customer_360.columns:
        valid = customer_360.dropna(subset=["campaign_exposure_26w", "predicted_clv_26w"])
        if len(valid) > 2:
            corr, pval = pearsonr(valid["campaign_exposure_26w"], valid["predicted_clv_26w"])
            results.append(
                {
                    "analysis": "Pearson Correlation: Campaign Exposure vs Predicted CLV",
                    "sample_size": len(valid),
                    "statistic": float(corr),
                    "p_value": float(pval),
                    "effect_size": float(corr),
                    "insight": "Positive association between campaign exposure and CLV" if corr > 0 and pval < 0.05 else "No strong association",
                }
            )

    return pd.DataFrame(results)
