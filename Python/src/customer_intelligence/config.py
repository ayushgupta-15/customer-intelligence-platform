from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]


@dataclass(frozen=True)
class ProjectConfig:
    seed: int = 20260727
    company_name: str = "Dunnhumby Retail"
    currency: str = "USD"
    # Dunnhumby epoch for converting day integers to timestamps
    dunnhumby_epoch: str = "2018-01-01"
    
    data_start: str = "2018-01-01"
    data_end: str = "2019-12-12"  # Approx Day 711
    production_cutoff: str = "2019-09-12"  # Leaves 90 days for churn
    
    feature_window_weeks: int = 26
    churn_horizon_days: int = 90
    clv_horizon_weeks: int = 26
    campaign_budget: float = 50_000.0
    assume_all_consented: bool = True

    @property
    def raw_dir(self) -> Path:
        return PROJECT_ROOT / "Data" / "Raw"

    @property
    def processed_dir(self) -> Path:
        return PROJECT_ROOT / "Data" / "Processed"

    @property
    def model_dir(self) -> Path:
        return PROJECT_ROOT / "Models"

    @property
    def image_dir(self) -> Path:
        return PROJECT_ROOT / "Images"

    @property
    def report_dir(self) -> Path:
        return PROJECT_ROOT / "Reports"


CONFIG = ProjectConfig()


FEATURE_COLUMNS = [
    "recency_days",
    "frequency_26w",
    "monetary_26w",
    "avg_basket_value_26w",
    "discount_rate_26w",
    "category_diversity_26w",
    "avg_purchase_interval_days",
    "campaign_exposure_26w",
    "coupon_exposure_26w",
    "coupon_redemptions_26w",
    "coupon_redemption_rate_26w",
    "tenure_days",
    "consent_flag",
]

