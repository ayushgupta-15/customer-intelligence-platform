from __future__ import annotations

import logging
from pathlib import Path

import pandas as pd

from .config import CONFIG

logger = logging.getLogger(__name__)

EXPECTED_FILES = {
    "transaction_data.csv": [
        "household_key",
        "BASKET_ID",
        "DAY",
        "PRODUCT_ID",
        "QUANTITY",
        "SALES_VALUE",
        "STORE_ID",
        "RETAIL_DISC",
        "TRANS_TIME",
        "WEEK_NO",
        "COUPON_DISC",
        "COUPON_MATCH_DISC",
    ],
    "hh_demographic.csv": [
        "AGE_DESC",
        "MARITAL_STATUS_CODE",
        "INCOME_DESC",
        "HOMEOWNER_DESC",
        "HH_COMP_DESC",
        "HOUSEHOLD_SIZE_DESC",
        "KID_CATEGORY_DESC",
        "household_key",
    ],
    "product.csv": [
        "PRODUCT_ID",
        "MANUFACTURER",
        "DEPARTMENT",
        "BRAND",
        "COMMODITY_DESC",
        "SUB_COMMODITY_DESC",
        "CURR_SIZE_OF_PRODUCT",
    ],
    "campaign_table.csv": ["DESCRIPTION", "CAMPAIGN", "household_key"],
    "campaign_desc.csv": ["DESCRIPTION", "CAMPAIGN", "START_DAY", "END_DAY"],
    "coupon.csv": ["COUPON_UPC", "PRODUCT_ID", "CAMPAIGN"],
    "coupon_redempt.csv": ["household_key", "DAY", "COUPON_UPC", "CAMPAIGN"],
}


def _validate_file(file_path: Path, expected_columns: list[str]) -> pd.DataFrame:
    if not file_path.exists():
        raise FileNotFoundError(f"Missing required dataset file: {file_path}")
    
    # Read just the header to check columns first
    header = pd.read_csv(file_path, nrows=0)
    missing_cols = [col for col in expected_columns if col not in header.columns]
    if missing_cols:
        raise ValueError(
            f"File {file_path.name} is missing expected columns: {missing_cols}"
        )
        
    return pd.read_csv(file_path)


def load_dunnhumby_data(raw_dir: Path) -> dict[str, pd.DataFrame]:
    """
    Loads and validates the real Dunnhumby dataset.
    Raises errors if the data is missing or malformed.
    """
    logger.info(f"Loading Dunnhumby dataset from {raw_dir}")
    data = {}
    for filename, expected_cols in EXPECTED_FILES.items():
        file_path = raw_dir / filename
        try:
            df = _validate_file(file_path, expected_cols)
            # Standardize column names to lowercase for easier downstream processing
            df.columns = [col.lower() for col in df.columns]
            data[filename.replace(".csv", "")] = df
        except Exception as e:
            logger.error(f"Validation failed for {filename}: {e}")
            raise

    # Map DAYS to actual timestamps based on DUNNHUMBY_EPOCH
    epoch = pd.Timestamp(CONFIG.dunnhumby_epoch)
    
    if "day" in data["transaction_data"].columns:
        data["transaction_data"]["timestamp"] = epoch + pd.to_timedelta(
            data["transaction_data"]["day"] - 1, unit="D"
        )
    
    if "day" in data["coupon_redempt"].columns:
        data["coupon_redempt"]["timestamp"] = epoch + pd.to_timedelta(
            data["coupon_redempt"]["day"] - 1, unit="D"
        )
        
    if "campaign_desc" in data:
        data["campaign_desc"]["start_timestamp"] = epoch + pd.to_timedelta(
            data["campaign_desc"]["start_day"] - 1, unit="D"
        )
        data["campaign_desc"]["end_timestamp"] = epoch + pd.to_timedelta(
            data["campaign_desc"]["end_day"] - 1, unit="D"
        )
        
    return data
