from __future__ import annotations

import logging

import pandas as pd

logger = logging.getLogger(__name__)


def generate_data_quality_report(
    transactions: pd.DataFrame,
    demographics: pd.DataFrame,
    products: pd.DataFrame,
    campaign_desc: pd.DataFrame,
    coupons: pd.DataFrame,
    coupon_redemptions: pd.DataFrame,
) -> pd.DataFrame:
    """
    Generates a data quality report checking for duplicates, nulls, and anomalies.
    Does NOT filter the data, just reports on it.
    """
    checks = []

    # 1. Primary Key Nulls
    checks.append(
        (
            "transactions_missing_household",
            transactions["household_key"].isnull().sum() == 0,
            "No null household_key in transactions",
        )
    )
    checks.append(
        (
            "products_missing_id",
            products["product_id"].isnull().sum() == 0,
            "No null product_id in products",
        )
    )

    # 2. Duplicate Check
    # Baskets might have duplicate product_id if scanned twice.
    dup_trans = transactions.duplicated(subset=["basket_id", "product_id"]).sum()
    checks.append(
        (
            "duplicate_products_in_basket",
            dup_trans == 0,
            f"Found {dup_trans} duplicate product scans within baskets",
        )
    )

    # 3. Negative Quantities or Sales
    neg_qty = (transactions["quantity"] < 0).sum()
    neg_sales = (transactions["sales_value"] < 0).sum()
    checks.append(
        (
            "negative_quantities",
            neg_qty == 0,
            f"Found {neg_qty} rows with negative quantity (returns/adjustments)",
        )
    )
    checks.append(
        (
            "negative_sales",
            neg_sales == 0,
            f"Found {neg_sales} rows with negative sales value",
        )
    )

    # 4. Invalid Dates
    checks.append(
        (
            "valid_transaction_days",
            (transactions["day"] > 0).all(),
            "All transaction days are > 0",
        )
    )

    # 5. Referential Integrity (Transactions -> Demographics)
    # Note: Not all households in transactions have demographics.
    hh_with_demo = transactions["household_key"].isin(demographics["household_key"]).mean()
    checks.append(
        (
            "transaction_demographic_coverage",
            hh_with_demo > 0.5,
            f"{(hh_with_demo*100):.1f}% of transaction rows have demographics",
        )
    )

    return pd.DataFrame(
        {
            "check_name": [name for name, _, _ in checks],
            "status": ["PASS" if passed else "WARN/FAIL" for _, passed, _ in checks],
            "details": [details for _, _, details in checks],
        }
    )


def clean_dunnhumby_data(data: dict[str, pd.DataFrame]) -> tuple[dict[str, pd.DataFrame], pd.DataFrame]:
    """
    Applies filtering decisions to the dunnhumby data.
    Documents all exclusions in an exclusion report.
    """
    exclusions = []
    
    transactions = data["transaction_data"]
    initial_rows = len(transactions)
    
    # Exclude zero or negative sales (returns/voids) for standard CLV calculations,
    # or keep them if they are genuine returns. Usually for CLV we sum net sales.
    # Let's just exclude negative quantities if they are anomalous, but keep 0.
    valid_trans = transactions[transactions["quantity"] > 0].copy()
    qty_removed = initial_rows - len(valid_trans)
    exclusions.append({
        "table": "transaction_data",
        "filter": "quantity <= 0",
        "rows_before": initial_rows,
        "rows_removed": qty_removed,
        "rows_after": len(valid_trans),
        "reason": "Remove returns and voids for net purchase modeling"
    })
    
    # Exclude unknown products
    initial_trans2 = len(valid_trans)
    valid_trans = valid_trans[valid_trans["product_id"].isin(data["product"]["product_id"])]
    prod_removed = initial_trans2 - len(valid_trans)
    exclusions.append({
        "table": "transaction_data",
        "filter": "product_id not in products table",
        "rows_before": initial_trans2,
        "rows_removed": prod_removed,
        "rows_after": len(valid_trans),
        "reason": "Ensure referential integrity for product joins"
    })
    
    data["transaction_data"] = valid_trans
    exclusion_report = pd.DataFrame(exclusions)
    
    return data, exclusion_report
