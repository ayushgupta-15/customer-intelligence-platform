from __future__ import annotations

import sqlite3
from pathlib import Path

import pandas as pd


def build_sqlite_database(
    database_path: Path,
    raw_tables: dict[str, pd.DataFrame],
    processed_tables: dict[str, pd.DataFrame],
) -> None:
    database_path.parent.mkdir(parents=True, exist_ok=True)
    if database_path.exists():
        database_path.unlink()
    with sqlite3.connect(database_path) as connection:
        for name, frame in {**raw_tables, **processed_tables}.items():
            export = frame.copy()
            for column in export.select_dtypes(include=["datetime64[ns]"]).columns:
                export[column] = export[column].dt.strftime("%Y-%m-%d")
            export.to_sql(name, connection, if_exists="replace", index=False)
        connection.executescript(
            """

            CREATE INDEX IF NOT EXISTS idx_customer_360_customer
                ON customer_360(customer_id);

            DROP VIEW IF EXISTS vw_executive_customer_intelligence;
            CREATE VIEW vw_executive_customer_intelligence AS
            SELECT
                rfm_segment,
                risk_band,
                clv_band,
                COUNT(*) AS customers,
                SUM(monetary_26w) AS revenue_26w,
                SUM(predicted_clv_26w) AS predicted_clv_26w,
                AVG(churn_probability) AS avg_churn_probability,
                SUM(expected_incremental_margin) AS expected_incremental_margin
            FROM customer_360
            GROUP BY rfm_segment, risk_band, clv_band;

            DROP VIEW IF EXISTS vw_campaign_portfolio;
            CREATE VIEW vw_campaign_portfolio AS
            SELECT
                recommended_action,
                campaign_priority,
                COUNT(*) AS targeted_customers,
                SUM(allocated_budget) AS allocated_budget,
                SUM(expected_incremental_margin) AS expected_incremental_margin,
                AVG(expected_roi) AS average_expected_roi
            FROM campaign_targets
            WHERE selected_for_campaign = 1
            GROUP BY recommended_action, campaign_priority;
            """
        )


def query_scalar(database_path: Path, query: str) -> float:
    with sqlite3.connect(database_path) as connection:
        row = connection.execute(query).fetchone()
    if row is None or row[0] is None:
        return 0.0
    return float(row[0])

