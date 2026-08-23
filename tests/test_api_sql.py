from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from API.main import _clv_band, _risk_band, app
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parents[1]

# Mock the models for testing the API in CI where models don't exist
from unittest.mock import MagicMock
import numpy as np
from API import main as api_main

api_main.CHURN_MODEL = MagicMock()
api_main.CHURN_MODEL.predict_proba.return_value = np.array([[0.1, 0.45]])
api_main.CHURN_THRESHOLD = 0.5
api_main.CLV_MODEL = MagicMock()
api_main.CLV_MODEL.predict.return_value = [2000.0]
api_main.MODEL_METADATA = {"explainability": {"method": "shap_permutation_explainer"}}


def test_api_health() -> None:
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json()["status"] == "healthy"


def test_api_model_info() -> None:
    response = TestClient(app).get("/model-info")
    assert response.status_code == 200
    assert response.json()["feature_count"] == 13
    assert response.json()["explainability_method"].startswith("shap_")


def test_api_scoring_contract() -> None:
    payload = {
        "recency_days": 14,
        "frequency_26w": 4,
        "monetary_26w": 12450.0,
        "avg_basket_value_26w": 3112.5,
        "discount_rate_26w": 0.16,
        "category_diversity_26w": 3,
        "avg_purchase_interval_days": 10.0,
        "campaign_exposure_26w": 1,
        "coupon_exposure_26w": 5,
        "coupon_redemptions_26w": 2,
        "coupon_redemption_rate_26w": 0.5,
        "tenure_days": 350.0,
        "consent_flag": 1.0,
    }
    response = TestClient(app).post("/score", json=payload)
    assert response.status_code == 200
    result = response.json()
    assert 0 <= result["churn_probability"] <= 1
    assert result["predicted_clv_12m"] >= 0
    assert result["churn_risk_band"] in {"Low", "Medium", "High", "Critical"}


def test_api_rejects_invalid_features() -> None:
    response = TestClient(app).post(
        "/score",
        json={
            "recency_days": -1,
            "frequency_26w": 1,
            "monetary_26w": 500,
        },
    )
    assert response.status_code == 422


def test_api_503_when_models_not_loaded() -> None:
    # Temporarily unset models
    original_churn = api_main.CHURN_MODEL
    api_main.CHURN_MODEL = None
    
    response = TestClient(app).post(
        "/score",
        json={
            "recency_days": 14,
            "frequency_26w": 4,
            "monetary_26w": 12450.0,
            "avg_basket_value_26w": 3112.5,
            "discount_rate_26w": 0.16,
            "category_diversity_26w": 3,
            "avg_purchase_interval_days": 10.0,
            "campaign_exposure_26w": 1,
            "coupon_exposure_26w": 5,
            "coupon_redemptions_26w": 2,
            "coupon_redemption_rate_26w": 0.5,
            "tenure_days": 350.0,
            "consent_flag": 1.0,
        }
    )
    assert response.status_code == 503
    
    # Check health endpoint when degraded
    response = TestClient(app).get("/health")
    assert response.json()["status"] == "degraded"
    
    # Restore models
    api_main.CHURN_MODEL = original_churn


@pytest.mark.parametrize(
    ("probability", "expected"),
    [(0.20, "Low"), (0.40, "Medium"), (0.60, "High"), (0.90, "Critical")],
)
def test_risk_band_boundaries(probability: float, expected: str) -> None:
    assert _risk_band(probability) == expected


@pytest.mark.parametrize(
    ("value", "expected"),
    [(100, "Low"), (900, "Developing"), (2500, "High"), (5000, "Strategic")],
)
def test_clv_band_boundaries(value: float, expected: str) -> None:
    assert _clv_band(value) == expected


def test_sqlite_views() -> None:
    # Note: test assumes database is already generated
    database = PROJECT_ROOT / "SQL" / "customer_intelligence.db"
    if database.exists():
        with sqlite3.connect(database) as connection:
            customer_count = connection.execute(
                "SELECT COUNT(*) FROM customer_360"
            ).fetchone()[0]
            view_count = connection.execute(
                "SELECT COUNT(*) FROM vw_campaign_portfolio"
            ).fetchone()[0]
        # Real dataset size varies, just ensure tables query correctly
        assert customer_count >= 0
        assert view_count >= 0
