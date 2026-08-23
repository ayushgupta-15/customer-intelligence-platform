import datetime
import platform
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_DIR = BASE_DIR / "Models"
MODEL_METADATA: dict[str, Any] = {}

app = FastAPI(
    title="Customer Intelligence API",
    description="Real-time inference API for churn prediction and CLV forecasting.",
    version="2.0.0",
)

CHURN_MODEL: Any = None
CLV_MODEL: Any = None
CHURN_THRESHOLD: float = 0.5


class CustomerFeatures(BaseModel):
    recency_days: float = Field(ge=0)
    frequency_26w: float = Field(ge=0)
    monetary_26w: float = Field(ge=0)
    avg_basket_value_26w: float = Field(ge=0)
    discount_rate_26w: float = Field(ge=0, le=1)
    category_diversity_26w: float = Field(ge=0)
    avg_purchase_interval_days: float = Field(ge=0)
    campaign_exposure_26w: float = Field(ge=0)
    coupon_exposure_26w: float = Field(ge=0)
    coupon_redemptions_26w: float = Field(ge=0)
    coupon_redemption_rate_26w: float = Field(ge=0, le=1)
    tenure_days: float = Field(ge=0)
    consent_flag: float = Field(ge=0, le=1)

    model_config = {
        "json_schema_extra": {
            "example": {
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
        }
    }


class PredictionResponse(BaseModel):
    timestamp: str
    churn_probability: float
    predicted_churn: bool
    predicted_clv_12m: float
    churn_risk_band: str
    clv_band: str


def _risk_band(probability: float) -> str:
    if probability > 0.72:
        return "Critical"
    elif probability > 0.55:
        return "High"
    elif probability > 0.35:
        return "Medium"
    return "Low"


def _clv_band(clv: float) -> str:
    if clv > 3000:
        return "Strategic"
    elif clv > 1500:
        return "High"
    elif clv > 500:
        return "Developing"
    return "Low"


@app.on_event("startup")
def load_models() -> None:
    global CHURN_MODEL, CLV_MODEL, CHURN_THRESHOLD, MODEL_METADATA
    try:
        import json
        with open(MODEL_DIR / "model_metadata.json") as f:
            MODEL_METADATA = json.load(f)
            
        churn_artifact = joblib.load(MODEL_DIR / "churn_champion.joblib")
        CHURN_MODEL = churn_artifact["model"]
        CHURN_THRESHOLD = churn_artifact["threshold"]
        clv_artifact = joblib.load(MODEL_DIR / "clv_champion.joblib")
        CLV_MODEL = clv_artifact["model"]
    except Exception as e:
        print(f"Failed to load models: {e}")


@app.get("/health")
def health_check() -> dict[str, str]:
    if CHURN_MODEL is None or CLV_MODEL is None:
        return {"status": "degraded", "message": "Models not loaded"}
    return {"status": "healthy"}


@app.get("/model-info")
def model_info() -> dict[str, Any]:
    return {
        "feature_count": len(CustomerFeatures.model_fields),
        "explainability_method": MODEL_METADATA.get("explainability", {}).get("method", "shap_permutation_explainer"),
    }


@app.post("/score", response_model=PredictionResponse)
def predict_customer(features: CustomerFeatures) -> PredictionResponse:
    if CHURN_MODEL is None or CLV_MODEL is None:
        raise HTTPException(status_code=503, detail="Models are not loaded.")

    feature_dict = features.model_dump()
    df = pd.DataFrame([feature_dict])

    churn_prob = float(CHURN_MODEL.predict_proba(df)[0, 1])
    predicted_clv = float(CLV_MODEL.predict(df)[0])

    return PredictionResponse(
        timestamp=datetime.datetime.now(datetime.timezone.utc).isoformat(),
        churn_probability=round(churn_prob, 4),
        predicted_churn=churn_prob >= CHURN_THRESHOLD,
        predicted_clv_12m=round(predicted_clv, 2),
        churn_risk_band=_risk_band(churn_prob),
        clv_band=_clv_band(predicted_clv),
    )
