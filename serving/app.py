
import logging
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, ConfigDict

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Locate the serialized model artifact
MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "artifacts"
    / "churn_model.joblib"
)

# Initialize model variables
model = None
threshold = 0.54
features = [
    "Recency",
    "Frequency",
    "Monetary",
    "AvgOrderValue"
]

# Safely load the model artifact
try:
    artifacts = joblib.load(MODEL_PATH)

    model = artifacts["model"]
    threshold = artifacts["threshold"]
    features = artifacts["features"]

    logger.info("Model artifact loaded successfully.")

except Exception:
    logger.exception("Model artifact could not be loaded.")
    model = None


app = FastAPI(title="Customer Churn Prediction API")


# Validate customer input using training-derived limits
class CustomerData(BaseModel):

    model_config = ConfigDict(allow_inf_nan=False)

    Recency: int = Field(ge=0, le=179)
    Frequency: int = Field(ge=1, le=57)
    Monetary: float = Field(gt=0, le=84662.6454)
    AvgOrderValue: float = Field(gt=0, le=6958.1700)


# Health check endpoint
@app.get("/health")
def health():

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model unavailable"
        )

    return {
        "status": "healthy",
        "model_loaded": True
    }


# Customer churn prediction endpoint
@app.post("/predict")
def predict(data: CustomerData):

    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model unavailable"
        )

    try:
        input_data = pd.DataFrame(
            [data.model_dump()],
            columns=features
        )

        probability = float(
            model.predict_proba(input_data)[0][1]
        )

        prediction = int(probability >= threshold)

        return {
            "churn_prediction": prediction,
            "churn_probability": round(probability, 4),
            "threshold": threshold,
            "status": (
                "Churn Risk" if prediction == 1 else "Active"
            )
        }

    except Exception:
        logger.exception("Prediction failed.")

        raise HTTPException(
            status_code=500,
            detail="Prediction failed due to an internal error"
        )
