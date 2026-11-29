
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI
from pydantic import BaseModel, Field, ConfigDict

# Load serialized model
MODEL_PATH = (
    Path(__file__).resolve().parents[1]
    / "artifacts" / "churn_model.joblib"
)

artifacts = joblib.load(MODEL_PATH)

model = artifacts["model"]
threshold = artifacts["threshold"]
features = artifacts["features"]

app = FastAPI(title="Customer Churn Prediction API")

# Define and validate customer input using training-based limits

class CustomerData(BaseModel):

    model_config = ConfigDict(allow_inf_nan=False)

    Recency: int = Field(ge=0, le=179)
    Frequency: int = Field(ge=1, le=57)
    Monetary: float = Field(gt=0, le=84662.6454)
    AvgOrderValue: float = Field(gt=0, le=6958.1700)


# Health check endpoint
@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }

# Customer churn prediction endpoint
@app.post("/predict")
def predict(data: CustomerData):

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
        "status": "Churn Risk" if prediction == 1 else "Active"
    }
