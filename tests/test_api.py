
import sys
from pathlib import Path

from fastapi.testclient import TestClient

# Add project root to Python path
PROJECT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_DIR))

import serving.app as api_module

client = TestClient(api_module.app)

VALID_CUSTOMER = {
    "Recency": 30,
    "Frequency": 5,
    "Monetary": 500.0,
    "AvgOrderValue": 100.0
}


def test_health_check():
    response = client.get("/health")
    assert response.status_code == 200


def test_valid_prediction():
    response = client.post(
        "/predict",
        json=VALID_CUSTOMER
    )

    assert response.status_code == 200
    assert "churn_prediction" in response.json()
    assert "churn_probability" in response.json()


def test_invalid_frequency():
    invalid_customer = {
        **VALID_CUSTOMER,
        "Frequency": 58
    }

    response = client.post(
        "/predict",
        json=invalid_customer
    )

    assert response.status_code == 422


def test_model_unavailable():
    original_model = api_module.model
    api_module.model = None

    try:
        health_response = client.get("/health")
        assert health_response.status_code == 503

        prediction_response = client.post(
            "/predict",
            json=VALID_CUSTOMER
        )
        assert prediction_response.status_code == 503

    finally:
        api_module.model = original_model


def test_prediction_after_model_restoration():
    response = client.post(
        "/predict",
        json=VALID_CUSTOMER
    )

    assert response.status_code == 200
