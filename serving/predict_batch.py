
import os
import time
import argparse
import logging
import joblib
import numpy as np
import pandas as pd

from pathlib import Path

# 1. Project paths
BASE_DIR = Path(__file__).resolve().parents[1]
MODEL_PATH = BASE_DIR / "artifacts" / "churn_model.joblib"
LOG_DIR = BASE_DIR / "logs"
LOG_DIR.mkdir(exist_ok=True)

# 2. Configure logging
logging.basicConfig(
    filename=LOG_DIR / "batch_inference.log",
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s"
)

# 3. Load serialized model
artifacts = joblib.load(MODEL_PATH)

model = artifacts["model"]
threshold = artifacts["threshold"]
features = artifacts["features"]

# Training-derived upper validation limits
UPPER_LIMITS = {
    "Recency": 179,
    "Frequency": 57,
    "Monetary": 84662.6454,
    "AvgOrderValue": 6958.1700
}


# 4. Batch prediction function
def predict_batch(input_path, output_path):

    start = time.perf_counter()

    try:
        # Read input CSV
        data = pd.read_csv(input_path)

        if data.empty:
            raise ValueError("Input CSV is empty")

        # Preserve customer identifiers
        if "Customer ID" in data.columns:
            record_ids = data["Customer ID"].copy()
        else:
            record_ids = pd.Series(
                [f"RECORD_{i+1}" for i in range(len(data))]
            )

        # Check required features
        missing = [f for f in features if f not in data.columns]

        if missing:
            raise ValueError(f"Missing features: {missing}")

        # Validate numeric features
        X = data[features].apply(
            pd.to_numeric, errors="coerce"
        )

        if X.isnull().any().any() or not np.isfinite(X).all().all():
            raise ValueError(
                "Missing, non-numeric or infinite feature values"
            )

        # Validate non-negative values
        if not (X >= 0).all().all():
            raise ValueError("Negative feature values detected")

        # Frequency must be at least 1
        if (X["Frequency"] < 1).any():
            raise ValueError("Frequency must be at least 1")

        # Frequency must contain integer values
        if not np.equal(
            X["Frequency"],
            X["Frequency"].round()
        ).all():
            raise ValueError("Frequency must contain integer values")

        # Monetary and AvgOrderValue must be positive
        if (X[["Monetary", "AvgOrderValue"]] <= 0).any().any():
            raise ValueError(
                "Monetary and AvgOrderValue must be positive"
            )

        # Enforce training-derived upper limits
        for feature, upper_limit in UPPER_LIMITS.items():

            if (X[feature] > upper_limit).any():
                raise ValueError(
                    f"{feature} exceeds maximum allowed value "
                    f"of {upper_limit}"
                )

        # Vectorized predictions
        probabilities = model.predict_proba(X)[:, 1]
        predictions = (probabilities >= threshold).astype(int)

        # Create output
        results = pd.DataFrame({
            "RecordID": record_ids.values,
            "Churn_Prediction": predictions,
            "Churn_Probability": probabilities.round(4),
            "Threshold": threshold,
            "Status": [
                "Churn Risk" if p == 1 else "Active"
                for p in predictions
            ]
        })

        # Save predictions
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        results.to_csv(output_path, index=False)

        elapsed = time.perf_counter() - start

        logging.info(
            "SUCCESS | Records: %d | Time: %.4f seconds",
            len(results), elapsed
        )

        print("BATCH INFERENCE SUCCESSFUL")
        print("Records processed:", len(results))
        print("Execution time:", round(elapsed, 4), "seconds")
        print("Output file:", output_path)
        print(results.head())

        return results

    except Exception as e:
        logging.exception("BATCH INFERENCE FAILED")
        print("BATCH INFERENCE FAILED")
        print("ERROR:", str(e))
        raise


# 5. Command-line interface
if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description="Customer Churn Batch Prediction"
    )

    parser.add_argument("--input", required=True)
    parser.add_argument("--output", required=True)

    args = parser.parse_args()

    predict_batch(args.input, args.output)

