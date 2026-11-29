
import os
import json
import joblib
import pandas as pd

from sklearn.metrics import (
    average_precision_score,
    f1_score,
    recall_score,
    precision_score,
    confusion_matrix,
    classification_report
)


# Project paths
PROJECT_DIR = os.path.dirname(
    os.path.dirname(os.path.abspath(__file__))
)

FEATURE_PATH = os.path.join(
    PROJECT_DIR,
    "data",
    "processed",
    "customer_churn_features.csv"
)

MODEL_PATH = os.path.join(
    PROJECT_DIR,
    "artifacts",
    "churn_model.joblib"
)

RESULTS_DIR = os.path.join(
    PROJECT_DIR,
    "artifacts"
)


def evaluate_model():
    """Evaluate the saved model on the held-out September 2011 test set."""

    if not os.path.exists(FEATURE_PATH):
        raise FileNotFoundError(
            f"Feature dataset not found: {FEATURE_PATH}"
        )

    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model artifact not found: {MODEL_PATH}. "
            "Run src/train.py first."
        )

    # Load test data
    model_data = pd.read_csv(FEATURE_PATH)

    model_data["SnapshotDate"] = pd.to_datetime(
        model_data["SnapshotDate"]
    )

    test = model_data[
        model_data["SnapshotDate"] == "2011-09-01"
    ].copy()

    if test.empty:
        raise ValueError(
            "September 2011 test observations were not found."
        )

    # Load serialized model artifact
    artifacts = joblib.load(MODEL_PATH)

    model = artifacts["model"]
    threshold = artifacts["threshold"]
    features = artifacts["features"]

    X_test = test[features]
    y_test = test["Churn"]

    # Generate probabilities and predictions
    probabilities = model.predict_proba(X_test)[:, 1]

    predictions = (
        probabilities >= threshold
    ).astype(int)

    # Calculate evaluation metrics
    results = {
        "Test_Observations": int(len(test)),
        "Threshold": float(threshold),
        "PR_AUC": float(
            average_precision_score(y_test, probabilities)
        ),
        "F1_Macro": float(
            f1_score(y_test, predictions, average="macro")
        ),
        "Recall": float(
            recall_score(y_test, predictions)
        ),
        "Precision": float(
            precision_score(
                y_test,
                predictions,
                zero_division=0
            )
        )
    }

    # Confusion matrix
    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    matrix_df = pd.DataFrame(
        matrix,
        index=["Actual_Non_Churn", "Actual_Churn"],
        columns=["Predicted_Non_Churn", "Predicted_Churn"]
    )

    # Classification report
    report = classification_report(
        y_test,
        predictions,
        zero_division=0,
        output_dict=True
    )

    # Display results
    print("FINAL TEST RESULTS")
    print("=" * 40)

    for metric, value in results.items():
        print(f"{metric}: {value}")

    print("\nConfusion Matrix:")
    print(matrix_df)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        zero_division=0
    ))

    # Save evaluation outputs
    with open(
        os.path.join(RESULTS_DIR, "evaluation_metrics.json"),
        "w"
    ) as file:
        json.dump(results, file, indent=4)

    matrix_df.to_csv(
        os.path.join(RESULTS_DIR, "confusion_matrix.csv")
    )

    pd.DataFrame(report).transpose().to_csv(
        os.path.join(RESULTS_DIR, "classification_report.csv")
    )

    print("\nEvaluation completed successfully.")
    print("Results saved in artifacts/")

    return results, matrix_df, report


if __name__ == "__main__":
    evaluate_model()
