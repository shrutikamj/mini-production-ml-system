
import os
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    average_precision_score,
    f1_score,
    recall_score,
    precision_score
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

ARTIFACT_DIR = os.path.join(
    PROJECT_DIR,
    "artifacts"
)

os.makedirs(ARTIFACT_DIR, exist_ok=True)


# Feature and target definitions
FEATURES = [
    "Recency",
    "Frequency",
    "Monetary",
    "AvgOrderValue"
]

TARGET = "Churn"


def load_and_split_data():
    """Load customer features and create chronological partitions."""

    if not os.path.exists(FEATURE_PATH):
        raise FileNotFoundError(
            f"Feature dataset not found: {FEATURE_PATH}. "
            "Run the data pipeline first."
        )

    model_data = pd.read_csv(FEATURE_PATH)

    required_columns = FEATURES + [TARGET, "SnapshotDate"]

    missing = [
        column for column in required_columns
        if column not in model_data.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    model_data["SnapshotDate"] = pd.to_datetime(
        model_data["SnapshotDate"]
    )

    # Same temporal partitions as the assignment notebook
    train = model_data[
        model_data["SnapshotDate"] <= "2010-12-01"
    ].copy()

    validation = model_data[
        model_data["SnapshotDate"].isin(
            pd.to_datetime([
                "2011-04-01",
                "2011-05-01"
            ])
        )
    ].copy()

    test = model_data[
        model_data["SnapshotDate"] == "2011-09-01"
    ].copy()

    if train.empty or validation.empty or test.empty:
        raise ValueError(
            "One or more temporal data partitions are empty."
        )

    # Verify temporal separation of prediction-label windows
    train_end = train["SnapshotDate"].max()
    val_start = validation["SnapshotDate"].min()
    val_end = validation["SnapshotDate"].max()
    test_start = test["SnapshotDate"].min()

    train_label_end = train_end + pd.Timedelta(days=90)
    val_label_end = val_end + pd.Timedelta(days=90)

    assert train_label_end <= val_start
    assert val_label_end <= test_start

    return train, validation, test


def build_models():
    """Create the three model pipelines used in the notebook."""

    baseline = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", DummyClassifier(strategy="prior"))
    ])

    logistic = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(max_iter=1000))
    ])

    random_forest = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestClassifier(
            n_estimators=150,
            min_samples_leaf=5,
            random_state=42,
            n_jobs=-1
        ))
    ])

    return {
        "Baseline": baseline,
        "Logistic Regression": logistic,
        "Random Forest": random_forest
    }


def evaluate_validation(models, X_val, y_val):
    """Compare models using validation data."""

    results = []

    for name, model in models.items():

        predictions = model.predict(X_val)
        probabilities = model.predict_proba(X_val)[:, 1]

        results.append({
            "Model": name,
            "PR-AUC": average_precision_score(
                y_val, probabilities
            ),
            "F1-Macro": f1_score(
                y_val, predictions, average="macro"
            ),
            "Recall": recall_score(
                y_val, predictions
            ),
            "Precision": precision_score(
                y_val,
                predictions,
                zero_division=0
            )
        })

    return pd.DataFrame(results).round(4)


def optimize_threshold(model, X_val, y_val):
    """Select the threshold maximizing validation macro F1."""

    probabilities = model.predict_proba(X_val)[:, 1]

    thresholds = np.arange(0.10, 0.91, 0.01)

    scores = [
        f1_score(
            y_val,
            (probabilities >= threshold).astype(int),
            average="macro"
        )
        for threshold in thresholds
    ]

    best_threshold = float(
        thresholds[np.argmax(scores)]
    )

    return best_threshold, float(max(scores))


def train_and_save():
    """Train models, compare validation performance and save artifacts."""

    train, validation, test = load_and_split_data()

    X_train = train[FEATURES]
    y_train = train[TARGET]

    X_val = validation[FEATURES]
    y_val = validation[TARGET]

    print("Training records:", len(train))
    print("Validation records:", len(validation))
    print("Test records:", len(test))

    # Calculate training-derived feature limits for reporting
    feature_limits = {
        feature: float(X_train[feature].quantile(0.999))
        for feature in FEATURES
    }

    print("\nTraining-derived feature limits:")
    for feature, limit in feature_limits.items():
        print(f"{feature}: {limit:.4f}")

    # Build and fit models
    models = build_models()

    for name, model in models.items():
        model.fit(X_train, y_train)
        print(f"{name} trained successfully.")

    # Compare validation performance
    results_df = evaluate_validation(
        models,
        X_val,
        y_val
    )

    print("\nVALIDATION MODEL COMPARISON")
    print(results_df.sort_values(
        "PR-AUC",
        ascending=False
    ).to_string(index=False))

    # Optimize threshold using Logistic Regression validation probabilities
    logistic = models["Logistic Regression"]

    best_threshold, best_f1 = optimize_threshold(
        logistic,
        X_val,
        y_val
    )

    print("\nSelected threshold:", round(best_threshold, 2))
    print("Validation F1-Macro:", round(best_f1, 4))

    # Save selected model artifact in the same format as the notebook
    joblib.dump(
        {
            "model": logistic,
            "threshold": best_threshold,
            "features": FEATURES
        },
        os.path.join(
            ARTIFACT_DIR,
            "churn_model.joblib"
        )
    )

    # Save validation model comparison
    results_df.to_csv(
        os.path.join(
            ARTIFACT_DIR,
            "model_comparison.csv"
        ),
        index=False
    )

    print("\nModel artifacts saved successfully.")
    print("Saved: artifacts/churn_model.joblib")
    print("Saved: artifacts/model_comparison.csv")

    return logistic, best_threshold, results_df


if __name__ == "__main__":
    train_and_save()
