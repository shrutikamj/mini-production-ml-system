# Customer Churn Prediction – End-to-End MLOps System

## Executive Summary

This project implements an end-to-end Machine Learning Operations (MLOps) system for predicting customer churn using historical Online Retail II transaction data.

The objective is to transform a machine learning experiment into a structured, reproducible and deployable prediction system. The implementation covers data preprocessing, customer-level feature engineering, temporal data splitting, model development, model evaluation, threshold optimization, model serialization, online inference, batch prediction, performance profiling, reliability testing and feature drift monitoring.

A Logistic Regression model was selected as the final model following comparison with a Dummy Classifier baseline and a Random Forest model. The selected classification threshold is 0.54.

The project also implements a FastAPI prediction service with Pydantic input validation, model availability checks, exception handling and training-derived numerical input limits.

Operational evaluation includes API and batch performance profiling, robustness testing, service recovery testing and feature distribution monitoring using Population Stability Index (PSI) and Kolmogorov–Smirnov (KS) tests.

---

## 1. Business Problem

Customer churn represents the loss of customers who discontinue purchasing from a business.

Identifying customers who may stop purchasing enables businesses to investigate customer behaviour and consider appropriate retention strategies.

The objective of this project is to develop a binary classification system that predicts customer churn using historical purchasing behaviour.

### 1.1 Dataset

The project uses the Online Retail II transaction dataset.

The transaction data is transformed into customer-level features for supervised machine learning.

### 1.2 Feature Engineering

Four customer-level features are used:

| Feature | Description |
|---|---|
| Recency | Time elapsed since the customer's most recent purchase |
| Frequency | Number of purchases made by the customer |
| Monetary | Total monetary value of customer purchases |
| AvgOrderValue | Average order value |

The target variable represents customer churn.

Data cleaning, feature engineering and target construction are documented in the accompanying Jupyter notebook.

---

## 2. System Architecture

The following diagram illustrates the overall project workflow.

```mermaid
flowchart TD
    A["Online Retail II Dataset"] --> B["Data Cleaning"]
    B --> C["Customer Feature Engineering"]
    C --> D["Temporal Data Splitting"]
    D --> E["Preprocessing Pipeline"]
    E --> F["Model Development"]
    F --> G["Model Comparison and Evaluation"]
    G --> H["Threshold Optimization"]
    H --> I["Model Serialization"]
    I --> J["churn_model.joblib"]

    J --> K["FastAPI Prediction Service"]
    J --> L["Batch Inference"]

    K --> M["Input Validation"]
    M --> N["Churn Prediction"]
    L --> O["Batch Prediction Results"]

    K --> P["Performance and Reliability Monitoring"]
    L --> P
    C --> Q["Feature Drift Analysis"]
```

### 2.1 Major Components

| Component | Responsibility |
|---|---|
| Data processing | Cleaning and transforming transaction records |
| Feature engineering | Generating customer-level behavioural features |
| Model development | Training and comparing classification models |
| Model artifact | Persisting the selected model and inference information |
| FastAPI | Providing online prediction functionality |
| Batch inference | Processing multiple customer records |
| Monitoring | Evaluating latency, robustness, reliability and feature drift |

---

## 3. Model Development and Evaluation

### 3.1 Models Compared

Three classification approaches were evaluated:

| Model | Purpose |
|---|---|
| Dummy Classifier | Baseline performance |
| Logistic Regression | Final selected model |
| Random Forest | Comparative machine learning model |

### 3.2 Model Selection

Logistic Regression was selected as the final model following the model comparison and evaluation process.

The classification threshold was optimized using validation data rather than relying exclusively on the default 0.50 threshold.

**Selected classification threshold: 0.54**

The notebook contains the detailed model comparison, evaluation metrics and threshold optimization results.

### 3.3 Preprocessing and Data Leakage Prevention

The preprocessing workflow uses Scikit-learn pipelines.

The implementation follows these principles:

- Missing-value imputation and feature scaling are fitted using training data.
- Validation and test datasets are transformed using the fitted training transformations.
- Temporal dataset partitioning is used to preserve the intended evaluation sequence.
- Preprocessing transformations are incorporated into the serialized model pipeline.

This approach helps prevent preprocessing-related data leakage during model evaluation and inference.

---

## 4. Model Artifact and Repository Structure

### 4.1 Serialized Model

The final model is stored using Joblib:

```text
artifacts/churn_model.joblib
```

The serialized artifact contains:

- Trained machine learning pipeline.
- Selected classification threshold.
- Feature information required for inference.

Model comparison results are stored separately:

```text
artifacts/model_comparison.csv
```

### 4.2 Project Directory Structure

```text
mini-production-ml-system/
│
├── artifacts/
│   ├── churn_model.joblib
│   ├── model_comparison.csv
│   ├── api_benchmark_results.json
│   ├── classification_report.csv
│   ├── confusion_matrix.csv
│   └── evaluation_metrics.json
│
├── data/
│   └── processed/
│       ├── batch_input.csv
│       ├── batch_predictions.csv
│       ├── cleaned_transactions.csv
│       └── customer_churn_features.csv
│
├── notebooks/
│   └── ML_Ops_Assignment.ipynb
│
├── serving/
│   ├── app.py
│   ├── schemas.py
│   ├── predict_batch.py
│   └── benchmark.py
│
├── src/
│   ├── data_pipeline.py
│   ├── train.py
│   └── evaluate.py
│
├── tests/
│   ├── test_api.py
│   └── test_batch.py
│
├── README.md
└── requirements.txt
```


The raw and processed data directories contain the transaction data and generated customer-level datasets used during experimentation.

---

## 5. Online Inference API

The project uses FastAPI to expose the serialized churn prediction model through HTTP endpoints.

### 5.1 Starting the API

Run the following command from the project root:

```bash
pip install -r requirements.txt

uvicorn serving.app:app --reload
```

### 5.2 Available Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/health` | GET | Checks application and model availability |
| `/predict` | POST | Generates customer churn predictions |
| `/docs` | GET | Provides interactive Swagger API documentation |

### 5.3 Example Prediction Request

```json
{
  "Recency": 30,
  "Frequency": 5,
  "Monetary": 500.0,
  "AvgOrderValue": 100.0
}
```

### 5.4 Example Prediction Response

```json
{
  "churn_prediction": 0,
  "churn_probability": 0.2393,
  "threshold": 0.54,
  "status": "Active"
}
```

This is an example of a successful prediction observed during API functional testing.

### 5.5 Input Validation

Pydantic is used to validate incoming customer records.

The API implements the following numerical boundaries:

| Feature | Minimum | Maximum |
|---|---:|---:|
| Recency | 0 | 179 |
| Frequency | 1 | 57 |
| Monetary | Greater than 0 | 84,662.6454 |
| AvgOrderValue | Greater than 0 | 6,958.1700 |

The upper limits are derived from the 99.9th percentile of the respective training feature distributions. They are operational input guardrails rather than universal business validity limits.

Invalid requests are rejected with HTTP 422 responses.

---

## 6. Batch Inference

The project includes a separate batch inference implementation for processing multiple customer records.

The batch inference script is located at:

```text
serving/predict_batch.py
```

The workflow supports:

- Loading customer input records from a CSV file.
- Validating required features and numerical input limits.
- Applying the trained model pipeline.
- Generating churn predictions and probabilities.
- Saving prediction outputs to a CSV file.
- Recording execution information and errors in log files.

**Example execution command:**

```bash
python serving/predict_batch.py --input data/processed/batch_input.csv --output data/processed/batch_predictions.csv
```

The generated predictions are saved to `data/processed/batch_predictions.csv`.

## 7. Performance Evaluation

The project evaluates operational performance in both online and batch inference scenarios.

### 7.1 API Performance

API performance was measured using FastAPI TestClient with 5 warm-up requests followed by 100 measured prediction requests.

**Observed API benchmark results:**

| Metric | Result |
|---|---:|
| Warm-up requests | 5 |
| Measured requests | 100 |
| Successful requests | 100 |
| Mean latency | 19.73 ms |
| Minimum latency | 7.62 ms |
| Median latency (p50) | 17.50 ms |
| p95 latency | 43.20 ms |
| p99 latency | 53.06 ms |
| Maximum latency | 53.75 ms |

All 100 measured prediction requests completed successfully.

The benchmark results are saved in `artifacts/api_benchmark_results.json`.

These FastAPI TestClient measurements represent in-process testing performance and should not be interpreted as external production network latency.

### 7.2 Batch Performance

Batch inference profiling evaluates:

- Total execution time.
- Number of processed records.
- Processing throughput.
- Batch prediction output generation.

The batch inference implementation was also tested using automated tests to verify successful processing and rejection of invalid customer records.

The detailed batch benchmark results are documented in the assignment notebook.

---

## 8. Robustness and Reliability Testing

The API includes validation and failure-handling mechanisms designed to improve inference reliability.

### 8.1 Input Robustness

The following invalid-input scenarios were tested:

- Negative numerical values.
- Missing customer features.
- Incorrect data types.
- NaN values.
- Infinite numerical values.
- Excessive finite numerical values.
- Values exceeding training-derived feature limits.

The original invalid-input tests and additional upper-limit tests returned HTTP 422 as expected.

### 8.2 Model Failure Handling

Model availability was tested by simulating model unavailability.

The following behaviour was verified:

| Scenario | Expected HTTP status |
|---|---:|
| Normal health check | 200 |
| Normal prediction | 200 |
| Health check during model failure | 503 |
| Prediction during model failure | 503 |
| Invalid input | 422 |
| Prediction after model restoration | 200 |

The implementation uses exception handling and logging to manage model loading and prediction failures.

The original model is restored after the simulated failure test.

### 8.3 Recovery

After restoring model availability, the prediction endpoint successfully resumed normal operation.

All reported reliability tests passed.

### 8.4 Automated Test Suite

Automated tests were implemented using Pytest to validate API functionality and batch inference behaviour.

The test suite contains the following tests:

| Test | Result |
|---|---|
| API health check | Passed |
| Valid customer prediction | Passed |
| Invalid frequency rejection | Passed |
| Model unavailable handling | Passed |
| Prediction after model restoration | Passed |
| Valid batch prediction | Passed |
| Batch frequency limit rejection | Passed |

**Final test result: 7 passed in 9.82 seconds.**

The tests are located in:

- `tests/test_api.py`
- `tests/test_batch.py`

The automated test suite can be executed from the project root using:

```bash
pytest -v
```

---

## 9. Feature Drift Monitoring

Feature distribution monitoring is performed using:

- Population Stability Index (PSI).
- Kolmogorov–Smirnov (KS) statistical test.

These tests compare training and testing feature distributions.

### 9.1 Observed Drift Results

| Feature | PSI | KS Statistic | KS p-value | Interpretation |
|---|---:|---:|---:|---|
| Recency | 0.0539 | 0.0822 | 0.0000* | Low PSI; statistically significant KS difference |
| Frequency | 0.0019 | 0.0172 | 0.4625 | Low PSI; no significant KS difference |
| Monetary | 0.0054 | 0.0283 | 0.0387 | Low PSI; statistically significant KS difference |
| AvgOrderValue | 0.0071 | 0.0255 | 0.0822 | Low PSI; no significant KS difference |

*The Recency p-value was displayed as 0.0000 in the notebook output, indicating a value below the displayed precision, not an exact zero.*

### 9.2 Interpretation

- All four features recorded PSI values below 0.10, indicating low population-level distribution shift under the commonly used PSI interpretation.
- The KS test identified statistically significant distribution differences in Recency and Monetary at the 5% significance level.
- Frequency and AvgOrderValue did not show statistically significant KS differences.
- PSI and KS provide complementary perspectives: PSI measures the magnitude of distribution shift, while KS evaluates statistical differences between distributions.

These results represent offline comparisons between historical data partitions and should not be interpreted as confirmation of continuous production drift.

---

## 10. Reproducibility and Environment Setup

The project was developed and tested using Google Colab.

### 10.1 Dependencies

Install the project dependencies using:

```bash
pip install -r requirements.txt
```

The requirements file records the dependency versions used by the project.

### 10.2 Execution Workflow

The accompanying Jupyter notebook documents the complete experimental workflow:

1. Data ingestion.
2. Data cleaning and preprocessing.
3. Customer-level feature engineering.
4. Temporal dataset splitting.
5. Model training and comparison.
6. Model evaluation.
7. Threshold optimization.
8. Model serialization.
9. API development and functional testing.
10. Batch inference.
11. Performance profiling.
12. Robustness and reliability testing.
13. Feature drift monitoring.

### 10.3 Required Files

Before running inference, ensure that the following are available:

- Serialized model artifact.
- Required input customer dataset.
- Project dependencies.
- Serving scripts.

The API and batch inference scripts should be executed from the project root so that project-relative paths resolve correctly.

---

## 11. Limitations and Future Improvements

Although the project demonstrates several production-oriented MLOps practices, some limitations remain.

### Current Limitations

- API performance measurements using TestClient do not represent external network latency.
- Batch throughput measurements are based on the tested workload and do not establish large-scale production capacity.
- Feature drift monitoring is demonstrated through historical data partitions rather than continuous production data collection.
- Training-derived input limits require periodic reassessment as customer behaviour changes.
- The implementation does not demonstrate a continuously deployed model retraining pipeline.

### Future Improvements

- Implement automated CI/CD pipelines.
- Introduce containerized deployment using Docker.
- Integrate continuous production monitoring.
- Implement automated data and model drift alerts.
- Establish scheduled model retraining and model version management.
- Conduct larger-scale load and stress testing.
- Introduce centralized experiment tracking and model registry capabilities.

---

## 12. Project Deliverables

The project includes:

- End-to-end MLOps assignment notebook.
- Data preprocessing and feature engineering pipeline.
- Model training and comparison scripts.
- Serialized churn prediction model.
- Model comparison results.
- Model evaluation metrics and classification report.
- Confusion matrix.
- FastAPI online inference application.
- Pydantic input validation schemas.
- Batch inference implementation.
- API performance benchmark results.
- Automated API and batch inference tests.
- Robustness and reliability testing.
- Feature drift monitoring analysis.
- Project dependency specification.
- Technical documentation.

---

## 13. Conclusion

This project demonstrates the transition from a conventional machine learning experiment to a structured MLOps implementation.

By combining reproducible preprocessing, model evaluation, serialized artifacts, online and batch inference, input validation, failure handling, performance profiling and feature drift analysis, the system addresses important considerations involved in operationalizing machine learning models.

The implementation also identifies areas for further improvement, particularly continuous monitoring, automated deployment, model lifecycle management and production-scale performance evaluation.
