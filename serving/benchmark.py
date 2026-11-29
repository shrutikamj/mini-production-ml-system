
import json
import time
import statistics

from pathlib import Path
from fastapi.testclient import TestClient

from serving.app import app


# Project paths
PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "artifacts"

RESULTS_DIR.mkdir(exist_ok=True)

client = TestClient(app)

CUSTOMER = {
    "Recency": 30,
    "Frequency": 5,
    "Monetary": 500.0,
    "AvgOrderValue": 100.0
}

WARMUP_REQUESTS = 5
TOTAL_REQUESTS = 100


def benchmark_api():
    """Measure in-process API prediction latency."""

    if WARMUP_REQUESTS < 1 or TOTAL_REQUESTS < 1:
        raise ValueError("Request counts must be positive.")

    # Warm-up requests
    for _ in range(WARMUP_REQUESTS):
        response = client.post(
            "/predict",
            json=CUSTOMER
        )

        if response.status_code != 200:
            raise RuntimeError(
                f"Warm-up request failed: {response.status_code}"
            )

    # Measured requests
    latencies = []

    for _ in range(TOTAL_REQUESTS):

        start = time.perf_counter()

        response = client.post(
            "/predict",
            json=CUSTOMER
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        if response.status_code != 200:
            raise RuntimeError(
                f"Prediction request failed: {response.status_code}"
            )

        latencies.append(elapsed)

    results = {
        "warmup_requests": WARMUP_REQUESTS,
        "measured_requests": TOTAL_REQUESTS,
        "successful_requests": len(latencies),
        "mean_latency_ms": statistics.mean(latencies),
        "min_latency_ms": min(latencies),
        "p50_latency_ms": statistics.median(latencies),
        "p95_latency_ms": float(
            __import__("numpy").percentile(latencies, 95)
        ),
        "p99_latency_ms": float(
            __import__("numpy").percentile(latencies, 99)
        ),
        "max_latency_ms": max(latencies)
    }

    print("API PERFORMANCE BENCHMARK")
    print("=" * 40)

    for metric, value in results.items():
        print(f"{metric}: {value}")

    output_path = RESULTS_DIR / "api_benchmark_results.json"

    with open(output_path, "w") as file:
        json.dump(results, file, indent=4)

    print("\nResults saved to:", output_path)

    return results


if __name__ == "__main__":
    benchmark_api()
