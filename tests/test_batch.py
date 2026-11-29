
import subprocess
from pathlib import Path

import pandas as pd


PROJECT_DIR = Path(__file__).resolve().parents[1]
BATCH_SCRIPT = PROJECT_DIR / "serving" / "predict_batch.py"


def run_batch(input_file, output_file):
    return subprocess.run(
        [
            "python",
            str(BATCH_SCRIPT),
            "--input", str(input_file),
            "--output", str(output_file)
        ],
        cwd=PROJECT_DIR,
        capture_output=True,
        text=True
    )


def test_valid_batch(tmp_path):
    input_file = tmp_path / "valid_input.csv"
    output_file = tmp_path / "valid_output.csv"

    pd.DataFrame({
        "Customer ID": [99999],
        "Recency": [30],
        "Frequency": [5],
        "Monetary": [500.0],
        "AvgOrderValue": [100.0]
    }).to_csv(input_file, index=False)

    result = run_batch(input_file, output_file)

    assert result.returncode == 0
    assert output_file.exists()

    predictions = pd.read_csv(output_file)
    assert len(predictions) == 1


def test_frequency_above_limit_is_rejected(tmp_path):
    input_file = tmp_path / "invalid_input.csv"
    output_file = tmp_path / "invalid_output.csv"

    pd.DataFrame({
        "Customer ID": [99999],
        "Recency": [30],
        "Frequency": [58],
        "Monetary": [500.0],
        "AvgOrderValue": [100.0]
    }).to_csv(input_file, index=False)

    result = run_batch(input_file, output_file)

    assert result.returncode != 0
    assert (
        "Frequency exceeds maximum allowed value of 57"
        in result.stdout + result.stderr
    )
    assert not output_file.exists()
