
import os
import glob
import zipfile
import requests
import pandas as pd


UCI_DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/502/"
    "online+retail+ii.zip"
)

OBSERVATION_DAYS = 180
PREDICTION_DAYS = 90

SNAPSHOT_DATES = pd.date_range(
    "2010-06-01",
    "2011-09-01",
    freq="MS"
)


def load_transactions(raw_dir):
    """Download, extract and load the Online Retail II dataset."""

    os.makedirs(raw_dir, exist_ok=True)

    excel_files = glob.glob(
        os.path.join(raw_dir, "**", "*.xlsx"),
        recursive=True
    )

    if not excel_files:
        zip_path = os.path.join(
            raw_dir,
            "online_retail_ii.zip"
        )

        response = requests.get(
            UCI_DATASET_URL,
            timeout=180
        )
        response.raise_for_status()

        with open(zip_path, "wb") as file:
            file.write(response.content)

        with zipfile.ZipFile(zip_path, "r") as archive:
            archive.extractall(raw_dir)

        excel_files = glob.glob(
            os.path.join(raw_dir, "**", "*.xlsx"),
            recursive=True
        )

    if not excel_files:
        raise FileNotFoundError(
            "Online Retail II Excel dataset was not found."
        )

    data_path = excel_files[0]

    sheets = pd.read_excel(
        data_path,
        sheet_name=None
    )

    transactions = pd.concat(
        sheets.values(),
        ignore_index=True
    )

    return transactions


def clean_transactions(df):
    """Apply the cleaning rules used in the assignment notebook."""

    transactions = df.copy()

    transactions = transactions.drop_duplicates()

    transactions = transactions.dropna(
        subset=["Customer ID"]
    )

    transactions = transactions[
        ~transactions["Invoice"].astype(str).str.startswith("C")
    ]

    transactions = transactions[
        transactions["Quantity"] > 0
    ]

    transactions = transactions[
        transactions["Price"] > 0
    ]

    transactions["TotalAmount"] = (
        transactions["Quantity"] *
        transactions["Price"]
    )

    return transactions


def build_customer_features(
    transactions,
    snapshot_dates=SNAPSHOT_DATES
):
    """Build customer features and future-window churn labels."""

    transactions = transactions.copy()
    transactions["InvoiceDate"] = pd.to_datetime(
        transactions["InvoiceDate"]
    )

    customer_snapshots = []

    for snapshot in snapshot_dates:

        historical = transactions[
            (
                transactions["InvoiceDate"]
                >= snapshot - pd.Timedelta(
                    days=OBSERVATION_DAYS
                )
            )
            &
            (
                transactions["InvoiceDate"] < snapshot
            )
        ]

        future = transactions[
            (
                transactions["InvoiceDate"] >= snapshot
            )
            &
            (
                transactions["InvoiceDate"]
                < snapshot + pd.Timedelta(
                    days=PREDICTION_DAYS
                )
            )
        ]

        features = historical.groupby(
            "Customer ID"
        ).agg(
            last_purchase=("InvoiceDate", "max"),
            Frequency=("Invoice", "nunique"),
            Monetary=("TotalAmount", "sum")
        ).reset_index()

        features["Recency"] = (
            snapshot - features.pop("last_purchase")
        ).dt.days

        features["AvgOrderValue"] = (
            features["Monetary"] /
            features["Frequency"]
        )

        features["Churn"] = (
            ~features["Customer ID"].isin(
                future["Customer ID"]
            )
        ).astype(int)

        features["SnapshotDate"] = snapshot

        customer_snapshots.append(features)

    model_data = pd.concat(
        customer_snapshots,
        ignore_index=True
    )

    return model_data


def split_temporal_data(model_data):
    """Create the same chronological splits used in the notebook."""

    model_data = model_data.copy()

    model_data["SnapshotDate"] = pd.to_datetime(
        model_data["SnapshotDate"]
    )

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

    # Verify temporal separation of label windows
    train_end = train["SnapshotDate"].max()
    val_start = validation["SnapshotDate"].min()
    val_end = validation["SnapshotDate"].max()
    test_start = test["SnapshotDate"].min()

    train_label_end = (
        train_end + pd.Timedelta(days=PREDICTION_DAYS)
    )

    val_label_end = (
        val_end + pd.Timedelta(days=PREDICTION_DAYS)
    )

    assert train_label_end <= val_start
    assert val_label_end <= test_start

    return train, validation, test


def run_pipeline(project_dir):
    """Run data ingestion, cleaning, feature engineering and splitting."""

    raw_dir = os.path.join(
        project_dir, "data", "raw"
    )

    processed_dir = os.path.join(
        project_dir, "data", "processed"
    )

    os.makedirs(processed_dir, exist_ok=True)

    raw_data = load_transactions(raw_dir)

    transactions = clean_transactions(raw_data)

    transactions.to_csv(
        os.path.join(
            processed_dir,
            "cleaned_transactions.csv"
        ),
        index=False
    )

    model_data = build_customer_features(
        transactions
    )

    model_data.to_csv(
        os.path.join(
            processed_dir,
            "customer_churn_features.csv"
        ),
        index=False
    )

    train, validation, test = split_temporal_data(
        model_data
    )

    print("Data pipeline completed successfully.")
    print("Cleaned transactions:", len(transactions))
    print("Customer observations:", len(model_data))
    print("Training records:", len(train))
    print("Validation records:", len(validation))
    print("Test records:", len(test))

    return transactions, model_data, train, validation, test


if __name__ == "__main__":

    PROJECT_DIR = os.path.dirname(
        os.path.dirname(os.path.abspath(__file__))
    )

    run_pipeline(PROJECT_DIR)
