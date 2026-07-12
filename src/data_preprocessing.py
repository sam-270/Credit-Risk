"""
Data Preprocessing Module — Credit Risk Assessment Pipeline
============================================================
Handles downloading, loading, cleaning, encoding, and scaling
of the UCI Default of Credit Card Clients dataset (30,000 records).

Dataset: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients
Author: Mohammad Sami Kazi
"""

import os
import logging
import urllib.request
import zipfile

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import joblib

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s — %(levelname)s — %(message)s",
)
logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_RAW_DIR = os.path.join(BASE_DIR, "data", "raw")
DATA_PROCESSED_DIR = os.path.join(BASE_DIR, "data", "processed")
MODELS_DIR = os.path.join(BASE_DIR, "models")

DATASET_URL = (
    "https://archive.ics.uci.edu/static/public/350/"
    "default+of+credit+card+clients.zip"
)
DATASET_FILENAME = "default of credit card clients.xls"


# ---------------------------------------------------------------------------
# Download & Load
# ---------------------------------------------------------------------------
def download_dataset() -> str:
    """Download the UCI Default of Credit Card Clients dataset.

    Returns
    -------
    str
        Path to the downloaded Excel file.
    """
    os.makedirs(DATA_RAW_DIR, exist_ok=True)
    xls_path = os.path.join(DATA_RAW_DIR, DATASET_FILENAME)

    if os.path.exists(xls_path):
        logger.info("Dataset already exists at %s", xls_path)
        return xls_path

    zip_path = os.path.join(DATA_RAW_DIR, "dataset.zip")
    logger.info("Downloading dataset from UCI repository …")
    urllib.request.urlretrieve(DATASET_URL, zip_path)

    logger.info("Extracting …")
    with zipfile.ZipFile(zip_path, "r") as zf:
        zf.extractall(DATA_RAW_DIR)

    if os.path.exists(zip_path):
        os.remove(zip_path)

    logger.info("Dataset saved → %s", xls_path)
    return xls_path


def load_data(filepath: str | None = None) -> pd.DataFrame:
    """Load the raw dataset from the Excel file.

    Parameters
    ----------
    filepath : str, optional
        Custom path. Defaults to the standard raw-data location.

    Returns
    -------
    pd.DataFrame
    """
    if filepath is None:
        filepath = os.path.join(DATA_RAW_DIR, DATASET_FILENAME)

    if not os.path.exists(filepath):
        logger.info("Dataset not found locally — downloading …")
        filepath = download_dataset()

    logger.info("Loading dataset from %s …", filepath)
    df = pd.read_excel(filepath, header=1, engine="xlrd")
    logger.info("Loaded %d rows × %d columns", *df.shape)
    return df


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw dataset.

    Steps
    -----
    1. Drop the ``ID`` column.
    2. Rename the target to ``DEFAULT``.
    3. Rename ``PAY_0`` → ``PAY_1`` for consistency.
    4. Consolidate undocumented category codes in EDUCATION and MARRIAGE.
    5. Clip repayment-status values below −1.
    6. Remove exact-duplicate rows.
    7. Impute any remaining nulls with median / mode.
    """
    df = df.copy()

    # Drop ID
    if "ID" in df.columns:
        df.drop("ID", axis=1, inplace=True)

    # Rename target
    if "default payment next month" in df.columns:
        df.rename(
            columns={"default payment next month": "DEFAULT"}, inplace=True
        )

    # Rename PAY_0 → PAY_1
    if "PAY_0" in df.columns:
        df.rename(columns={"PAY_0": "PAY_1"}, inplace=True)

    # EDUCATION: group codes 0, 5, 6 → 4 ("Others")
    df["EDUCATION"] = df["EDUCATION"].replace([0, 5, 6], 4)

    # MARRIAGE: group code 0 → 3 ("Others")
    df["MARRIAGE"] = df["MARRIAGE"].replace(0, 3)

    # Clip PAY columns: anything below −1 is treated as −1 (pay duly)
    pay_cols = [f"PAY_{i}" for i in range(1, 7)]
    for col in pay_cols:
        if col in df.columns:
            df[col] = df[col].clip(lower=-1)

    # Drop duplicates
    n_before = len(df)
    df.drop_duplicates(inplace=True)
    n_dropped = n_before - len(df)
    if n_dropped:
        logger.info("Removed %d duplicate rows", n_dropped)

    # Impute missing values (dataset is largely complete, but just in case)
    if df.isnull().any().any():
        n_missing = df.isnull().sum().sum()
        logger.warning("Found %d missing values — imputing …", n_missing)
        for col in df.columns:
            if df[col].isnull().any():
                if df[col].dtype in ("int64", "float64"):
                    df[col].fillna(df[col].median(), inplace=True)
                else:
                    df[col].fillna(df[col].mode().iloc[0], inplace=True)

    logger.info(
        "Cleaned dataset: %d rows × %d columns", *df.shape
    )
    logger.info(
        "Target distribution:\n%s",
        df["DEFAULT"].value_counts(normalize=True).to_string(),
    )
    return df


# ---------------------------------------------------------------------------
# Encoding & Scaling
# ---------------------------------------------------------------------------
def encode_and_scale(
    df: pd.DataFrame,
    fit: bool = True,
    scaler: StandardScaler | None = None,
) -> tuple[pd.DataFrame, StandardScaler]:
    """One-hot encode categoricals and standard-scale numericals.

    Parameters
    ----------
    df : pd.DataFrame
        Cleaned dataframe (must still contain raw feature values).
    fit : bool
        If True, fit a new scaler; otherwise use the provided one.
    scaler : StandardScaler, optional
        Pre-fitted scaler (required when ``fit=False``).

    Returns
    -------
    (pd.DataFrame, StandardScaler)
    """
    df = df.copy()

    categorical_cols = ["SEX", "EDUCATION", "MARRIAGE"]
    bill_cols = [f"BILL_AMT{i}" for i in range(1, 7)]
    pay_amt_cols = [f"PAY_AMT{i}" for i in range(1, 7)]
    numerical_cols = ["LIMIT_BAL", "AGE"] + bill_cols + pay_amt_cols

    # One-hot encode
    df = pd.get_dummies(df, columns=categorical_cols, drop_first=True, dtype=int)

    # Scale
    if fit:
        scaler = StandardScaler()
        df[numerical_cols] = scaler.fit_transform(df[numerical_cols])
    else:
        if scaler is None:
            raise ValueError("A pre-fitted scaler is required when fit=False")
        df[numerical_cols] = scaler.transform(df[numerical_cols])

    return df, scaler


# ---------------------------------------------------------------------------
# Train / Test Split
# ---------------------------------------------------------------------------
def split_data(
    df: pd.DataFrame,
    target_col: str = "DEFAULT",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Stratified train/test split.

    Returns
    -------
    (X_train, X_test, y_train, y_test)
    """
    X = df.drop(target_col, axis=1)
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    logger.info("Train set : %d samples  (default rate %.4f)", len(X_train), y_train.mean())
    logger.info("Test  set : %d samples  (default rate %.4f)", len(X_test), y_test.mean())
    return X_train, X_test, y_train, y_test


# ---------------------------------------------------------------------------
# Full Pipeline
# ---------------------------------------------------------------------------
def run_preprocessing_pipeline() -> tuple:
    """Execute the end-to-end preprocessing pipeline and persist artefacts.

    Returns
    -------
    (X_train, X_test, y_train, y_test, scaler)
    """
    for d in (DATA_PROCESSED_DIR, MODELS_DIR):
        os.makedirs(d, exist_ok=True)

    df = load_data()
    df = clean_data(df)
    df_proc, scaler = encode_and_scale(df, fit=True)
    X_train, X_test, y_train, y_test = split_data(df_proc)

    # Persist
    df.to_csv(os.path.join(DATA_PROCESSED_DIR, "cleaned_data.csv"), index=False)
    df_proc.to_csv(os.path.join(DATA_PROCESSED_DIR, "processed_data.csv"), index=False)
    X_train.to_csv(os.path.join(DATA_PROCESSED_DIR, "X_train.csv"), index=False)
    X_test.to_csv(os.path.join(DATA_PROCESSED_DIR, "X_test.csv"), index=False)
    y_train.to_csv(os.path.join(DATA_PROCESSED_DIR, "y_train.csv"), index=False)
    y_test.to_csv(os.path.join(DATA_PROCESSED_DIR, "y_test.csv"), index=False)
    joblib.dump(scaler, os.path.join(MODELS_DIR, "scaler.pkl"))

    # Save feature names for the Streamlit app
    feature_names = X_train.columns.tolist()
    pd.Series(feature_names).to_csv(
        os.path.join(MODELS_DIR, "feature_names.csv"), index=False, header=False
    )

    logger.info("✅ Preprocessing pipeline complete — artefacts saved.")
    return X_train, X_test, y_train, y_test, scaler


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    run_preprocessing_pipeline()
