"""Data loading, inspection, and cleaning pipeline for Shopper Spectrum."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import CLEANED_CSV_PATH, RAW_CSV_PATH, RAW_EXCEL_PATH

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
]

INVALID_DESCRIPTION_TOKENS = {"", "?", "??", "NAN", "NONE", "NULL", "N/A"}


def load_raw_data(filepath: str | Path | None = None) -> pd.DataFrame:
    """Load the unmodified Online Retail dataset from CSV or Excel.

    Args:
        filepath: Optional custom file path. Defaults to ``data/online_retail.csv``
            and falls back to ``data/Online Retail.xlsx``.

    Returns:
        Raw transaction DataFrame.
    """
    if filepath is not None:
        path = Path(filepath)
    elif RAW_CSV_PATH.exists():
        path = RAW_CSV_PATH
    elif RAW_EXCEL_PATH.exists():
        path = RAW_EXCEL_PATH
    else:
        raise FileNotFoundError(
            f"Dataset not found at {RAW_CSV_PATH} or {RAW_EXCEL_PATH}. "
            "Download the UCI Online Retail dataset (ID 352) into data/."
        )

    logger.info("Loading raw dataset from %s", path)
    if path.suffix.lower() in {".xlsx", ".xls"}:
        df = pd.read_excel(path, dtype={"InvoiceNo": str, "StockCode": str})
    else:
        df = pd.read_csv(path, dtype={"InvoiceNo": str, "StockCode": str})

    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    return df


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Summarize raw dataset structure, missing values, duplicates, and anomalies."""
    invoice_str = df["InvoiceNo"].astype(str)
    parsed_dates = pd.to_datetime(df["InvoiceDate"], errors="coerce")
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
        "missing_values": {col: int(cnt) for col, cnt in df.isnull().sum().items()},
        "duplicate_rows": int(df.duplicated().sum()),
        "cancelled_invoices": int(invoice_str.str.startswith("C", na=False).sum()),
        "non_positive_quantity": int((df["Quantity"] <= 0).sum()),
        "non_positive_unit_price": int((df["UnitPrice"] <= 0).sum()),
        "unique_countries": int(df["Country"].nunique(dropna=True)),
        "date_min": str(parsed_dates.min()),
        "date_max": str(parsed_dates.max()),
    }


def clean_retail_data(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Clean raw retail transactions following Shopper Spectrum preprocessing rules.

    Steps applied:
    1. Drop rows with missing CustomerID.
    2. Exclude cancelled invoices (InvoiceNo starting with 'C').
    3. Keep only strictly positive Quantity and UnitPrice.
    4. Normalize and validate product descriptions.
    5. Convert InvoiceDate to datetime and CustomerID to integer.
    6. Drop exact duplicate records.
    7. Compute TotalAmount = Quantity * UnitPrice.

    Args:
        df: Raw transaction DataFrame.

    Returns:
        Tuple of (cleaned DataFrame, cleaning audit statistics).
    """
    missing_cols = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Input DataFrame is missing required columns: {missing_cols}")

    audit: dict[str, int] = {"initial_rows": int(len(df))}
    cleaned = df.copy()

    # 1. Remove records with missing CustomerID
    cleaned = cleaned.dropna(subset=["CustomerID"])
    audit["after_customer_filter"] = int(len(cleaned))

    # 2. Exclude cancelled invoices (InvoiceNo starting with 'C')
    cleaned["InvoiceNo"] = cleaned["InvoiceNo"].astype(str).str.strip()
    cleaned = cleaned[~cleaned["InvoiceNo"].str.upper().str.startswith("C")]
    audit["after_cancellation_filter"] = int(len(cleaned))

    # 3. Ensure numeric Quantity and UnitPrice, then remove zero or negative values
    cleaned["Quantity"] = pd.to_numeric(cleaned["Quantity"], errors="coerce")
    cleaned["UnitPrice"] = pd.to_numeric(cleaned["UnitPrice"], errors="coerce")
    cleaned = cleaned[(cleaned["Quantity"] > 0) & (cleaned["UnitPrice"] > 0)]
    audit["after_positive_qty_price"] = int(len(cleaned))

    # 4. Handle invalid or missing product descriptions
    cleaned = cleaned.dropna(subset=["Description"])
    cleaned["Description"] = (
        cleaned["Description"]
        .astype(str)
        .str.strip()
        .str.replace(r"\s+", " ", regex=True)
    )
    valid_desc_mask = (
        ~cleaned["Description"].str.upper().isin(INVALID_DESCRIPTION_TOKENS)
        & (cleaned["Description"].str.len() >= 2)
    )
    cleaned = cleaned[valid_desc_mask]
    audit["after_description_filter"] = int(len(cleaned))

    # 5. Parse dates and standardize CustomerID and StockCode
    cleaned["InvoiceDate"] = pd.to_datetime(cleaned["InvoiceDate"], errors="coerce")
    cleaned = cleaned.dropna(subset=["InvoiceDate"])
    cleaned["CustomerID"] = pd.to_numeric(cleaned["CustomerID"], errors="coerce")
    cleaned = cleaned.dropna(subset=["CustomerID"])
    cleaned["CustomerID"] = cleaned["CustomerID"].astype(int)
    cleaned["StockCode"] = cleaned["StockCode"].astype(str).str.strip()
    cleaned["Country"] = cleaned["Country"].astype(str).str.strip()

    # 6. Remove duplicate records
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    audit["after_deduplication"] = int(len(cleaned))

    # 7. Calculate TotalAmount
    cleaned["TotalAmount"] = (cleaned["Quantity"] * cleaned["UnitPrice"]).round(4)
    audit["final_rows"] = int(len(cleaned))

    return cleaned, audit


def run_preprocessing(
    raw_path: str | Path | None = None,
    output_path: str | Path = CLEANED_CSV_PATH,
) -> tuple[pd.DataFrame, dict[str, Any], dict[str, int]]:
    """Execute end-to-end preprocessing and save cleaned_retail.csv."""
    raw_df = load_raw_data(raw_path)
    raw_summary = inspect_dataset(raw_df)
    cleaned_df, audit = clean_retail_data(raw_df)

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cleaned_df.to_csv(out_path, index=False)
    logger.info("Saved cleaned dataset (%d rows) to %s", len(cleaned_df), out_path)
    return cleaned_df, raw_summary, audit


if __name__ == "__main__":
    cleaned, summary, stats = run_preprocessing()
    print("Raw summary:", summary)
    print("Cleaning audit:", stats)
    print("Cleaned shape:", cleaned.shape)
