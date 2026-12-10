"""RFM (Recency, Frequency, Monetary) feature engineering for Shopper Spectrum."""

from __future__ import annotations

import pandas as pd
import numpy as np

RFM_FEATURES = ["Recency", "Frequency", "Monetary"]


def compute_rfm(
    df: pd.DataFrame,
    reference_date: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, pd.Timestamp]:
    """Compute Recency, Frequency, and Monetary features per CustomerID.

    Args:
        df: Cleaned retail transactions DataFrame containing CustomerID,
            InvoiceDate, InvoiceNo, and TotalAmount.
        reference_date: Optional anchor date. Defaults to max(InvoiceDate) + 1 day.

    Returns:
        Tuple of (RFM DataFrame indexed by numeric index with CustomerID column,
        reference_date used).
    """
    required = {"CustomerID", "InvoiceDate", "InvoiceNo", "TotalAmount"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for RFM computation: {sorted(missing)}")

    if df.empty:
        raise ValueError("Cannot compute RFM features from an empty DataFrame.")

    data = df.copy()
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"])

    if reference_date is None:
        reference_date = data["InvoiceDate"].max() + pd.DateOffset(days=1)

    rfm = (
        data.groupby("CustomerID", as_index=False)
        .agg(
            LastPurchaseDate=("InvoiceDate", "max"),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalAmount", "sum"),
        )
    )
    rfm["Recency"] = (reference_date - rfm["LastPurchaseDate"]).dt.days.astype(int)
    rfm["Frequency"] = rfm["Frequency"].astype(int)
    rfm["Monetary"] = rfm["Monetary"].astype(float).round(2)

    rfm = rfm[["CustomerID", "Recency", "Frequency", "Monetary"]].sort_values("CustomerID").reset_index(drop=True)
    return rfm, reference_date


def transform_rfm(rfm_df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, float]]]:
    """Apply log1p transformation to RFM features to reduce right-skewness.

    Args:
        rfm_df: DataFrame containing Recency, Frequency, and Monetary columns.

    Returns:
        Tuple of (log1p-transformed feature DataFrame, skewness before/after dict).
    """
    raw_features = rfm_df[RFM_FEATURES].astype(float)
    if (raw_features < 0).any().any():
        raise ValueError("RFM features cannot be negative prior to log1p transformation.")

    log_features = np.log1p(raw_features)
    skew_report = {
        "before_log1p": {col: round(float(raw_features[col].skew()), 4) for col in RFM_FEATURES},
        "after_log1p": {col: round(float(log_features[col].skew()), 4) for col in RFM_FEATURES},
    }
    return log_features, skew_report
