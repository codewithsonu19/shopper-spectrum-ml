"""Unit tests for data preprocessing pipeline."""

import pandas as pd
import pytest

from src.eda import compute_eda_summary
from src.preprocessing import clean_retail_data, inspect_dataset


def _sample_raw_df() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "InvoiceNo": ["536365", "536365", "C536366", "536367", "536368", "536369", "536370"],
            "StockCode": ["85123A", "85123A", "22633", "84879", "21754", "21755", "21756"],
            "Description": [
                "WHITE HANGING HEART",
                "WHITE HANGING HEART",  # exact duplicate
                "HAND WARMER UNION JACK",  # cancelled invoice
                "ASSORTED COLOUR BIRD",
                "HOME BUILDING BLOCK",
                "?",  # invalid description
                "LOVE BUILDING BLOCK",
            ],
            "Quantity": [6, 6, -1, 0, 3, 2, 4],
            "InvoiceDate": [
                "2010-12-01 08:26:00",
                "2010-12-01 08:26:00",
                "2010-12-01 08:28:00",
                "2010-12-01 08:34:00",
                "2010-12-01 08:35:00",
                "2010-12-01 08:36:00",
                "2010-12-01 08:37:00",
            ],
            "UnitPrice": [2.55, 2.55, 1.85, 1.69, 0.0, 4.95, 5.95],
            "CustomerID": [17850.0, 17850.0, 17850.0, 13047.0, 13047.0, 13047.0, None],
            "Country": ["United Kingdom"] * 7,
        }
    )


def test_clean_retail_data_filters_invalid_rows():
    raw = _sample_raw_df()
    cleaned, audit = clean_retail_data(raw)

    # Only the first row should remain after removing duplicate, C-invoice, qty<=0, price<=0, '?', and null CustomerID
    assert len(cleaned) == 1
    assert audit["initial_rows"] == 7
    assert audit["final_rows"] == 1
    assert cleaned.iloc[0]["CustomerID"] == 17850
    assert pd.api.types.is_datetime64_any_dtype(cleaned["InvoiceDate"])
    assert cleaned.iloc[0]["TotalAmount"] == pytest.approx(6 * 2.55)


def test_clean_retail_data_raises_on_missing_columns():
    bad_df = pd.DataFrame({"InvoiceNo": ["1"], "Quantity": [1]})
    with pytest.raises(ValueError, match="missing required columns"):
        clean_retail_data(bad_df)


def test_inspect_dataset_counts():
    raw = _sample_raw_df()
    summary = inspect_dataset(raw)
    assert summary["rows"] == 7
    assert summary["cancelled_invoices"] == 1
    assert summary["non_positive_quantity"] == 2
    assert summary["missing_values"]["CustomerID"] == 1


def test_compute_eda_summary_metrics():
    raw = _sample_raw_df()
    cleaned, _ = clean_retail_data(raw)
    eda = compute_eda_summary(cleaned)
    assert eda["total_transactions"] == 1
    assert eda["total_customers"] == 1
    assert eda["total_products"] == 1
    assert eda["total_revenue"] == pytest.approx(6 * 2.55)
    assert eda["avg_order_value"] == pytest.approx(6 * 2.55)
    assert eda["median_order_value"] == pytest.approx(6 * 2.55)
