"""Unit tests for RFM analysis and KMeans customer segmentation."""

from datetime import timedelta

import numpy as np
import pandas as pd
import pytest

from src.clustering import (
    interpret_clusters,
    predict_customer_segment,
    train_and_save_clustering,
)
from src.rfm_analysis import compute_rfm, transform_rfm


def _synthetic_transactions() -> pd.DataFrame:
    rows = []
    anchor = pd.Timestamp("2011-12-09")
    # High-value recent frequent buyers
    for i, cid in enumerate(range(1001, 1011)):
        for day_offset in [0, 3, 6, 10, 14]:
            rows.append(
                {
                    "CustomerID": cid,
                    "InvoiceNo": f"INV_{cid}_{day_offset}",
                    "InvoiceDate": anchor - timedelta(days=day_offset + (i % 2)),
                    "TotalAmount": 800.0 + i * 25.0,
                }
            )
    # Regular buyers
    for i, cid in enumerate(range(2001, 2011)):
        for day_offset in [30, 60, 90]:
            rows.append(
                {
                    "CustomerID": cid,
                    "InvoiceNo": f"INV_{cid}_{day_offset}",
                    "InvoiceDate": anchor - timedelta(days=day_offset + i),
                    "TotalAmount": 350.0 + i * 15.0,
                }
            )
    # Occasional buyers
    for i, cid in enumerate(range(3001, 3011)):
        for day_offset in [15, 40]:
            rows.append(
                {
                    "CustomerID": cid,
                    "InvoiceNo": f"INV_{cid}_{day_offset}",
                    "InvoiceDate": anchor - timedelta(days=day_offset + i),
                    "TotalAmount": 120.0 + i * 10.0,
                }
            )
    # At-risk lapsed buyers
    for i, cid in enumerate(range(4001, 4011)):
        rows.append(
            {
                "CustomerID": cid,
                "InvoiceNo": f"INV_{cid}_250",
                "InvoiceDate": anchor - timedelta(days=240 + i * 3),
                "TotalAmount": 60.0 + i * 5.0,
            }
        )
    return pd.DataFrame(rows)


def test_compute_rfm_and_transform():
    df = _synthetic_transactions()
    rfm, ref_date = compute_rfm(df)
    assert ref_date == pd.Timestamp("2011-12-10")
    assert len(rfm) == 40
    assert set(["CustomerID", "Recency", "Frequency", "Monetary"]).issubset(rfm.columns)

    log_rfm, skew_report = transform_rfm(rfm)
    assert log_rfm.shape == (40, 3)
    assert "before_log1p" in skew_report and "after_log1p" in skew_report


def test_dynamic_cluster_interpretation_and_prediction(tmp_path):
    df = _synthetic_transactions()
    rfm, _ = compute_rfm(df)
    artifacts = train_and_save_clustering(
        rfm,
        n_clusters=4,
        random_state=42,
        models_dir=tmp_path / "models",
        visuals_dir=tmp_path / "visuals",
    )

    assert (tmp_path / "models" / "kmeans_model.pkl").exists()
    assert (tmp_path / "models" / "scaler.pkl").exists()
    assert set(artifacts["cluster_to_segment"].values()) == {
        "High-Value",
        "Regular",
        "Occasional",
        "At-Risk",
    }

    hv_pred = predict_customer_segment(
        recency=2,
        frequency=6,
        monetary=4000.0,
        model=artifacts["kmeans"],
        scaler=artifacts["scaler"],
        cluster_mapping=artifacts["cluster_to_segment"],
    )
    assert hv_pred["segment"] == "High-Value"

    risk_pred = predict_customer_segment(
        recency=260,
        frequency=1,
        monetary=55.0,
        model=artifacts["kmeans"],
        scaler=artifacts["scaler"],
        cluster_mapping=artifacts["cluster_to_segment"],
    )
    assert risk_pred["segment"] == "At-Risk"


def test_predict_customer_segment_rejects_negative_inputs():
    with pytest.raises(ValueError, match="cannot be negative"):
        predict_customer_segment(-1, 2, 100.0)


def test_interpret_clusters_does_not_assume_cluster_ids():
    # Intentionally invert cluster IDs (e.g., cluster 3 is best, cluster 0 is worst)
    rfm_c = pd.DataFrame(
        {
            "CustomerID": [1, 2, 3, 4],
            "Recency": [220, 80, 25, 5],
            "Frequency": [1, 4, 2, 15],
            "Monetary": [100.0, 1200.0, 400.0, 8000.0],
            "Cluster": [0, 1, 2, 3],
        }
    )
    _, mapping = interpret_clusters(rfm_c)
    assert mapping[3] == "High-Value"
    assert mapping[0] == "At-Risk"
