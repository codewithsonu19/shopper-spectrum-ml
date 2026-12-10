"""Unit tests for Item-Based Collaborative Filtering recommendation engine."""

import pandas as pd

from src.recommendation import (
    build_and_save_similarity_model,
    build_purchase_matrix,
    compute_similarity_matrix,
    recommend_products,
)


def _sample_transactions() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "CustomerID": [1, 1, 1, 2, 2, 2, 3, 3, 4, 4, 5],
            "StockCode": ["A1", "A2", "A3", "A1", "A2", "A4", "A3", "A4", "A5", "POST", "A6"],
            "Description": [
                "GREEN VINTAGE SPOT BEAKER",
                "BLUE VINTAGE SPOT BEAKER",
                "PINK VINTAGE SPOT BEAKER",
                "GREEN VINTAGE SPOT BEAKER",
                "BLUE VINTAGE SPOT BEAKER",
                "PANTRY CHOPPING BOARD",
                "PINK VINTAGE SPOT BEAKER",
                "PANTRY CHOPPING BOARD",
                "SINGLE BUYER ITEM",
                "POSTAGE",
                "ANOTHER SINGLE ITEM",
            ],
            "Quantity": [5, 5, 2, 4, 4, 3, 6, 4, 1, 1, 1],
            "UnitPrice": [2.0] * 11,
            "TotalAmount": [10.0, 10.0, 4.0, 8.0, 8.0, 6.0, 12.0, 8.0, 2.0, 2.0, 2.0],
        }
    )


def test_build_purchase_matrix_excludes_postage_and_rare_items():
    df = _sample_transactions()
    matrix, catalog = build_purchase_matrix(df, min_customer_purchases=2)
    assert "POSTAGE" not in matrix.columns
    assert "SINGLE BUYER ITEM" not in matrix.columns
    assert "GREEN VINTAGE SPOT BEAKER" in matrix.columns
    assert "BLUE VINTAGE SPOT BEAKER" in catalog


def test_recommend_products_success_and_error_handling(tmp_path):
    df = _sample_transactions()
    artifacts = build_and_save_similarity_model(
        df,
        min_customer_purchases=2,
        models_dir=tmp_path / "models",
        visuals_dir=tmp_path / "visuals",
    )
    sim_df = artifacts["similarity_df"]

    res = recommend_products("  green vintage spot beaker ", similarity_matrix=sim_df, top_n=5)
    assert res["found"] is True
    assert res["matched_product"] == "GREEN VINTAGE SPOT BEAKER"
    assert res["recommendations"][0]["product"] == "BLUE VINTAGE SPOT BEAKER"

    unknown = recommend_products("VINTAGE BEAKER UNKNOWN", similarity_matrix=sim_df)
    assert unknown["found"] is False
    assert len(unknown["suggestions"]) > 0

    blank = recommend_products("   ", similarity_matrix=sim_df)
    assert blank["found"] is False
    assert "valid non-empty product name" in blank["message"]


def test_duplicate_product_names_are_aggregated_without_duplicates():
    df = _sample_transactions()
    # Add duplicate whitespace/multiple stockcode rows for the same product name
    extra = pd.DataFrame(
        {
            "CustomerID": [1, 2],
            "StockCode": ["A1_DUP", "A1_DUP"],
            "Description": ["  GREEN   VINTAGE SPOT BEAKER  ", "GREEN VINTAGE SPOT BEAKER"],
            "Quantity": [2, 3],
            "UnitPrice": [2.0, 2.0],
            "TotalAmount": [4.0, 6.0],
        }
    )
    combined = pd.concat([df, extra], ignore_index=True)
    matrix, _ = build_purchase_matrix(combined, min_customer_purchases=2)
    assert list(matrix.columns).count("GREEN VINTAGE SPOT BEAKER") == 1
    assert matrix.loc[1, "GREEN VINTAGE SPOT BEAKER"] == 7

    sim_df = compute_similarity_matrix(matrix)
    res = recommend_products("GREEN VINTAGE SPOT BEAKER", similarity_matrix=sim_df)
    recommended_names = [r["product"] for r in res["recommendations"]]
    assert len(recommended_names) == len(set(recommended_names))
    assert "GREEN VINTAGE SPOT BEAKER" not in recommended_names
