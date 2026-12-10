"""Item-based Collaborative Filtering Product Recommendation System."""

from __future__ import annotations

import difflib
import json
import logging
from pathlib import Path
from typing import Any

import joblib
import matplotlib
if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics.pairwise import cosine_similarity

from src.config import (
    CLEANED_CSV_PATH,
    MODELS_DIR,
    PRODUCT_CATALOG_PATH,
    SIMILARITY_MODEL_PATH,
    VISUALIZATIONS_DIR,
)

logger = logging.getLogger(__name__)

NON_PRODUCT_STOCKCODES = {"POST", "DOT", "M", "BANK CHARGES", "C2", "D", "S", "CRUK", "AMAZONFEE"}
NON_PRODUCT_DESCRIPTIONS = {
    "POSTAGE",
    "DOTCOM POSTAGE",
    "MANUAL",
    "BANK CHARGES",
    "CARRIAGE",
    "SAMPLES",
    "DISCOUNT",
}


def build_purchase_matrix(
    df: pd.DataFrame,
    min_customer_purchases: int = 2,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """Build CustomerID x Product Description purchase quantity matrix.

    Filters out non-product service/postage entries and products with fewer than
    ``min_customer_purchases`` unique buyers so similarity scores remain reliable.
    """
    required = {"CustomerID", "Description", "Quantity"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns for purchase matrix: {sorted(missing)}")

    data = df.copy()
    data = data.dropna(subset=["CustomerID", "Description"])
    data["Description"] = (
        data["Description"].astype(str).str.strip().str.replace(r"\s+", " ", regex=True)
    )
    data = data[data["Description"].str.len() >= 2]

    if "StockCode" in data.columns:
        data = data[~data["StockCode"].astype(str).str.upper().isin(NON_PRODUCT_STOCKCODES)]
    data = data[~data["Description"].str.upper().isin(NON_PRODUCT_DESCRIPTIONS)]

    if data.empty:
        raise ValueError("No valid product transactions remain after filtering.")

    # Filter products with insufficient purchase history
    buyer_counts = data.groupby("Description")["CustomerID"].nunique()
    eligible_products = buyer_counts[buyer_counts >= min_customer_purchases].index
    filtered = data[data["Description"].isin(eligible_products)]

    if filtered.empty:
        raise ValueError(
            f"No products meet min_customer_purchases={min_customer_purchases}."
        )

    matrix = filtered.pivot_table(
        index="CustomerID",
        columns="Description",
        values="Quantity",
        aggfunc="sum",
        fill_value=0,
    )

    agg_spec: dict[str, Any] = {
        "unique_customers": ("CustomerID", "nunique"),
        "total_quantity": ("Quantity", "sum"),
    }
    if "TotalAmount" in filtered.columns:
        agg_spec["total_revenue"] = ("TotalAmount", "sum")
    if "UnitPrice" in filtered.columns:
        agg_spec["avg_unit_price"] = ("UnitPrice", "mean")

    stats_df = filtered.groupby("Description").agg(**agg_spec)
    catalog: dict[str, dict[str, Any]] = {}
    for desc, row in stats_df.iterrows():
        catalog[str(desc)] = {
            "unique_customers": int(row["unique_customers"]),
            "total_quantity": int(row["total_quantity"]),
            "total_revenue": round(float(row["total_revenue"]), 2) if "total_revenue" in row else 0.0,
            "avg_unit_price": round(float(row["avg_unit_price"]), 2) if "avg_unit_price" in row else 0.0,
        }

    return matrix, catalog


def compute_similarity_matrix(purchase_matrix: pd.DataFrame) -> pd.DataFrame:
    """Compute item-to-item Cosine Similarity matrix using float32 precision."""
    sim_array = cosine_similarity(purchase_matrix.T.values).astype(np.float32)
    np.fill_diagonal(sim_array, 1.0)
    products = list(purchase_matrix.columns)
    return pd.DataFrame(sim_array, index=products, columns=products)


def evaluate_recommendations(
    similarity_df: pd.DataFrame,
    purchase_matrix: pd.DataFrame,
    top_n: int = 5,
    max_eval_customers: int = 250,
    random_state: int = 42,
) -> dict[str, Any]:
    """Offline evaluation of item-based collaborative filtering without explicit ratings.

    Reports:
    - catalog_coverage: fraction of products that have at least one positive similarity neighbor
    - mean_top_k_similarity: average cosine similarity across top-k recommendations
    - cooccurrence_hit_rate_at_k: for customers with >= 2 distinct purchased items,
      holds out one purchased item and checks if recommendations from another purchased
      item include the held-out item in top-k (leave-one-item co-occurrence check).
    """
    n_products = len(similarity_df)
    if n_products < 2:
        return {
            "catalog_size": n_products,
            "catalog_coverage": 0.0,
            "mean_top_k_similarity": 0.0,
            "cooccurrence_hit_rate_at_k": 0.0,
            "evaluated_customers": 0,
            "note": "Insufficient products for evaluation.",
        }

    sim_values = similarity_df.values.copy()
    np.fill_diagonal(sim_values, -1.0)
    k_eff = min(top_n, n_products - 1)
    top_scores = np.sort(sim_values, axis=1)[:, -k_eff:]
    has_positive_neighbor = (top_scores.max(axis=1) > 0).mean()
    mean_top_k_sim = float(np.mean(top_scores))

    # Leave-one-out co-occurrence check on multi-item customers
    rng = np.random.default_rng(random_state)
    multi_buyers = purchase_matrix[(purchase_matrix > 0).sum(axis=1) >= 2]
    if len(multi_buyers) > max_eval_customers:
        sample_idx = rng.choice(multi_buyers.index, size=max_eval_customers, replace=False)
        multi_buyers = multi_buyers.loc[sample_idx]

    hits = 0
    evaluated = 0
    cols = np.array(purchase_matrix.columns)
    for _, row in multi_buyers.iterrows():
        bought = cols[row.values > 0]
        if len(bought) < 2:
            continue
        chosen = rng.choice(bought, size=2, replace=False)
        seed_item, target_item = str(chosen[0]), str(chosen[1])
        recs = (
            similarity_df[seed_item]
            .drop(labels=[seed_item], errors="ignore")
            .nlargest(k_eff)
            .index.tolist()
        )
        if target_item in recs:
            hits += 1
        evaluated += 1

    hit_rate = float(hits / evaluated) if evaluated > 0 else 0.0
    return {
        "catalog_size": int(n_products),
        "catalog_coverage": round(float(has_positive_neighbor), 4),
        "mean_top_k_similarity": round(mean_top_k_sim, 4),
        "cooccurrence_hit_rate_at_k": round(hit_rate, 4),
        "evaluated_customers": int(evaluated),
        "top_n": int(k_eff),
        "note": (
            "Explicit user ratings are unavailable in transaction logs; evaluation uses "
            "offline co-occurrence hit-rate@k, catalog coverage, and mean top-k cosine similarity."
        ),
    }


def _save_similarity_heatmap(
    similarity_df: pd.DataFrame,
    catalog: dict[str, dict[str, Any]],
    output_dir: Path,
    top_m: int = 15,
) -> Path | None:
    """Save a heatmap of cosine similarities for the top-M most popular products."""
    if similarity_df.empty:
        return None
    output_dir.mkdir(parents=True, exist_ok=True)
    top_items = sorted(
        [p for p in catalog if p in similarity_df.index],
        key=lambda p: catalog[p]["unique_customers"],
        reverse=True,
    )[:top_m]
    if len(top_items) < 2:
        return None

    sub = similarity_df.loc[top_items, top_items]
    short_labels = [p[:28] + ("..." if len(p) > 28 else "") for p in top_items]
    sub_plot = pd.DataFrame(sub.values, index=short_labels, columns=short_labels)

    fig, ax = plt.subplots(figsize=(12, 9))
    sns.heatmap(
        sub_plot,
        cmap="YlGnBu",
        annot=True,
        fmt=".2f",
        linewidths=0.4,
        cbar_kws={"label": "Cosine Similarity"},
        ax=ax,
    )
    ax.set_title("Product Similarity Heatmap (Top 15 Popular Products)", fontsize=13, fontweight="bold", pad=12)
    plt.xticks(rotation=45, ha="right", fontsize=8.5)
    plt.yticks(fontsize=8.5)
    plt.tight_layout()
    out_path = output_dir / "product_similarity_heatmap.png"
    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def build_and_save_similarity_model(
    df: pd.DataFrame,
    min_customer_purchases: int = 2,
    models_dir: str | Path | None = None,
    visuals_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Train and persist the item-based cosine similarity matrix and product catalog."""
    m_dir = Path(models_dir) if models_dir else MODELS_DIR
    v_dir = Path(visuals_dir) if visuals_dir else VISUALIZATIONS_DIR
    m_dir.mkdir(parents=True, exist_ok=True)

    purchase_matrix, catalog = build_purchase_matrix(
        df, min_customer_purchases=min_customer_purchases
    )
    similarity_df = compute_similarity_matrix(purchase_matrix)
    eval_metrics = evaluate_recommendations(similarity_df, purchase_matrix, top_n=5)

    sim_path = m_dir / "product_similarity.pkl"
    catalog_path = m_dir / "product_catalog.json"

    joblib.dump(similarity_df, sim_path, compress=3)
    with open(catalog_path, "w", encoding="utf-8") as f:
        json.dump(
            {"catalog": catalog, "evaluation": eval_metrics},
            f,
            indent=2,
        )

    heatmap_path = _save_similarity_heatmap(similarity_df, catalog, v_dir)
    logger.info(
        "Saved product similarity matrix (%s) to %s",
        similarity_df.shape,
        sim_path,
    )

    return {
        "purchase_matrix": purchase_matrix,
        "similarity_df": similarity_df,
        "catalog": catalog,
        "evaluation": eval_metrics,
        "heatmap_path": heatmap_path,
    }


def load_recommendation_artifacts(
    models_dir: str | Path | None = None,
) -> tuple[pd.DataFrame, dict[str, dict[str, Any]], dict[str, Any]]:
    """Load saved product similarity DataFrame and catalog metadata."""
    m_dir = Path(models_dir) if models_dir else MODELS_DIR
    sim_path = m_dir / "product_similarity.pkl"
    catalog_path = m_dir / "product_catalog.json"

    if not sim_path.exists():
        raise FileNotFoundError(
            f"Product similarity model not found at {sim_path}. Run src/recommendation.py first."
        )

    similarity_df = joblib.load(sim_path)
    catalog: dict[str, dict[str, Any]] = {}
    evaluation: dict[str, Any] = {}
    if catalog_path.exists():
        with open(catalog_path, "r", encoding="utf-8") as f:
            payload = json.load(f)
            catalog = payload.get("catalog", {})
            evaluation = payload.get("evaluation", {})
    return similarity_df, catalog, evaluation


def recommend_products(
    product_name: str,
    similarity_matrix: pd.DataFrame | None = None,
    top_n: int = 5,
    catalog_info: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Return top-N similar products for a given product name with safe error handling."""
    if not isinstance(product_name, str) or not product_name.strip():
        return {
            "found": False,
            "query": str(product_name) if product_name is not None else "",
            "matched_product": None,
            "recommendations": [],
            "suggestions": [],
            "message": "Please enter a valid non-empty product name.",
        }

    if similarity_matrix is None:
        similarity_matrix, loaded_catalog, _ = load_recommendation_artifacts()
        catalog_info = catalog_info or loaded_catalog

    if similarity_matrix.empty:
        return {
            "found": False,
            "query": product_name,
            "matched_product": None,
            "recommendations": [],
            "suggestions": [],
            "message": "The product similarity matrix is empty.",
        }

    normalized_query = " ".join(product_name.strip().split())
    upper_map = {str(col).upper(): str(col) for col in similarity_matrix.columns}
    matched = upper_map.get(normalized_query.upper())

    if matched is None:
        all_products = list(similarity_matrix.columns)
        substring_matches = [
            p for p in all_products if normalized_query.upper() in p.upper()
        ][:5]
        close_matches = difflib.get_close_matches(
            normalized_query.upper(), list(upper_map.keys()), n=5, cutoff=0.45
        )
        fuzzy_suggestions = [upper_map[k] for k in close_matches]
        suggestions = list(dict.fromkeys(substring_matches + fuzzy_suggestions))[:5]
        return {
            "found": False,
            "query": normalized_query,
            "matched_product": None,
            "recommendations": [],
            "suggestions": suggestions,
            "message": (
                f"Product '{normalized_query}' was not found in the eligible product catalog. "
                "Please verify the spelling or choose one of the suggested products."
            ),
        }

    scores = similarity_matrix[matched].drop(labels=[matched], errors="ignore")
    positive_scores = scores[scores > 0].sort_values(ascending=False).head(top_n)

    if positive_scores.empty:
        return {
            "found": True,
            "query": normalized_query,
            "matched_product": matched,
            "recommendations": [],
            "suggestions": [],
            "message": (
                f"'{matched}' has insufficient co-purchase history to generate recommendations."
            ),
        }

    recommendations = []
    for prod, score in positive_scores.items():
        meta = (catalog_info or {}).get(str(prod), {})
        recommendations.append(
            {
                "product": str(prod),
                "similarity_score": round(float(score), 4),
                "unique_customers": meta.get("unique_customers"),
                "avg_unit_price": meta.get("avg_unit_price"),
            }
        )

    return {
        "found": True,
        "query": normalized_query,
        "matched_product": matched,
        "recommendations": recommendations,
        "suggestions": [],
        "message": f"Showing top {len(recommendations)} products similar to '{matched}'.",
    }


if __name__ == "__main__":
    cleaned = pd.read_csv(CLEANED_CSV_PATH)
    res = build_and_save_similarity_model(cleaned, min_customer_purchases=2)
    print("Matrix shape:", res["purchase_matrix"].shape)
    print("Evaluation:", res["evaluation"])
    sample = recommend_products("GREEN VINTAGE SPOT BEAKER", res["similarity_df"], catalog_info=res["catalog"])
    print("\nSample recommendations for GREEN VINTAGE SPOT BEAKER:")
    for item in sample["recommendations"]:
        print(f" - {item['product']} (similarity={item['similarity_score']})")
