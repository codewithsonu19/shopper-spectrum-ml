"""Customer segmentation via KMeans clustering, evaluation, persistence, and inference."""

from __future__ import annotations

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
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import (
    CLUSTER_METADATA_PATH,
    KMEANS_MODEL_PATH,
    RFM_CLUSTERED_PATH,
    SCALER_PATH,
    SEGMENT_INFO,
    VISUALIZATIONS_DIR,
)
from src.rfm_analysis import RFM_FEATURES, transform_rfm

logger = logging.getLogger(__name__)


def evaluate_kmeans_range(
    X_scaled: np.ndarray | pd.DataFrame,
    k_range: range = range(2, 9),
    random_state: int = 42,
) -> pd.DataFrame:
    """Compute Inertia (Elbow) and Silhouette Score across candidate cluster counts."""
    results: list[dict[str, float | int]] = []
    n_samples = len(X_scaled)
    for k in k_range:
        if k < 2 or k >= n_samples:
            continue
        model = KMeans(n_clusters=k, random_state=random_state, n_init=10)
        labels = model.fit_predict(X_scaled)
        sil = float(silhouette_score(X_scaled, labels)) if len(set(labels)) > 1 else 0.0
        results.append(
            {
                "k": int(k),
                "inertia": round(float(model.inertia_), 4),
                "silhouette_score": round(sil, 4),
            }
        )
    return pd.DataFrame(results)


def interpret_clusters(rfm_with_clusters: pd.DataFrame) -> tuple[pd.DataFrame, dict[int, str]]:
    """Dynamically label clusters from actual RFM centroids (never hardcoded IDs).

    Computes a composite RFM rank score per cluster:
      score = rank(Frequency, asc) + rank(Monetary, asc) + rank(Recency, desc)
    Higher score indicates more recent, frequent, and high-spending customers.
    """
    profile = (
        rfm_with_clusters.groupby("Cluster", as_index=False)
        .agg(
            CustomerCount=("CustomerID", "count"),
            RecencyMean=("Recency", "mean"),
            RecencyMedian=("Recency", "median"),
            FrequencyMean=("Frequency", "mean"),
            FrequencyMedian=("Frequency", "median"),
            MonetaryMean=("Monetary", "mean"),
            MonetaryMedian=("Monetary", "median"),
        )
    )

    profile["CustomerSharePct"] = (
        profile["CustomerCount"] / profile["CustomerCount"].sum() * 100
    ).round(2)

    # Composite value ranking: low Recency, high Frequency, high Monetary
    score = (
        profile["FrequencyMean"].rank(ascending=True)
        + profile["MonetaryMean"].rank(ascending=True)
        + profile["RecencyMean"].rank(ascending=False)
    )
    profile["ValueScore"] = score
    profile = profile.sort_values(
        by=["ValueScore", "MonetaryMean", "FrequencyMean"],
        ascending=[False, False, False],
    ).reset_index(drop=True)

    n_clusters = len(profile)
    if n_clusters == 4:
        ordered_labels = ["High-Value", "Regular", "Occasional", "At-Risk"]
    elif n_clusters == 3:
        ordered_labels = ["High-Value", "Regular", "At-Risk"]
    else:
        ordered_labels = [f"Segment {i + 1}" for i in range(n_clusters)]

    profile["Segment"] = ordered_labels
    cluster_to_segment = {
        int(row["Cluster"]): str(row["Segment"]) for _, row in profile.iterrows()
    }

    numeric_cols = [
        "RecencyMean",
        "RecencyMedian",
        "FrequencyMean",
        "FrequencyMedian",
        "MonetaryMean",
        "MonetaryMedian",
    ]
    profile[numeric_cols] = profile[numeric_cols].round(2)
    return profile, cluster_to_segment


def _save_clustering_visuals(
    eval_df: pd.DataFrame,
    rfm_clustered: pd.DataFrame,
    chosen_k: int,
    output_dir: Path,
) -> list[Path]:
    """Save Elbow + Silhouette curves and 2D/3D RFM cluster plots."""
    output_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []

    # 1. Elbow & Silhouette Plot
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(eval_df["k"], eval_df["inertia"], marker="o", linewidth=2.4, color="#1E3A8A")
    axes[0].axvline(chosen_k, linestyle="--", color="#0EA5E9", label=f"Selected k={chosen_k}")
    axes[0].set_title("Elbow Method (Inertia vs. k)", fontsize=13, fontweight="bold")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia (Within-Cluster SSE)")
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)

    axes[1].plot(eval_df["k"], eval_df["silhouette_score"], marker="s", linewidth=2.4, color="#0EA5E9")
    axes[1].axvline(chosen_k, linestyle="--", color="#1E3A8A", label=f"Selected k={chosen_k}")
    axes[1].set_title("Silhouette Score vs. k", fontsize=13, fontweight="bold")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    elbow_path = output_dir / "elbow_silhouette.png"
    fig.savefig(elbow_path, dpi=180)
    plt.close(fig)
    saved.append(elbow_path)

    # 2. Cluster Scatter Plots (Recency vs Monetary & Frequency vs Monetary)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    for seg_name, group in rfm_clustered.groupby("Segment"):
        color = SEGMENT_INFO.get(seg_name, {}).get("color", "#64748B")
        axes[0].scatter(
            group["Recency"],
            np.log1p(group["Monetary"]),
            label=seg_name,
            alpha=0.65,
            s=26,
            color=color,
        )
        axes[1].scatter(
            np.log1p(group["Frequency"]),
            np.log1p(group["Monetary"]),
            label=seg_name,
            alpha=0.65,
            s=26,
            color=color,
        )

    axes[0].set_title("Customer Segments: Recency vs. Log Monetary", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Recency (days)")
    axes[0].set_ylabel("log1p(Monetary £)")
    axes[0].legend(title="Segment")
    axes[0].grid(True, alpha=0.25)

    axes[1].set_title("Customer Segments: Log Frequency vs. Log Monetary", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("log1p(Frequency)")
    axes[1].set_ylabel("log1p(Monetary £)")
    axes[1].legend(title="Segment")
    axes[1].grid(True, alpha=0.25)

    plt.tight_layout()
    scatter_path = output_dir / "customer_clusters_scatter.png"
    fig.savefig(scatter_path, dpi=180)
    plt.close(fig)
    saved.append(scatter_path)

    # 3. 3D RFM Cluster Visualization
    fig = plt.figure(figsize=(10, 7))
    ax = fig.add_subplot(111, projection="3d")
    for seg_name, group in rfm_clustered.groupby("Segment"):
        color = SEGMENT_INFO.get(seg_name, {}).get("color", "#64748B")
        ax.scatter(
            group["Recency"],
            np.log1p(group["Frequency"]),
            np.log1p(group["Monetary"]),
            label=seg_name,
            alpha=0.6,
            s=20,
            color=color,
        )
    ax.set_title("3D Customer Segmentation (RFM Space)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Recency (days)")
    ax.set_ylabel("log1p(Frequency)")
    ax.set_zlabel("log1p(Monetary)")
    ax.legend(title="Segment")
    plt.tight_layout()
    plot3d_path = output_dir / "customer_clusters_3d.png"
    fig.savefig(plot3d_path, dpi=180)
    plt.close(fig)
    saved.append(plot3d_path)

    return saved


def train_and_save_clustering(
    rfm_df: pd.DataFrame,
    n_clusters: int = 4,
    random_state: int = 42,
    models_dir: str | Path | None = None,
    visuals_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Scale RFM features, evaluate candidate k values, train KMeans, and save artifacts."""
    m_dir = Path(models_dir) if models_dir else KMEANS_MODEL_PATH.parent
    v_dir = Path(visuals_dir) if visuals_dir else VISUALIZATIONS_DIR
    m_dir.mkdir(parents=True, exist_ok=True)

    log_rfm, skew_report = transform_rfm(rfm_df)
    scaler = StandardScaler()
    X_scaled_arr = scaler.fit_transform(log_rfm)
    X_scaled = pd.DataFrame(X_scaled_arr, columns=RFM_FEATURES, index=rfm_df.index)

    eval_df = evaluate_kmeans_range(X_scaled, k_range=range(2, 9), random_state=random_state)

    kmeans = KMeans(n_clusters=n_clusters, random_state=random_state, n_init=10)
    cluster_labels = kmeans.fit_predict(X_scaled)
    chosen_sil = float(silhouette_score(X_scaled, cluster_labels)) if len(set(cluster_labels)) > 1 else 0.0

    rfm_clustered = rfm_df.copy()
    rfm_clustered["Cluster"] = cluster_labels.astype(int)
    profile_df, cluster_to_segment = interpret_clusters(rfm_clustered)
    rfm_clustered["Segment"] = rfm_clustered["Cluster"].map(cluster_to_segment)

    # Persist model artifacts
    kmeans_path = m_dir / "kmeans_model.pkl"
    scaler_path = m_dir / "scaler.pkl"
    metadata_path = m_dir / "cluster_metadata.json"
    clustered_csv_path = m_dir / "rfm_clustered.csv"

    joblib.dump(kmeans, kmeans_path)
    joblib.dump(scaler, scaler_path)
    rfm_clustered.to_csv(clustered_csv_path, index=False)

    metadata = {
        "n_clusters": int(n_clusters),
        "random_state": int(random_state),
        "inertia": round(float(kmeans.inertia_), 4),
        "silhouette_score": round(chosen_sil, 4),
        "skewness": skew_report,
        "cluster_to_segment": {str(k): v for k, v in cluster_to_segment.items()},
        "evaluation_table": eval_df.to_dict(orient="records"),
        "cluster_profiles": profile_df.to_dict(orient="records"),
    }
    with open(metadata_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    visual_paths = _save_clustering_visuals(eval_df, rfm_clustered, n_clusters, v_dir)
    logger.info(
        "Saved KMeans (k=%d, silhouette=%.4f) and scaler to %s",
        n_clusters,
        chosen_sil,
        m_dir,
    )

    return {
        "kmeans": kmeans,
        "scaler": scaler,
        "eval_df": eval_df,
        "profile_df": profile_df,
        "cluster_to_segment": cluster_to_segment,
        "rfm_clustered": rfm_clustered,
        "metadata": metadata,
        "visual_paths": visual_paths,
    }


def load_clustering_artifacts(
    models_dir: str | Path | None = None,
) -> tuple[KMeans, StandardScaler, dict[int, str], dict[str, Any]]:
    """Load persisted KMeans model, StandardScaler, and cluster-to-segment mapping."""
    m_dir = Path(models_dir) if models_dir else KMEANS_MODEL_PATH.parent
    kmeans_path = m_dir / "kmeans_model.pkl"
    scaler_path = m_dir / "scaler.pkl"
    metadata_path = m_dir / "cluster_metadata.json"

    if not kmeans_path.exists() or not scaler_path.exists():
        raise FileNotFoundError(
            f"Trained clustering artifacts not found in {m_dir}. Run src/clustering.py first."
        )

    kmeans = joblib.load(kmeans_path)
    scaler = joblib.load(scaler_path)
    metadata: dict[str, Any] = {}
    cluster_to_segment: dict[int, str] = {}
    if metadata_path.exists():
        with open(metadata_path, "r", encoding="utf-8") as f:
            metadata = json.load(f)
        cluster_to_segment = {int(k): v for k, v in metadata.get("cluster_to_segment", {}).items()}

    return kmeans, scaler, cluster_to_segment, metadata


def predict_customer_segment(
    recency: float,
    frequency: float,
    monetary: float,
    model: KMeans | None = None,
    scaler: StandardScaler | None = None,
    cluster_mapping: dict[int, str] | None = None,
) -> dict[str, Any]:
    """Predict the customer segment from Recency, Frequency, and Monetary inputs."""
    for name, val in [("Recency", recency), ("Frequency", frequency), ("Monetary", monetary)]:
        if val is None or not np.isfinite(float(val)):
            raise ValueError(f"{name} must be a valid finite number.")
        if float(val) < 0:
            raise ValueError(f"{name} cannot be negative (received {val}).")

    if model is None or scaler is None or cluster_mapping is None:
        loaded_model, loaded_scaler, loaded_mapping, _ = load_clustering_artifacts()
        model = model or loaded_model
        scaler = scaler or loaded_scaler
        cluster_mapping = cluster_mapping or loaded_mapping

    input_df = pd.DataFrame(
        [[float(recency), float(frequency), float(monetary)]],
        columns=RFM_FEATURES,
    )
    log_input = np.log1p(input_df)
    scaled_input = pd.DataFrame(scaler.transform(log_input), columns=RFM_FEATURES)
    cluster_id = int(model.predict(scaled_input)[0])
    segment = cluster_mapping.get(cluster_id, f"Cluster {cluster_id}")
    info = SEGMENT_INFO.get(
        segment,
        {
            "color": "#2563EB",
            "badge_bg": "#DBEAFE",
            "badge_text": "#1D4ED8",
            "description": "Customer segment predicted from RFM clustering centroids.",
            "action": "Tailor engagement based on customer recency, frequency, and spend.",
        },
    )

    return {
        "cluster_id": cluster_id,
        "segment": segment,
        "description": info["description"],
        "action": info["action"],
        "color": info["color"],
        "badge_bg": info["badge_bg"],
        "badge_text": info["badge_text"],
        "rfm_input": {
            "Recency": float(recency),
            "Frequency": float(frequency),
            "Monetary": float(monetary),
        },
    }


if __name__ == "__main__":
    from src.config import CLEANED_CSV_PATH
    from src.rfm_analysis import compute_rfm

    cleaned = pd.read_csv(CLEANED_CSV_PATH)
    rfm, ref_date = compute_rfm(cleaned)
    print(f"Computed RFM for {len(rfm)} customers (reference date: {ref_date})")
    artifacts = train_and_save_clustering(rfm, n_clusters=4)
    print("\nEvaluation Table:")
    print(artifacts["eval_df"].to_string(index=False))
    print("\nCluster Profiles:")
    print(artifacts["profile_df"].to_string(index=False))
