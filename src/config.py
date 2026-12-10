"""Central configuration paths and segment metadata for Shopper Spectrum."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODELS_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"
VISUALIZATIONS_DIR = ASSETS_DIR / "visualizations"
NOTEBOOKS_DIR = BASE_DIR / "notebooks"

RAW_EXCEL_PATH = DATA_DIR / "Online Retail.xlsx"
RAW_CSV_PATH = DATA_DIR / "online_retail.csv"
CLEANED_CSV_PATH = DATA_DIR / "cleaned_retail.csv"

KMEANS_MODEL_PATH = MODELS_DIR / "kmeans_model.pkl"
SCALER_PATH = MODELS_DIR / "scaler.pkl"
SIMILARITY_MODEL_PATH = MODELS_DIR / "product_similarity.pkl"
CLUSTER_METADATA_PATH = MODELS_DIR / "cluster_metadata.json"
RFM_CLUSTERED_PATH = MODELS_DIR / "rfm_clustered.csv"
PRODUCT_CATALOG_PATH = MODELS_DIR / "product_catalog.json"

SEGMENT_INFO = {
    "High-Value": {
        "color": "#0EA5E9",
        "badge_bg": "#E0F2FE",
        "badge_text": "#0369A1",
        "description": (
            "Recent, frequent, and high-spending loyal customers who drive a "
            "disproportionate share of total e-commerce revenue."
        ),
        "action": (
            "Enroll in VIP loyalty tiers, offer early access to new collections, "
            "personalized concierge bundles, and exclusive retention rewards."
        ),
    },
    "Regular": {
        "color": "#2563EB",
        "badge_bg": "#DBEAFE",
        "badge_text": "#1D4ED8",
        "description": (
            "Consistent repeat buyers with healthy purchase frequency and "
            "solid order values over the year."
        ),
        "action": (
            "Upsell with cross-category product recommendations, multi-buy "
            "discounts, and points-based repeat-purchase incentives."
        ),
    },
    "Occasional": {
        "color": "#06B6D4",
        "badge_bg": "#CFFAFE",
        "badge_text": "#0E7490",
        "description": (
            "Moderate or recently acquired shoppers who buy infrequently and "
            "currently generate lower cumulative spend."
        ),
        "action": (
            "Nurture with personalized product discovery emails, second-order "
            "vouchers, and curated seasonal lookbooks to increase frequency."
        ),
    },
    "At-Risk": {
        "color": "#F59E0B",
        "badge_bg": "#FEF3C7",
        "badge_text": "#B45309",
        "description": (
            "Customers who have not purchased for a long period and show low "
            "historical order frequency and spend."
        ),
        "action": (
            "Launch targeted win-back campaigns with time-limited reactivation "
            "discounts, reminder emails, and feedback surveys."
        ),
    },
}

DATASET_SOURCE_INFO = {
    "name": "Online Retail Dataset (UCI Machine Learning Repository, ID 352)",
    "author": "Daqing Chen, School of Engineering, London South Bank University",
    "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
    "url": "https://archive.ics.uci.edu/dataset/352/online+retail",
}
