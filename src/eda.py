"""Exploratory Data Analysis (EDA) computations and visual chart generation."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import matplotlib
if "inline" not in matplotlib.get_backend().lower():
    matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.config import CLEANED_CSV_PATH, VISUALIZATIONS_DIR

logger = logging.getLogger(__name__)

PALETTE = ["#0F172A", "#1E3A8A", "#2563EB", "#0EA5E9", "#06B6D4", "#38BDF8"]


def _configure_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.facecolor": "#FFFFFF",
            "axes.facecolor": "#FFFFFF",
            "axes.edgecolor": "#CBD5E1",
            "axes.titleweight": "bold",
            "axes.labelcolor": "#0F172A",
            "text.color": "#0F172A",
            "xtick.color": "#334155",
            "ytick.color": "#334155",
        }
    )


def compute_eda_summary(df: pd.DataFrame) -> dict[str, Any]:
    """Compute core e-commerce KPIs and summary tables from cleaned transactions."""
    data = df.copy()
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"])

    monthly_revenue = (
        data.assign(YearMonth=data["InvoiceDate"].dt.to_period("M").astype(str))
        .groupby("YearMonth", as_index=False)
        .agg(Revenue=("TotalAmount", "sum"), Transactions=("InvoiceNo", "nunique"))
        .sort_values("YearMonth")
    )

    country_sales = (
        data.groupby("Country", as_index=False)
        .agg(
            Revenue=("TotalAmount", "sum"),
            Transactions=("InvoiceNo", "nunique"),
            Customers=("CustomerID", "nunique"),
        )
        .sort_values("Revenue", ascending=False)
    )

    top_products_qty = (
        data.groupby("Description", as_index=False)
        .agg(
            TotalQuantity=("Quantity", "sum"),
            TotalRevenue=("TotalAmount", "sum"),
            UniqueCustomers=("CustomerID", "nunique"),
        )
        .sort_values("TotalQuantity", ascending=False)
        .head(10)
    )

    top_products_rev = (
        data.groupby("Description", as_index=False)
        .agg(
            TotalRevenue=("TotalAmount", "sum"),
            TotalQuantity=("Quantity", "sum"),
            UniqueCustomers=("CustomerID", "nunique"),
        )
        .sort_values("TotalRevenue", ascending=False)
        .head(10)
    )

    customer_spend = data.groupby("CustomerID")["TotalAmount"].sum()
    customer_freq = data.groupby("CustomerID")["InvoiceNo"].nunique()
    transaction_spend = data.groupby("InvoiceNo")["TotalAmount"].sum()

    return {
        "total_line_items": int(len(data)),
        "total_transactions": int(data["InvoiceNo"].nunique()),
        "total_customers": int(data["CustomerID"].nunique()),
        "total_products": int(data["Description"].nunique()),
        "total_countries": int(data["Country"].nunique()),
        "total_revenue": float(data["TotalAmount"].sum()),
        "avg_order_value": float(transaction_spend.mean()),
        "median_order_value": float(transaction_spend.median()),
        "date_min": str(data["InvoiceDate"].min()),
        "date_max": str(data["InvoiceDate"].max()),
        "monthly_revenue": monthly_revenue,
        "country_sales": country_sales,
        "top_products_qty": top_products_qty,
        "top_products_rev": top_products_rev,
        "customer_spend_stats": customer_spend.describe().to_dict(),
        "customer_freq_stats": customer_freq.describe().to_dict(),
        "transaction_spend_stats": transaction_spend.describe().to_dict(),
    }


def generate_eda_visualizations(
    df: pd.DataFrame,
    rfm_df: pd.DataFrame | None = None,
    output_dir: str | Path = VISUALIZATIONS_DIR,
) -> list[Path]:
    """Generate and save publication-ready EDA visualizations into assets/visualizations/."""
    _configure_style()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []

    summary = compute_eda_summary(df)
    data = df.copy()
    data["InvoiceDate"] = pd.to_datetime(data["InvoiceDate"])

    # 1. Monthly Revenue Trend
    fig, ax = plt.subplots(figsize=(11, 5))
    monthly = summary["monthly_revenue"]
    ax.plot(monthly["YearMonth"], monthly["Revenue"], marker="o", linewidth=2.5, color="#2563EB")
    ax.fill_between(range(len(monthly)), monthly["Revenue"], color="#0EA5E9", alpha=0.14)
    ax.set_title("Monthly Revenue Trend (Dec 2010 – Dec 2011)", fontsize=14, pad=12)
    ax.set_xlabel("Month")
    ax.set_ylabel("Revenue (£)")
    plt.xticks(rotation=45, ha="right")
    ax.yaxis.set_major_formatter(lambda x, _: f"£{x/1000:,.0f}k")
    plt.tight_layout()
    p1 = out_dir / "monthly_revenue_trend.png"
    fig.savefig(p1, dpi=180)
    plt.close(fig)
    saved_paths.append(p1)

    # 2. Top 10 Countries by Revenue (excluding UK in inset or showing top 10 overall + top 10 non-UK)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5.5))
    top_countries = summary["country_sales"].head(10).sort_values("Revenue")
    axes[0].barh(top_countries["Country"], top_countries["Revenue"], color="#1E3A8A")
    axes[0].set_title("Top 10 Countries by Revenue (Overall)", fontsize=12)
    axes[0].set_xlabel("Revenue (£)")
    axes[0].xaxis.set_major_formatter(lambda x, _: f"£{x/1e6:.1f}M" if x >= 1e6 else f"£{x/1e3:.0f}k")

    non_uk = summary["country_sales"][summary["country_sales"]["Country"] != "United Kingdom"].head(10).sort_values("Revenue")
    axes[1].barh(non_uk["Country"], non_uk["Revenue"], color="#0EA5E9")
    axes[1].set_title("Top 10 International Markets (Excl. UK)", fontsize=12)
    axes[1].set_xlabel("Revenue (£)")
    axes[1].xaxis.set_major_formatter(lambda x, _: f"£{x/1000:.0f}k")
    plt.tight_layout()
    p2 = out_dir / "top_countries_sales.png"
    fig.savefig(p2, dpi=180)
    plt.close(fig)
    saved_paths.append(p2)

    # 3. Top 10 Selling Products (by Quantity and by Revenue)
    fig, axes = plt.subplots(1, 2, figsize=(15, 6))
    top_qty = summary["top_products_qty"].sort_values("TotalQuantity")
    axes[0].barh(top_qty["Description"].str.slice(0, 35), top_qty["TotalQuantity"], color="#2563EB")
    axes[0].set_title("Top 10 Products by Units Sold", fontsize=12)
    axes[0].set_xlabel("Units Sold")

    top_rev = summary["top_products_rev"].sort_values("TotalRevenue")
    axes[1].barh(top_rev["Description"].str.slice(0, 35), top_rev["TotalRevenue"], color="#06B6D4")
    axes[1].set_title("Top 10 Products by Revenue", fontsize=12)
    axes[1].set_xlabel("Revenue (£)")
    axes[1].xaxis.set_major_formatter(lambda x, _: f"£{x/1000:.0f}k")
    plt.tight_layout()
    p3 = out_dir / "top_10_products.png"
    fig.savefig(p3, dpi=180)
    plt.close(fig)
    saved_paths.append(p3)

    # 4. Customer & Transaction Monetary Distributions
    customer_spend = data.groupby("CustomerID")["TotalAmount"].sum()
    transaction_spend = data.groupby("InvoiceNo")["TotalAmount"].sum()
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    sns.histplot(
        transaction_spend[transaction_spend <= transaction_spend.quantile(0.95)],
        bins=40,
        kde=True,
        color="#1E3A8A",
        ax=axes[0],
    )
    axes[0].set_title("Per-Transaction (Invoice) Value (<=95th Pct)", fontsize=11)
    axes[0].set_xlabel("Invoice Total (£)")

    sns.histplot(
        customer_spend[customer_spend <= customer_spend.quantile(0.95)],
        bins=40,
        kde=True,
        color="#2563EB",
        ax=axes[1],
    )
    axes[1].set_title("Customer Spend Distribution (<=95th Pct)", fontsize=11)
    axes[1].set_xlabel("Total Customer Spend (£)")

    sns.histplot(np.log1p(customer_spend), bins=40, kde=True, color="#0EA5E9", ax=axes[2])
    axes[2].set_title("Log-Transformed Customer Spend", fontsize=11)
    axes[2].set_xlabel("log1p(Total Spend)")
    plt.tight_layout()
    p4 = out_dir / "customer_spending_distribution.png"
    fig.savefig(p4, dpi=180)
    plt.close(fig)
    saved_paths.append(p4)

    # 5. Purchase Frequency Distribution
    customer_freq = data.groupby("CustomerID")["InvoiceNo"].nunique()
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    sns.histplot(customer_freq[customer_freq <= 20], bins=20, color="#1E3A8A", ax=axes[0])
    axes[0].set_title("Purchase Frequency Distribution (1–20 Orders)", fontsize=12)
    axes[0].set_xlabel("Number of Unique Invoices")

    sns.histplot(np.log1p(customer_freq), bins=30, kde=True, color="#06B6D4", ax=axes[1])
    axes[1].set_title("Log-Transformed Purchase Frequency", fontsize=12)
    axes[1].set_xlabel("log1p(Frequency)")
    plt.tight_layout()
    p5 = out_dir / "purchase_frequency_distribution.png"
    fig.savefig(p5, dpi=180)
    plt.close(fig)
    saved_paths.append(p5)

    # 6. RFM Distributions (if provided)
    if rfm_df is not None and not rfm_df.empty:
        fig, axes = plt.subplots(2, 3, figsize=(15, 8))
        for idx, (col, color) in enumerate(zip(["Recency", "Frequency", "Monetary"], ["#1E3A8A", "#2563EB", "#0EA5E9"])):
            series = rfm_df[col]
            capped = series[series <= series.quantile(0.98)] if col != "Recency" else series
            sns.histplot(capped, bins=35, kde=True, color=color, ax=axes[0, idx])
            axes[0, idx].set_title(f"{col} Distribution", fontsize=12)

            sns.histplot(np.log1p(series), bins=35, kde=True, color="#06B6D4", ax=axes[1, idx])
            axes[1, idx].set_title(f"log1p({col}) Distribution", fontsize=12)
        plt.tight_layout()
        p6 = out_dir / "rfm_distributions.png"
        fig.savefig(p6, dpi=180)
        plt.close(fig)
        saved_paths.append(p6)

    logger.info("Generated %d EDA charts in %s", len(saved_paths), out_dir)
    return saved_paths


if __name__ == "__main__":
    cleaned_df = pd.read_csv(CLEANED_CSV_PATH)
    eda_stats = compute_eda_summary(cleaned_df)
    print("Transactions:", eda_stats["total_transactions"])
    print("Customers:", eda_stats["total_customers"])
    print("Products:", eda_stats["total_products"])
    print("Revenue:", round(eda_stats["total_revenue"], 2))
    generate_eda_visualizations(cleaned_df)
