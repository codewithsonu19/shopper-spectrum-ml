"""SHOPPER SPECTRUM — Interactive E-Commerce Customer Analytics & Recommendation Dashboard."""

from __future__ import annotations

import html
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.clustering import load_clustering_artifacts, predict_customer_segment
from src.config import (
    CLEANED_CSV_PATH,
    DATASET_SOURCE_INFO,
    RFM_CLUSTERED_PATH,
    SEGMENT_INFO,
    VISUALIZATIONS_DIR,
)
from src.eda import compute_eda_summary
from src.recommendation import load_recommendation_artifacts, recommend_products

# ---------------------------------------------------------------------------
# Page configuration & custom CSS styling
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Shopper Spectrum | E-Commerce Intelligence",
    page_icon="🛒",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    color: #0F172A;
}

.stApp {
    background-color: #F8FAFC;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #FFFFFF 0%, #F1F5F9 100%);
    border-right: 1px solid #E2E8F0;
}

.hero-banner {
    background: linear-gradient(135deg, #0F172A 0%, #1E3A8A 55%, #0284C7 100%);
    color: #FFFFFF;
    padding: 1.75rem 2rem;
    border-radius: 16px;
    margin-bottom: 1.5rem;
    box-shadow: 0 10px 25px -5px rgba(15, 23, 42, 0.18);
}

.hero-title {
    font-size: 2rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    margin: 0;
    color: #FFFFFF;
}

.hero-tagline {
    font-size: 1rem;
    color: #BAE6FD;
    margin-top: 0.35rem;
    margin-bottom: 0;
    font-weight: 500;
}

.kpi-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-top: 4px solid #2563EB;
    border-radius: 14px;
    padding: 1.15rem 1.25rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    transition: transform 0.15s ease, box-shadow 0.15s ease;
}

.kpi-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 20px rgba(15, 23, 42, 0.08);
}

.kpi-label {
    font-size: 0.8rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.05em;
    color: #475569;
    margin-bottom: 0.35rem;
}

.kpi-value {
    font-size: 1.65rem;
    font-weight: 800;
    color: #0F172A;
    line-height: 1.2;
}

.kpi-sub {
    font-size: 0.78rem;
    color: #0EA5E9;
    font-weight: 600;
    margin-top: 0.25rem;
}

.section-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 14px;
    padding: 1.35rem 1.5rem;
    box-shadow: 0 2px 8px rgba(15, 23, 42, 0.04);
    margin-bottom: 1rem;
}

.rec-card {
    background: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-left: 5px solid #0EA5E9;
    border-radius: 12px;
    padding: 1rem 1.25rem;
    margin-bottom: 0.75rem;
    box-shadow: 0 2px 6px rgba(15, 23, 42, 0.04);
}

.rec-rank {
    display: inline-block;
    background: #E0F2FE;
    color: #0369A1;
    font-weight: 700;
    font-size: 0.78rem;
    padding: 0.2rem 0.6rem;
    border-radius: 999px;
    margin-right: 0.5rem;
}

.rec-title {
    font-size: 1.02rem;
    font-weight: 700;
    color: #0F172A;
}

.rec-meta {
    font-size: 0.85rem;
    color: #475569;
    margin-top: 0.35rem;
}

.segment-badge {
    display: inline-block;
    padding: 0.4rem 1rem;
    border-radius: 999px;
    font-weight: 700;
    font-size: 1.05rem;
    letter-spacing: 0.01em;
}

.sim-bar-bg {
    width: 100%;
    height: 7px;
    background: #E2E8F0;
    border-radius: 999px;
    margin-top: 0.55rem;
    overflow: hidden;
}

.sim-bar-fill {
    height: 100%;
    background: linear-gradient(90deg, #2563EB 0%, #06B6D4 100%);
    border-radius: 999px;
}

div[data-baseweb="tab-list"] {
    gap: 0.5rem;
}

button[data-baseweb="tab"] {
    background-color: #FFFFFF;
    border: 1px solid #E2E8F0;
    border-radius: 10px 10px 0 0;
    padding: 0.5rem 1rem;
    font-weight: 600;
    color: #1E3A8A;
}
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# ---------------------------------------------------------------------------
# Cached resource & data loaders (models loaded once, never retrained on rerun)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_cleaned_transactions() -> pd.DataFrame:
    if not CLEANED_CSV_PATH.exists():
        raise FileNotFoundError(
            f"Cleaned dataset missing at {CLEANED_CSV_PATH}. Run `python -m src.preprocessing`."
        )
    df = pd.read_csv(CLEANED_CSV_PATH)
    df["InvoiceDate"] = pd.to_datetime(df["InvoiceDate"])
    return df


@st.cache_data(show_spinner=False)
def load_eda_metrics() -> dict:
    df = load_cleaned_transactions()
    return compute_eda_summary(df)


@st.cache_data(show_spinner=False)
def load_rfm_clustered_data() -> pd.DataFrame:
    if not RFM_CLUSTERED_PATH.exists():
        raise FileNotFoundError(
            f"Clustered RFM table missing at {RFM_CLUSTERED_PATH}. Run `python -m src.clustering`."
        )
    return pd.read_csv(RFM_CLUSTERED_PATH)


@st.cache_resource(show_spinner=False)
def get_clustering_models():
    return load_clustering_artifacts()


@st.cache_resource(show_spinner=False)
def get_recommendation_models():
    return load_recommendation_artifacts()


def render_kpi_card(label: str, value: str, subtitle: str, accent: str = "#2563EB") -> None:
    st.markdown(
        f"""
        <div class="kpi-card" style="border-top-color: {accent};">
            <div class="kpi-label">{html.escape(label)}</div>
            <div class="kpi-value">{html.escape(value)}</div>
            <div class="kpi-sub">{html.escape(subtitle)}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_header() -> None:
    st.markdown(
        """
        <div class="hero-banner">
            <p class="hero-title">SHOPPER SPECTRUM</p>
            <p class="hero-tagline">Understand Customers. Discover Patterns. Recommend Smarter.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# Sidebar Navigation
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛒 Shopper Spectrum")
    st.caption("E-Commerce Customer & Product Analytics")
    page = st.radio(
        "Navigation",
        options=[
            "Home Dashboard",
            "Customer Segmentation",
            "Product Recommendation",
            "Analytics",
        ],
        label_visibility="collapsed",
    )
    st.divider()
    st.markdown("**ML Modules Loaded**")
    try:
        _, _, _, meta = get_clustering_models()
        sim_df, catalog, eval_rec = get_recommendation_models()
        st.success(f"KMeans Clustering (k={meta.get('n_clusters', 4)})")
        st.info(f"Item-CF Matrix ({len(sim_df):,} products)")
    except Exception as exc:
        st.error(f"Model initialization issue: {exc}")
    st.divider()
    st.caption(f"Source: {DATASET_SOURCE_INFO['name']}")
    st.caption(f"License: {DATASET_SOURCE_INFO['license']}")


render_header()


# ---------------------------------------------------------------------------
# PAGE 1: HOME DASHBOARD
# ---------------------------------------------------------------------------
if page == "Home Dashboard":
    try:
        eda = load_eda_metrics()
        rfm_clustered = load_rfm_clustered_data()
    except Exception as exc:
        st.error(f"Unable to load dashboard datasets: {exc}")
        st.stop()

    st.markdown(
        """
        <div class="section-card">
            <h4 style="margin-top:0; color:#1E3A8A;">Executive Overview</h4>
            <p style="margin-bottom:0; color:#334155;">
                <strong>Shopper Spectrum</strong> unifies transactional analytics, unsupervised
                <strong>RFM Customer Segmentation (KMeans)</strong>, and <strong>Item-Based Collaborative Filtering
                (Cosine Similarity)</strong> on real-world online retail transactions to support retention campaigns,
                VIP targeting, and intelligent cross-sell product discovery.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card(
            "Total Revenue",
            f"£{eda['total_revenue']:,.0f}",
            f"Avg Order £{eda['avg_order_value']:,.2f}",
            accent="#1E3A8A",
        )
    with k2:
        render_kpi_card(
            "Total Customers",
            f"{eda['total_customers']:,}",
            f"Across {eda['total_countries']} countries",
            accent="#2563EB",
        )
    with k3:
        render_kpi_card(
            "Total Transactions",
            f"{eda['total_transactions']:,}",
            f"{eda['total_line_items']:,} verified line items",
            accent="#0EA5E9",
        )
    with k4:
        render_kpi_card(
            "Total Products",
            f"{eda['total_products']:,}",
            "Distinct SKUs & descriptions",
            accent="#06B6D4",
        )

    st.markdown("<br>", unsafe_allow_html=True)

    c_left, c_right = st.columns([1.45, 1.0])
    with c_left:
        st.subheader("Monthly Revenue Trend")
        monthly = eda["monthly_revenue"]
        fig_m = px.area(
            monthly,
            x="YearMonth",
            y="Revenue",
            markers=True,
            color_discrete_sequence=["#2563EB"],
            labels={"YearMonth": "Month", "Revenue": "Revenue (£)"},
        )
        fig_m.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            margin=dict(l=10, r=10, t=20, b=10),
            hovermode="x unified",
        )
        st.plotly_chart(fig_m, width="stretch")

    with c_right:
        st.subheader("Customer Segment Distribution")
        seg_counts = (
            rfm_clustered["Segment"]
            .value_counts()
            .rename_axis("Segment")
            .reset_index(name="Customers")
        )
        color_map = {k: v["color"] for k, v in SEGMENT_INFO.items()}
        fig_seg = px.pie(
            seg_counts,
            names="Segment",
            values="Customers",
            hole=0.52,
            color="Segment",
            color_discrete_map=color_map,
        )
        fig_seg.update_traces(textposition="inside", textinfo="percent+label")
        fig_seg.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            margin=dict(l=10, r=10, t=20, b=10),
            showlegend=False,
        )
        st.plotly_chart(fig_seg, width="stretch")

    st.subheader("Top 10 Selling Products (by Revenue)")
    top_prod = eda["top_products_rev"].sort_values("TotalRevenue", ascending=True)
    fig_tp = px.bar(
        top_prod,
        x="TotalRevenue",
        y="Description",
        orientation="h",
        color="TotalQuantity",
        color_continuous_scale="Blues",
        labels={
            "TotalRevenue": "Total Revenue (£)",
            "Description": "Product",
            "TotalQuantity": "Units Sold",
        },
    )
    fig_tp.update_layout(
        plot_bgcolor="#FFFFFF",
        paper_bgcolor="#FFFFFF",
        height=400,
        margin=dict(l=10, r=10, t=15, b=10),
    )
    st.plotly_chart(fig_tp, width="stretch")


# ---------------------------------------------------------------------------
# PAGE 2: CUSTOMER SEGMENTATION
# ---------------------------------------------------------------------------
elif page == "Customer Segmentation":
    st.subheader("RFM Customer Segment Predictor")
    st.write(
        "Enter a customer's **Recency**, **Frequency**, and **Monetary** metrics to classify "
        "them using the trained StandardScaler + KMeans (`k=4`) model."
    )

    try:
        kmeans, scaler, cluster_mapping, metadata = get_clustering_models()
        rfm_clustered = load_rfm_clustered_data()
    except Exception as exc:
        st.error(f"Clustering models could not be loaded: {exc}")
        st.stop()

    with st.form("rfm_prediction_form"):
        col1, col2, col3 = st.columns(3)
        with col1:
            recency = st.number_input(
                "Recency (days since last purchase)",
                min_value=0,
                max_value=3650,
                value=30,
                step=1,
            )
        with col2:
            frequency = st.number_input(
                "Frequency (number of purchases)",
                min_value=0,
                max_value=5000,
                value=5,
                step=1,
            )
        with col3:
            monetary = st.number_input(
                "Monetary (total spending in £)",
                min_value=0.0,
                max_value=10000000.0,
                value=1500.0,
                step=50.0,
                format="%.2f",
            )
        submitted = st.form_submit_button(
            "Predict Customer Segment",
            type="primary",
            width="stretch",
        )

    if submitted:
        try:
            result = predict_customer_segment(
                recency=recency,
                frequency=frequency,
                monetary=monetary,
                model=kmeans,
                scaler=scaler,
                cluster_mapping=cluster_mapping,
            )
        except ValueError as exc:
            st.error(f"Invalid input: {exc}")
            st.stop()

        seg = result["segment"]
        st.markdown(
            f"""
            <div class="section-card" style="border-left: 6px solid {result['color']};">
                <div style="display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:0.75rem;">
                    <div>
                        <div style="font-size:0.85rem; font-weight:600; color:#475569; text-transform:uppercase;">
                            Predicted Customer Segment
                        </div>
                        <div style="margin-top:0.4rem;">
                            <span class="segment-badge" style="background:{result['badge_bg']}; color:{result['badge_text']};">
                                {html.escape(seg)}
                            </span>
                            <span style="margin-left:0.65rem; color:#64748B; font-size:0.9rem;">
                                Assigned Cluster ID: #{result['cluster_id']}
                            </span>
                        </div>
                    </div>
                </div>
                <p style="margin-top:1rem; margin-bottom:0.5rem; color:#0F172A;">
                    <strong>Segment Profile:</strong> {html.escape(result['description'])}
                </p>
                <p style="margin-bottom:0; color:#1E3A8A;">
                    <strong>Recommended Business Action:</strong> {html.escape(result['action'])}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        s1, s2, s3 = st.columns(3)
        with s1:
            render_kpi_card("Input Recency", f"{int(recency)} days", "Days since last order", "#1E3A8A")
        with s2:
            render_kpi_card("Input Frequency", f"{int(frequency)} orders", "Unique invoices", "#2563EB")
        with s3:
            render_kpi_card("Input Monetary", f"£{monetary:,.2f}", "Total historical spend", "#0EA5E9")

        # Visual indicator comparing customer RFM against segment centroid averages
        seg_avg = (
            rfm_clustered[rfm_clustered["Segment"] == seg][["Recency", "Frequency", "Monetary"]]
            .mean()
            .to_dict()
        )
        if seg_avg:
            st.markdown("#### Customer vs. Segment Average Benchmark")
            comp_df = pd.DataFrame(
                {
                    "Metric": ["Recency (days)", "Frequency (orders)", "Monetary (£)"],
                    "Your Input": [float(recency), float(frequency), float(monetary)],
                    f"{seg} Average": [
                        round(float(seg_avg["Recency"]), 2),
                        round(float(seg_avg["Frequency"]), 2),
                        round(float(seg_avg["Monetary"]), 2),
                    ],
                }
            )
            st.dataframe(comp_df, width="stretch", hide_index=True)

            # Gauge indicator of customer value tier
            tier_map = {"High-Value": 92, "Regular": 68, "Occasional": 45, "At-Risk": 20}
            fig_gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=tier_map.get(seg, 50),
                    number={"suffix": " / 100"},
                    title={"text": f"Engagement Health Index ({seg})"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": result["color"]},
                        "steps": [
                            {"range": [0, 35], "color": "#FEF3C7"},
                            {"range": [35, 60], "color": "#CFFAFE"},
                            {"range": [60, 80], "color": "#DBEAFE"},
                            {"range": [80, 100], "color": "#E0F2FE"},
                        ],
                    },
                )
            )
            fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=10))
            st.plotly_chart(fig_gauge, width="stretch")

            # Cluster position scatter showing where the predicted customer falls
            color_map = {k: v["color"] for k, v in SEGMENT_INFO.items()}
            pos_df = rfm_clustered.copy()
            pos_df["LogMonetary"] = np.log1p(pos_df["Monetary"])
            fig_pos = px.scatter(
                pos_df,
                x="Recency",
                y="LogMonetary",
                color="Segment",
                color_discrete_map=color_map,
                opacity=0.45,
                labels={"Recency": "Recency (days)", "LogMonetary": "log1p(Monetary £)"},
                title="Customer Position in RFM Cluster Space",
            )
            fig_pos.add_trace(
                go.Scatter(
                    x=[float(recency)],
                    y=[float(np.log1p(monetary))],
                    mode="markers+text",
                    marker=dict(size=16, color="#DC2626", symbol="star", line=dict(width=1.5, color="#FFFFFF")),
                    text=["Your Input"],
                    textposition="top center",
                    name="Your Input",
                )
            )
            fig_pos.update_layout(
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                height=380,
                margin=dict(l=10, r=10, t=40, b=10),
            )
            st.plotly_chart(fig_pos, width="stretch")

    with st.expander("View All Customer Segment Profiles"):
        profiles = pd.DataFrame(metadata.get("cluster_profiles", []))
        if not profiles.empty:
            st.dataframe(profiles, width="stretch", hide_index=True)


# ---------------------------------------------------------------------------
# PAGE 3: PRODUCT RECOMMENDATION
# ---------------------------------------------------------------------------
elif page == "Product Recommendation":
    st.subheader("Item-Based Collaborative Filtering Recommender")
    st.write(
        "Search or select an online retail product below to retrieve the **top 5 most similar items** "
        "computed via **Cosine Similarity** over customer purchase histories."
    )

    try:
        similarity_df, catalog, rec_eval = get_recommendation_models()
    except Exception as exc:
        st.error(f"Recommendation model could not be loaded: {exc}")
        st.stop()

    all_products = sorted(list(similarity_df.columns))

    mode = st.radio(
        "Input Mode",
        options=["Search & Select from Catalog", "Type Custom Product Name"],
        horizontal=True,
    )

    if mode == "Search & Select from Catalog":
        col_search, col_select = st.columns([1, 1.5])
        with col_search:
            search_term = st.text_input(
                "Filter products by keyword",
                placeholder="e.g., VINTAGE SPOT BEAKER or HEART",
            )
        filtered_products = (
            [p for p in all_products if search_term.strip().upper() in p.upper()]
            if search_term.strip()
            else all_products
        )
        with col_select:
            if filtered_products:
                sel_idx = (
                    filtered_products.index("GREEN VINTAGE SPOT BEAKER")
                    if "GREEN VINTAGE SPOT BEAKER" in filtered_products
                    else 0
                )
                product_query = st.selectbox(
                    "Select a product",
                    options=filtered_products,
                    index=sel_idx,
                )
            else:
                st.warning("No catalog products match that filter keyword.")
                product_query = search_term
    else:
        product_query = st.text_input(
            "Enter Product Name",
            value="GREEN VINTAGE SPOT BEAKER",
            placeholder="Type exact or partial product name...",
        )

    get_recs = st.button("Get Recommendations", type="primary")

    if get_recs:
        res = recommend_products(
            product_name=product_query,
            similarity_matrix=similarity_df,
            top_n=5,
            catalog_info=catalog,
        )

        if not res["found"]:
            st.warning(res["message"])
            if res["suggestions"]:
                st.markdown("**Did you mean one of these products?**")
                for s in res["suggestions"]:
                    st.markdown(f"- `{s}`")
            else:
                popular_examples = sorted(
                    catalog.keys(),
                    key=lambda p: catalog[p].get("unique_customers", 0),
                    reverse=True,
                )[:5]
                if popular_examples:
                    st.markdown("**Try one of these popular catalog products:**")
                    for ex in popular_examples:
                        st.markdown(f"- `{ex}`")
        elif not res["recommendations"]:
            st.info(res["message"])
        else:
            st.success(res["message"])
            for idx, item in enumerate(res["recommendations"], start=1):
                sim_pct = min(max(item["similarity_score"] * 100, 0.0), 100.0)
                buyers = item.get("unique_customers")
                price = item.get("avg_unit_price")
                meta_parts = [f"Cosine Similarity: <strong>{item['similarity_score']:.4f}</strong> ({sim_pct:.1f}%)"]
                if buyers is not None:
                    meta_parts.append(f"Unique Buyers: <strong>{buyers:,}</strong>")
                if price is not None:
                    meta_parts.append(f"Avg Unit Price: <strong>£{price:.2f}</strong>")
                st.markdown(
                    f"""
                    <div class="rec-card">
                        <div>
                            <span class="rec-rank">#{idx} Match</span>
                            <span class="rec-title">{html.escape(item['product'])}</span>
                        </div>
                        <div class="rec-meta">{' &nbsp;|&nbsp; '.join(meta_parts)}</div>
                        <div class="sim-bar-bg">
                            <div class="sim-bar-fill" style="width: {sim_pct:.1f}%;"></div>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            rec_df = pd.DataFrame(res["recommendations"])
            fig_sim = px.bar(
                rec_df.sort_values("similarity_score"),
                x="similarity_score",
                y="product",
                orientation="h",
                color="similarity_score",
                color_continuous_scale="Tealgrn",
                labels={"similarity_score": "Cosine Similarity", "product": "Recommended Product"},
                title=f"Similarity Profile for {res['matched_product']}",
            )
            fig_sim.update_layout(
                plot_bgcolor="#FFFFFF",
                paper_bgcolor="#FFFFFF",
                height=320,
                margin=dict(l=10, r=10, t=40, b=10),
                showlegend=False,
            )
            st.plotly_chart(fig_sim, width="stretch")

    with st.expander("Recommendation Model Evaluation (Offline Metrics)"):
        if rec_eval:
            e1, e2, e3 = st.columns(3)
            e1.metric("Eligible Products", f"{rec_eval.get('catalog_size', 0):,}")
            e2.metric("Catalog Coverage", f"{rec_eval.get('catalog_coverage', 0) * 100:.1f}%")
            e3.metric("Mean Top-5 Similarity", f"{rec_eval.get('mean_top_k_similarity', 0):.4f}")
            st.caption(rec_eval.get("note", ""))


# ---------------------------------------------------------------------------
# PAGE 4: ANALYTICS
# ---------------------------------------------------------------------------
elif page == "Analytics":
    st.subheader("Deep-Dive E-Commerce & Cluster Analytics")
    try:
        eda = load_eda_metrics()
        rfm_clustered = load_rfm_clustered_data()
        _, _, _, cluster_meta = get_clustering_models()
    except Exception as exc:
        st.error(f"Analytics data unavailable: {exc}")
        st.stop()

    tab1, tab2, tab3 = st.tabs(
        ["Sales & Geography", "RFM Distributions", "Clustering & Evaluation"]
    )

    with tab1:
        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("#### Monthly Revenue & Transactions")
            monthly = eda["monthly_revenue"]
            fig_mt = px.bar(
                monthly,
                x="YearMonth",
                y="Revenue",
                hover_data=["Transactions"],
                color_discrete_sequence=["#1E3A8A"],
            )
            fig_mt.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
            st.plotly_chart(fig_mt, width="stretch")

        with col_b:
            st.markdown("#### Country-Wise Sales")
            exclude_uk = st.checkbox("Exclude United Kingdom (view international markets)", value=True)
            country_df = eda["country_sales"]
            if exclude_uk:
                country_df = country_df[country_df["Country"] != "United Kingdom"]
            top_c = country_df.head(12).sort_values("Revenue")
            fig_c = px.bar(
                top_c,
                x="Revenue",
                y="Country",
                orientation="h",
                hover_data=["Transactions", "Customers"],
                color="Revenue",
                color_continuous_scale="Blues",
            )
            fig_c.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
            st.plotly_chart(fig_c, width="stretch")

        st.markdown("#### Top 10 Products")
        rank_by = st.radio(
            "Rank Top Products By",
            options=["Units Sold", "Total Revenue (£)"],
            horizontal=True,
        )
        if rank_by == "Units Sold":
            top_q = eda["top_products_qty"].sort_values("TotalQuantity")
            fig_q = px.bar(
                top_q,
                x="TotalQuantity",
                y="Description",
                orientation="h",
                color_discrete_sequence=["#0EA5E9"],
                hover_data=["TotalRevenue", "UniqueCustomers"],
                labels={"TotalQuantity": "Units Sold", "Description": "Product"},
            )
        else:
            top_r = eda["top_products_rev"].sort_values("TotalRevenue")
            fig_q = px.bar(
                top_r,
                x="TotalRevenue",
                y="Description",
                orientation="h",
                color_discrete_sequence=["#2563EB"],
                hover_data=["TotalQuantity", "UniqueCustomers"],
                labels={"TotalRevenue": "Total Revenue (£)", "Description": "Product"},
            )
        fig_q.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF", height=380)
        st.plotly_chart(fig_q, width="stretch")

    with tab2:
        st.markdown("#### Customer Spending Patterns by Segment")
        color_map = {k: v["color"] for k, v in SEGMENT_INFO.items()}
        spend_cap = rfm_clustered["Monetary"].quantile(0.95)
        fig_spend_box = px.box(
            rfm_clustered[rfm_clustered["Monetary"] <= spend_cap],
            x="Segment",
            y="Monetary",
            color="Segment",
            color_discrete_map=color_map,
            labels={"Monetary": "Total Customer Spend (£, up to 95th pct)"},
            title="Customer Spending Distribution Across Segments",
        )
        fig_spend_box.update_layout(
            plot_bgcolor="#FFFFFF",
            paper_bgcolor="#FFFFFF",
            showlegend=False,
        )
        st.plotly_chart(fig_spend_box, width="stretch")

        st.markdown("#### RFM Distributions")
        metric_choice = st.selectbox(
            "Select RFM Dimension",
            options=["Recency", "Frequency", "Monetary"],
        )
        use_log = st.checkbox("Apply log1p transformation", value=True)
        plot_series = np.log1p(rfm_clustered[metric_choice]) if use_log else rfm_clustered[metric_choice]
        if not use_log and metric_choice != "Recency":
            plot_series = plot_series[plot_series <= plot_series.quantile(0.97)]

        fig_dist = px.histogram(
            x=plot_series,
            nbins=40,
            color_discrete_sequence=["#2563EB"],
            labels={"x": f"{'log1p(' + metric_choice + ')' if use_log else metric_choice}"},
            title=f"{metric_choice} Distribution across {len(rfm_clustered):,} Customers",
        )
        fig_dist.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
        st.plotly_chart(fig_dist, width="stretch")

        st.markdown("#### Saved Static EDA Charts")
        c_img1, c_img2 = st.columns(2)
        spend_img = VISUALIZATIONS_DIR / "customer_spending_distribution.png"
        freq_img = VISUALIZATIONS_DIR / "purchase_frequency_distribution.png"
        with c_img1:
            if spend_img.exists():
                st.image(str(spend_img), caption="Customer Spending Distribution", width="stretch")
        with c_img2:
            if freq_img.exists():
                st.image(str(freq_img), caption="Purchase Frequency Distribution", width="stretch")

        optional_img = VISUALIZATIONS_DIR / "rfm_distributions.png"
        if optional_img.exists():
            st.image(str(optional_img), caption="Raw vs. log1p RFM Distributions", width="stretch")
        else:
            st.info("Optional static chart `rfm_distributions.png` not found; interactive charts above remain active.")

    with tab3:
        st.markdown("#### Interactive 3D RFM Customer Clusters")
        plot_df = rfm_clustered.copy()
        plot_df["LogFrequency"] = np.log1p(plot_df["Frequency"])
        plot_df["LogMonetary"] = np.log1p(plot_df["Monetary"])
        color_map = {k: v["color"] for k, v in SEGMENT_INFO.items()}

        fig_3d = px.scatter_3d(
            plot_df,
            x="Recency",
            y="LogFrequency",
            z="LogMonetary",
            color="Segment",
            color_discrete_map=color_map,
            hover_data=["CustomerID", "Frequency", "Monetary"],
            opacity=0.72,
            height=540,
        )
        fig_3d.update_traces(marker=dict(size=3.5))
        st.plotly_chart(fig_3d, width="stretch")

        eval_rows = cluster_meta.get("evaluation_table", [])
        if eval_rows:
            eval_df = pd.DataFrame(eval_rows)
            c_e1, c_e2 = st.columns(2)
            with c_e1:
                fig_elb = px.line(
                    eval_df,
                    x="k",
                    y="inertia",
                    markers=True,
                    title="Elbow Method (Inertia vs. k)",
                    color_discrete_sequence=["#1E3A8A"],
                )
                fig_elb.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
                st.plotly_chart(fig_elb, width="stretch")
            with c_e2:
                fig_sil = px.line(
                    eval_df,
                    x="k",
                    y="silhouette_score",
                    markers=True,
                    title="Silhouette Score vs. k",
                    color_discrete_sequence=["#0EA5E9"],
                )
                fig_sil.update_layout(plot_bgcolor="#FFFFFF", paper_bgcolor="#FFFFFF")
                st.plotly_chart(fig_sil, width="stretch")

        st.markdown("#### Cluster Profile Summary (Mean & Median RFM)")
        prof_df = pd.DataFrame(cluster_meta.get("cluster_profiles", []))
        if not prof_df.empty:
            st.dataframe(prof_df, width="stretch", hide_index=True)

        heatmap_img = VISUALIZATIONS_DIR / "product_similarity_heatmap.png"
        if heatmap_img.exists():
            st.markdown("#### Top-15 Product Cosine Similarity Heatmap")
            st.image(str(heatmap_img), width="stretch")
