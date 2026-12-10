# 🛒 Shopper Spectrum: Customer Segmentation and Product Recommendations in E-Commerce

> **"Understand Customers. Discover Patterns. Recommend Smarter."**

Shopper Spectrum is an end-to-end Machine Learning and Retail Analytics application built on real-world online retail transaction data. It combines **RFM (Recency, Frequency, Monetary) Analysis + KMeans Clustering** for customer segmentation with **Item-Based Collaborative Filtering (Cosine Similarity)** for real-time product recommendations inside an interactive **Streamlit** dashboard.

---

## 📌 Problem Statement

E-commerce businesses generate thousands of daily transactions, yet raw invoice logs alone do not reveal which customers are loyal, which are slipping away, or which products are frequently co-purchased. Shopper Spectrum transforms raw retail logs into:
1. **Actionable Customer Segments** (`High-Value`, `Regular`, `Occasional`, `At-Risk`) for targeted retention and VIP marketing.
2. **Item-Based Product Recommendations** (Top 5 similar items with cosine similarity scores) for personalized cross-selling.
3. **Interactive Visual Analytics** across revenue trends, country sales, customer spend, and 3D RFM clusters.

---

## 🎯 Project Objectives

- Collect and audit a legitimate public online retail dataset.
- Implement a reproducible data cleaning pipeline (`src/preprocessing.py`).
- Perform comprehensive Exploratory Data Analysis (`src/eda.py`) with static and interactive charts.
- Engineer RFM features, handle right-skewness via `log1p`, standardize with `StandardScaler`, and determine optimal clusters using Elbow & Silhouette analysis (`src/rfm_analysis.py`, `src/clustering.py`).
- Build and evaluate an Item-Based Collaborative Filtering recommender (`src/recommendation.py`) with robust handling of unknown or sparse products.
- Deliver a responsive, multi-page Streamlit web application (`app.py`), an executed Jupyter Notebook (`notebooks/shopper_spectrum.ipynb`), and automated `pytest` unit tests (`tests/`).

---

## 🛠️ Technologies Used

| Category | Tools & Libraries |
| :--- | :--- |
| **Language** | Python 3.12 |
| **Data Processing** | Pandas, NumPy, OpenPyXL |
| **Machine Learning** | Scikit-learn (`KMeans`, `StandardScaler`, `cosine_similarity`, `silhouette_score`), Joblib |
| **Visualization** | Plotly, Matplotlib, Seaborn |
| **Web Dashboard** | Streamlit |
| **Notebook & Testing** | Jupyter / IPython Kernel, Pytest |

---

## 📊 Dataset Source & License

- **Dataset:** [Online Retail Dataset (UCI Machine Learning Repository, ID 352)](https://archive.ics.uci.edu/dataset/352/online+retail)
- **Author:** Daqing Chen, School of Engineering, London South Bank University
- **License:** Creative Commons Attribution 4.0 International (**CC BY 4.0**)
- **Raw Volume:** `541,909` rows × `8` columns (`InvoiceNo`, `StockCode`, `Description`, `Quantity`, `InvoiceDate`, `UnitPrice`, `CustomerID`, `Country`) spanning `2010-12-01` to `2011-12-09`.
- **Cleaned Volume:** `392,692` verified line items across `18,532` invoices, `4,338` unique customers, `3,858` unique product descriptions, `37` countries, and `£8,887,208.89` total revenue.

> **Note for GitHub Clones:** Large raw/cleaned data files (`data/*.csv`, `data/*.xlsx`) are excluded via `.gitignore` to keep the repository lightweight. Download `Online Retail.xlsx` from [UCI ML Repository (ID 352)](https://archive.ics.uci.edu/static/public/352/online+retail.zip) into `data/`, then run `python -m src.preprocessing` to regenerate `data/cleaned_retail.csv`.

---

## 🏗️ Project Architecture & Folder Structure

```text
Shopper-Spectrum/
├── .streamlit/
│   └── config.toml                 # Clean light theme (Navy / Blue / Cyan)
├── app.py                          # Multi-page Streamlit dashboard
├── requirements.txt                # Project dependencies
├── pytest.ini                      # Pytest root configuration
├── README.md                       # Project documentation
├── .gitignore                      # Git exclusions
├── data/
│   ├── .gitkeep
│   ├── Online Retail.xlsx          # Original UCI dataset (unchanged)
│   ├── online_retail.csv           # Unmodified CSV export
│   └── cleaned_retail.csv          # Preprocessed transaction dataset
├── notebooks/
│   └── shopper_spectrum.ipynb      # Executed end-to-end Jupyter Notebook
├── src/
│   ├── __init__.py
│   ├── config.py                   # Paths, segment metadata, dataset info
│   ├── preprocessing.py            # Data loading, auditing, cleaning
│   ├── eda.py                      # KPI computations & static chart export
│   ├── rfm_analysis.py             # RFM engineering & log1p transformation
│   ├── clustering.py               # Elbow/Silhouette, KMeans, dynamic labeling
│   └── recommendation.py           # Item-based Cosine Similarity recommender
├── models/
│   ├── kmeans_model.pkl            # Trained KMeans (k=4) estimator
│   ├── scaler.pkl                  # Fitted StandardScaler
│   ├── cluster_metadata.json       # Cluster profiles, mapping & eval metrics
│   ├── rfm_clustered.csv           # Customer-level RFM & assigned segments
│   ├── product_similarity.pkl      # Compressed item-item cosine similarity matrix
│   └── product_catalog.json        # Eligible product metadata & offline eval
├── assets/
│   └── visualizations/             # Saved Matplotlib/Seaborn PNG charts
└── tests/
    ├── test_preprocessing.py       # Cleaning & schema validation tests
    ├── test_clustering.py          # RFM, dynamic labeling & inference tests
    └── test_recommendation.py      # Collaborative filtering & error-handling tests
```

---

## ⚙️ Installation & Setup

1. **Clone the repository**
   ```bash
   git clone <your-repo-url>
   cd Shopper-Spectrum
   ```

2. **Create and activate a virtual environment**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .venv\Scripts\Activate.ps1
   # macOS/Linux:
   source .venv/bin/activate
   ```

3. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

4. **Obtain the dataset (if `data/online_retail.csv` is not present)**
   Download the UCI Online Retail zip from `https://archive.ics.uci.edu/static/public/352/online+retail.zip` and extract `Online Retail.xlsx` into `data/`.

---

## 🚀 How to Run the Project

### 1. Run the ML Pipeline (Preprocessing, Clustering, Recommendations, EDA)
```bash
python -m src.preprocessing
python -m src.clustering
python -m src.recommendation
python -m src.eda
```

### 2. Launch the Streamlit Web Application
```bash
streamlit run app.py
```

### 3. Run Automated Unit Tests
```bash
pytest -v
```

---

## 🧠 Machine Learning Methodology & Evaluation

### 1. Customer Segmentation (RFM + KMeans)
- **Feature Engineering:** Reference date set to `max(InvoiceDate) + 1 day` (`2011-12-10 12:50:00`). Computed `Recency`, `Frequency` (unique invoices), and `Monetary` (total spend) for `4,338` customers.
- **Skewness Reduction & Scaling:** Applied `np.log1p` (reducing Frequency skewness from `12.07` to `1.21` and Monetary skewness from `19.34` to `0.40`) followed by `StandardScaler`.
- **Model Selection (`k = 4`):** Evaluated `k = 2..8`:
  - `k = 4`: **Inertia = `3,939.05`**, **Silhouette Score = `0.3375`** (improving over `k = 3` at `0.3365` and creating four clear, actionable business segments).
- **Algorithm Comparison (on scaled `log1p` RFM):**
  - **KMeans (`k=4`):** Silhouette = **`0.3375`**, supports fast centroid-based `predict()` for real-time Streamlit inference.
  - **Agglomerative Clustering (`k=4`):** Silhouette = `0.2800` (no native out-of-sample `predict()`).
  - **DBSCAN (`eps=0.5, min_samples=10`):** Found `2` clusters with `1.82%` noise points (Silhouette = `0.2939` on non-noise).
- **Dynamic Cluster Interpretation:** Segments are mapped dynamically from actual centroid RFM averages (never hardcoded cluster IDs):
  - **High-Value** (16.44% | 713 customers): Mean Recency `12.17` days, Mean Frequency `13.75`, Mean Monetary `£8,088.02`
  - **Regular** (26.88% | 1,166 customers): Mean Recency `71.64` days, Mean Frequency `4.08`, Mean Monetary `£1,801.78`
  - **Occasional** (19.29% | 837 customers): Mean Recency `17.70` days, Mean Frequency `2.19`, Mean Monetary `£557.32`
  - **At-Risk** (37.39% | 1,622 customers): Mean Recency `181.51` days, Mean Frequency `1.32`, Mean Monetary `£341.00`

### 2. Product Recommendation (Item-Based Collaborative Filtering)
- Built a `4,334 × 3,632` `CustomerID × Description` quantity matrix (excluding non-product fee codes like `POSTAGE`/`Manual` and items purchased by fewer than 2 unique customers).
- Computed item-to-item **Cosine Similarity** (`float32` compressed matrix).
- **Offline Evaluation** (explicit star ratings are unavailable in invoice logs):
  - **Catalog Coverage:** `100%` (`1.0000`)
  - **Mean Top-5 Cosine Similarity:** `0.6001`
  - **Leave-One-Item Co-occurrence Hit-Rate@5:** `0.024` across `250` sampled multi-item buyers.

---

## 📱 Streamlit Application Features

1. **Home Dashboard:** Executive summary, 4 KPI cards (Revenue, Customers, Transactions, Products), interactive Monthly Revenue chart, Customer Segment donut chart, and Top 10 Products chart.
2. **Customer Segmentation:** Interactive Recency, Frequency, and Monetary form predicting the customer's segment with profile description, recommended business action, segment benchmark comparison table, and health gauge.
3. **Product Recommendation:** Catalog search/select + custom product text input returning the Top 5 similar products as styled cards with cosine similarity scores, buyer counts, average unit prices, and fuzzy suggestions for unknown inputs.
4. **Analytics:** Tabbed deep-dive covering Monthly Sales & Country-Wise Geography, RFM Distributions (raw vs. `log1p`), Interactive 3D RFM Cluster visualization, Elbow & Silhouette plots, and Product Similarity Heatmap.

---

## 📸 Screenshots & Visualizations

All EDA and model evaluation figures are generated and saved under `assets/visualizations/`:

| Monthly Revenue Trend | Top Countries Sales |
| :---: | :---: |
| ![Monthly Revenue Trend](assets/visualizations/monthly_revenue_trend.png) | ![Top Countries Sales](assets/visualizations/top_countries_sales.png) |

| Elbow & Silhouette Analysis | Customer Clusters (3D RFM) |
| :---: | :---: |
| ![Elbow and Silhouette](assets/visualizations/elbow_silhouette.png) | ![3D Customer Clusters](assets/visualizations/customer_clusters_3d.png) |

| RFM Distributions | Product Similarity Heatmap |
| :---: | :---: |
| ![RFM Distributions](assets/visualizations/rfm_distributions.png) | ![Product Similarity Heatmap](assets/visualizations/product_similarity_heatmap.png) |

Additional generated figures:
- `assets/visualizations/top_10_products.png` — Top products by units sold & revenue
- `assets/visualizations/customer_spending_distribution.png` — Per-transaction, per-customer, and log-transformed spending
- `assets/visualizations/purchase_frequency_distribution.png` — Purchase frequency histogram
- `assets/visualizations/customer_clusters_scatter.png` — 2D RFM cluster scatter plots

---

## 🔮 Future Enhancements

- Incorporate time-decay weighting into collaborative filtering so recent co-purchases carry higher influence.
- Add hybrid recommendations combining item co-purchase similarity with product text embeddings.
- Support batch CSV upload in the Streamlit dashboard for scoring entire customer cohorts at once.
- Add automated scheduled retraining and drift monitoring for seasonal retail shifts.
