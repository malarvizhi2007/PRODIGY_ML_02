<!-- Colourful HTML Banner -->
<div align="center">

<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:1A2980,50:26D0CE,100:6C63FF&height=210&section=header&text=PRODIGY_ML_02&fontSize=56&fontColor=FFFFFF&animation=fadeIn&fontAlignY=36&desc=Customer%20Segmentation%20Using%20K-Means%20Clustering&descSize=22&descAlignY=62" alt="PRODIGY_ML_02 Banner" />

<br />

<!-- Shields.io Badges -->
<p>
  <img src="https://img.shields.io/badge/Prodigy%20InfoTech-ML%20Internship%20Task%2002-6C63FF?style=for-the-badge&logo=google-scholar&logoColor=white" alt="Internship Task" />
  <img src="https://img.shields.io/badge/Python-3.x-3776AB?style=for-the-badge&logo=python&logoColor=white" alt="Python" />
  <img src="https://img.shields.io/badge/Scikit--Learn-K--Means-F7931E?style=for-the-badge&logo=scikit-learn&logoColor=white" alt="Scikit-learn" />
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?style=for-the-badge&logo=jupyter&logoColor=white" alt="Jupyter Notebook" />
  <img src="https://img.shields.io/badge/Google%20Colab-Executed-F9AB00?style=for-the-badge&logo=googlecolab&logoColor=white" alt="Google Colab" />
</p>

<p align="center">
  <a href="https://colab.research.google.com/drive/1qKbq1FGx9TtqsQsmFCMKrpwPeS5mHoHB?usp=sharing">
    <img src="https://colab.research.google.com/assets/colab-badge.svg" alt="Open In Google Colab"/>
  </a>
</p>

<p>
  <img src="https://img.shields.io/badge/Pandas-150458?style=flat-square&logo=pandas&logoColor=white" alt="Pandas" />
  <img src="https://img.shields.io/badge/NumPy-013243?style=flat-square&logo=numpy&logoColor=white" alt="NumPy" />
  <img src="https://img.shields.io/badge/Matplotlib-11557C?style=flat-square&logo=plotly&logoColor=white" alt="Matplotlib" />
  <img src="https://img.shields.io/badge/Seaborn-4C72B0?style=flat-square&logo=python&logoColor=white" alt="Seaborn" />
  <img src="https://img.shields.io/badge/Joblib-Saved%20Models-26D0CE?style=flat-square" alt="Joblib" />
  <img src="https://img.shields.io/badge/Customers-200-2ECC71?style=flat-square" alt="200 Customers" />
  <img src="https://img.shields.io/badge/Clusters-K%20%3D%206-E9967A?style=flat-square" alt="K=6 Clusters" />
  <img src="https://img.shields.io/badge/Silhouette%20Score-0.4284-FF6B6B?style=flat-square" alt="Silhouette Score" />
</p>

<h3>🎯 Unsupervised Machine Learning Pipeline for Retail Customer Segmentation &amp; Actionable Marketing Strategy</h3>

<p>
  <a href="#-project-overview">Overview</a> •
  <a href="#-dataset-description">Dataset</a> •
  <a href="#-methodology--pipeline">Methodology</a> •
  <a href="#-final-clustering-results">Results</a> •
  <a href="#-visualisation-gallery">Visualisations</a> •
  <a href="#-installation-instructions">Installation</a> •
  <a href="#-execution-instructions">Execution</a>
</p>

</div>

---

## 👋 1. Introduction

**Customer Segmentation Using K-Means Clustering (`PRODIGY_ML_02`)** is a completed unsupervised machine learning project developed for **Task 02** of the **Prodigy InfoTech Machine Learning Internship**.

Using retail customer demographic and purchasing behaviour data from the **Mall Customer Segmentation Dataset**, this project groups 200 shoppers into **6 distinct, data-driven customer segments** based on **Age**, **Annual Income**, and **Spending Score**. Alongside an executed end-to-end Jupyter Notebook, the repository provides trained model artefacts, exported cluster profiles, 11 high-resolution analytical visualisations, and reusable modular Python scripts.

---

## 📌 2. Project Overview

| Attribute | Details |
| :--- | :--- |
| **Internship Programme** | Prodigy InfoTech — Machine Learning Internship |
| **Task** | Task 02: Customer Segmentation Using K-Means |
| **Learning Paradigm** | Unsupervised Machine Learning (Clustering) |
| **Algorithm** | K-Means (`init="k-means++"`, `n_init=10`, `random_state=42`) |
| **Dataset** | Mall Customers Dataset (`data/Mall_Customers.csv`) |
| **Features Used for Clustering** | `Age`, `Annual Income (k$)`, `Spending Score (1-100)` |
| **Optimal Clusters Selected** | **K = 6** |
| **Silhouette Score** | **0.4284** |
| **Key Outputs** | Trained model & scaler (`.pkl`), segment CSVs, 11 PNG charts, modular Python modules |

---

## ❓ 3. Problem Statement

Retail businesses serve diverse customers whose purchasing habits, income levels, and age profiles vary substantially. Applying a single, uniform marketing strategy to all shoppers leads to inefficient promotional spending and missed revenue opportunities.

The problem addressed by this project is to **discover naturally occurring customer groups from unlabelled retail transaction data** so businesses can understand each segment's characteristics and design targeted retention, loyalty, and acquisition campaigns.

---

## 🎯 4. Project Objectives

- Perform comprehensive **Exploratory Data Analysis (EDA)** to understand customer demographics, distributions, and data quality.
- Clean, validate, and prepare numerical customer features using **StandardScaler**.
- Determine the optimal number of clusters (**K**) quantitatively using both the **Elbow Method (WCSS / Inertia)** and **Silhouette Score Analysis**.
- Train a **K-Means clustering model** with `k-means++` initialisation for stable, reproducible segmentation.
- Evaluate clustering quality using four complementary metrics: **Inertia**, **Silhouette Score**, **Davies-Bouldin Index**, and **Calinski-Harabasz Score**.
- Profile each discovered customer segment and derive practical **business and marketing insights**.
- Persist trained artefacts (`kmeans_model.pkl`, `scaler.pkl`), segmented outputs, visualisations, and modular Python code for reproducibility.

---

## 📊 5. Dataset Description

The project uses the **Mall Customer Segmentation Data** from Kaggle:

- **Source:** [Mall Customer Segmentation Data — Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
- **Local File:** [`data/Mall_Customers.csv`](data/Mall_Customers.csv)
- **Dimensions:** `200` rows × `5` columns
- **Missing Values:** `0` across all columns
- **Duplicate Records:** `0`

### Feature Schema

| Column Name | Data Type | Description |
| :--- | :--- | :--- |
| `CustomerID` | `int64` | Unique identifier assigned to each customer (excluded from clustering) |
| `Gender` | `object` | Customer gender (`Male` / `Female`) — used in EDA |
| `Age` | `int64` | Customer age in years (18–70) |
| `Annual Income (k$)` | `int64` | Annual income in thousands of US dollars (15–137) |
| `Spending Score (1-100)` | `int64` | Mall-assigned spending behaviour score (1–100) |

---

## 🛠️ 6. Technologies and Tools Used

<div align="center">

| Category | Tools & Libraries |
| :--- | :--- |
| **Language** | Python 3.x |
| **Data Analysis & Numerics** | `numpy`, `pandas` |
| **Data Visualisation** | `matplotlib`, `seaborn` |
| **Machine Learning** | `scikit-learn` (`StandardScaler`, `KMeans`, evaluation metrics) |
| **Model Persistence** | `joblib` |
| **Notebooks & Environments** | Jupyter Notebook, Google Colab |
| **Version Control** | Git & GitHub |

</div>

---

## 📂 7. Project Folder Structure

```text
PRODIGY_ML_02/
│
├── data/
│   └── Mall_Customers.csv                # Original Kaggle dataset (200 customers)
│
├── models/
│   ├── kmeans_model.pkl                  # Saved trained K-Means model (K=6)
│   └── scaler.pkl                        # Saved fitted StandardScaler
│
├── notebooks/
│   └── customer_segmentationfinal.ipynb  # Complete executed Jupyter notebook
│
├── results/
│   ├── cluster_profiles.csv              # Aggregated mean statistics per cluster
│   ├── customer_segments.csv             # Full dataset with assigned Cluster labels
│   └── visualisations/
│       ├── age_distribution.png
│       ├── age_vs_annual_income.png
│       ├── annual_income_distribution.png
│       ├── cluster_segment_profiles.png
│       ├── customer_segment_comparison.png
│       ├── elbow_method.png
│       ├── final_customer_clusters.png
│       ├── gender_distribution.png
│       ├── income_vs_spending_score.png
│       ├── silhouette_score.png
│       └── spending_score_distribution.png
│
├── src/
│   ├── preprocessing.py                  # Data loading, feature selection & scaling
│   ├── train.py                          # K-Means model training function
│   └── evaluate.py                       # Clustering evaluation metrics module
│
├── .gitignore                            # Excludes cache, venv, checkpoints & OS files
├── requirements.txt                      # Python package dependencies
└── README.md                             # Project documentation
```

---

## 🔍 8. Exploratory Data Analysis

Exploratory Data Analysis confirmed that the dataset is clean, balanced, and ready for clustering without imputation or duplicate removal.

### Data Quality Check
- **Rows × Columns:** `200 × 5`
- **Total Missing Values:** `0`
- **Duplicate Records:** `0`

### Gender Breakdown
| Gender | Customer Count | Percentage |
| :--- | ---: | ---: |
| **Female** | 112 | 56.0% |
| **Male** | 88 | 44.0% |
| **Total** | **200** | **100.0%** |

### Statistical Summary of Numerical Features

| Statistic | CustomerID | Age | Annual Income (k$) | Spending Score (1-100) |
| :--- | ---: | ---: | ---: | ---: |
| **Count** | 200.00 | 200.00 | 200.00 | 200.00 |
| **Mean** | 100.50 | 38.85 | 60.56 | 50.20 |
| **Std Dev** | 57.88 | 13.97 | 26.26 | 25.82 |
| **Min** | 1.00 | 18.00 | 15.00 | 1.00 |
| **25%** | 50.75 | 28.75 | 41.50 | 34.75 |
| **Median (50%)** | 100.50 | 36.00 | 61.50 | 50.00 |
| **75%** | 150.25 | 49.00 | 78.00 | 73.00 |
| **Max** | 200.00 | 70.00 | 137.00 | 99.00 |

### Key EDA Observations
- Customer ages span **18 to 70 years**, with a mean of **38.85 years** and the largest concentration around the early 30s.
- Annual income ranges from **15k to 137k**, centred around **60.56k**, with a slight right tail above 100k.
- Spending scores span **1 to 99** (mean **50.20**), showing a prominent middle cluster (40–60) alongside distinct low-spending and high-spending groups.
- Plotting **Annual Income vs Spending Score** reveals clearly separated visual groupings, making it strongly suited for K-Means clustering.

---

## 🧹 9. Data Preprocessing

Because the dataset contains zero missing entries and zero duplicate rows, preprocessing focused on:
1. Loading `data/Mall_Customers.csv` via `pandas.read_csv`.
2. Checking column data types, shapes, nulls, and duplicate records.
3. Excluding non-behavioural/identifier fields (`CustomerID` and categorical `Gender`) from the distance-based clustering matrix.
4. Selecting the three core numerical features and standardising them to zero mean and unit variance.

---

## ⚖️ 10. Feature Selection and StandardScaler

K-Means relies on Euclidean distance, so features on larger numeric scales would otherwise dominate cluster assignment. The following three features were selected in [`src/preprocessing.py`](src/preprocessing.py):

```python
FEATURES = [
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]
```

These were transformed using `sklearn.preprocessing.StandardScaler`:

$$z = \frac{x - \mu}{\sigma}$$

### Scaling Verification (from executed notebook)

| Scaled Feature | Mean | Std Dev (`ddof=1`) |
| :--- | ---: | ---: |
| `Age` | `-0.0` | `1.0025` |
| `Annual Income (k$)` | `-0.0` | `1.0025` |
| `Spending Score (1-100)` | `-0.0` | `1.0025` |

> The scaled dataset has shape **`(200, 3)`** and the fitted scaler is persisted at [`models/scaler.pkl`](models/scaler.pkl).

---

## 📉 11. Elbow Method

To evaluate how cluster compactness improves with increasing **K**, Within-Cluster Sum of Squares (**WCSS / Inertia**) was computed for **K = 1 to 10** using `init="k-means++"`, `random_state=42`, and `n_init=10`.

| Clusters (K) | WCSS (Inertia) |
| :---: | ---: |
| 1 | 600.0000 |
| 2 | 389.3862 |
| 3 | 295.2122 |
| 4 | 205.2251 |
| 5 | 168.2476 |
| **6** | **133.8684** |
| 7 | 117.0116 |
| 8 | 103.8733 |
| 9 | 93.0929 |
| 10 | 82.3852 |

Inertia drops sharply from **K = 1** (`600.0000`) to **K = 4** (`205.2251`) and continues decreasing meaningfully through **K = 6** (`133.8684`), after which the rate of improvement flattens considerably.

---

## 📈 12. Silhouette Analysis

Silhouette analysis measures how well each customer fits inside its assigned cluster relative to the nearest neighbouring cluster (range **−1** to **+1**). Higher values indicate better-defined, well-separated segments.

| Clusters (K) | Silhouette Score |
| :---: | ---: |
| 2 | 0.3355 |
| 3 | 0.3578 |
| 4 | 0.4040 |
| 5 | 0.4166 |
| **6** | **0.4284** 🏆 |
| 7 | 0.4172 |
| 8 | 0.4082 |
| 9 | 0.4177 |
| 10 | 0.4066 |

> **Best K based on Silhouette Score: `K = 6` (`0.4284`)** — outperforming all other tested values from K = 2 to K = 10.

---

## 🧠 13. K-Means Clustering Methodology

Combining the **Elbow Method** and **Silhouette Analysis**, **K = 6** was selected for the final model. In [`src/train.py`](src/train.py):

```python
from sklearn.cluster import KMeans


def train_model(X_scaled, n_clusters=6):

    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    return model, labels
```

### Configuration Choices
- **`n_clusters=6`:** Maximises Silhouette Score while keeping cluster sizes balanced and interpretable.
- **`init="k-means++"`:** Smart centroid initialisation to accelerate convergence and avoid poor local optima.
- **`n_init=10`:** Runs the algorithm 10 times with different centroid seeds and keeps the lowest-inertia solution.
- **`random_state=42`:** Ensures full reproducibility across runs.
- **Persistence:** Saved with `joblib.dump` to [`models/kmeans_model.pkl`](models/kmeans_model.pkl).

---

## 📏 14. Model Evaluation

The final **K = 6** model was evaluated across four standard internal clustering validation metrics (implemented in [`src/evaluate.py`](src/evaluate.py)):

| Metric | Result | Interpretation |
| :--- | ---: | :--- |
| **Total customers** | `200` | Complete dataset clustered without dropping records |
| **Selected clusters** | `6` | Highest silhouette score across K = 2 to 10 |
| **Inertia (WCSS)** | `133.8684` | Lower values indicate tighter, more compact clusters |
| **Silhouette Score** | `0.4284` | Highest observed separation & cohesion across tested K values |
| **Davies-Bouldin Index** | `0.8254` | Lower values (< 1.0) indicate well-separated clusters |
| **Calinski-Harabasz Score** | `135.1021` | Higher values indicate stronger between-cluster vs within-cluster variance |

---

## 🏆 15. Final Clustering Results

The trained model partitioned all **200 customers** into six well-balanced segments, saved to [`results/customer_segments.csv`](results/customer_segments.csv) and summarised in [`results/cluster_profiles.csv`](results/cluster_profiles.csv).

| Cluster ID | Customer Segment Name | Customer Count | Share (%) | Avg Age (yrs) | Avg Annual Income (k$) | Avg Spending Score (1-100) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **0** | **Mature Moderate Spenders** | 45 | 22.5% | 56.33 | 54.27 | 49.07 |
| **1** | **Young Moderate Spenders** | 39 | 19.5% | 26.79 | 57.10 | 48.13 |
| **2** | **High-Income Low Spenders** | 33 | 16.5% | 41.94 | 88.94 | 16.97 |
| **3** | **High-Income High Spenders** | 39 | 19.5% | 32.69 | 86.54 | 82.13 |
| **4** | **Low-Income High Spenders** | 23 | 11.5% | 25.00 | 25.26 | 77.61 |
| **5** | **Low-Income Low Spenders** | 21 | 10.5% | 45.52 | 26.29 | 19.38 |
| **Total** | **All Customer Segments** | **200** | **100.0%** | **38.85** | **60.56** | **50.20** |

> Including **Age** alongside **Annual Income** and **Spending Score** allows K-Means to meaningfully separate the middle-income, moderate-spending shoppers into two distinct generational segments: **Cluster 0 (Mature Moderate Spenders, avg age 56.33)** and **Cluster 1 (Young Moderate Spenders, avg age 26.79)**.

---

## 🧩 16. Customer Segment Profiles

| Segment | Key Profile Characteristics |
| :--- | :--- |
| 🟢 **Cluster 0 — Mature Moderate Spenders** | Largest segment (**45 customers, 22.5%**). Older shoppers (avg age **56.33**) with steady middle incomes (avg **54.27k**) and consistent moderate spending scores (avg **49.07**). Reliable, value-conscious regulars. |
| 🟠 **Cluster 1 — Young Moderate Spenders** | **39 customers (19.5%)**. Young adults (avg age **26.79**) earning middle incomes (avg **57.10k**) with moderate spending habits (avg **48.13**). Represents a core demographic with strong lifetime value growth potential. |
| 🔵 **Cluster 2 — High-Income Low Spenders** | **33 customers (16.5%)**. Middle-aged earners (avg age **41.94**) with the highest average income (**88.94k**) yet the lowest spending score (**16.97**). Selective, cautious buyers who are currently under-engaged. |
| 🌸 **Cluster 3 — High-Income High Spenders** | **39 customers (19.5%)**. Prime-age affluent shoppers (avg age **32.69**) combining very high income (**86.54k**) with the highest spending score (**82.13**). The mall's primary high-value / VIP revenue segment. |
| 🍏 **Cluster 4 — Low-Income High Spenders** | **23 customers (11.5%)**. Youngest customer group (avg age **25.00**) with low average income (**25.26k**) but very high spending scores (**77.61**). Trend-driven, impulsive, and promo-responsive buyers. |
| 🟡 **Cluster 5 — Low-Income Low Spenders** | Smallest segment (**21 customers, 10.5%**). Older-to-middle-aged shoppers (avg age **45.52**) with low income (**26.29k**) and conservative spending scores (**19.38**). Highly budget-conscious essentials shoppers. |

---

## 💡 17. Business Insights & Marketing Recommendations

| Segment | Strategic Action Plan |
| :--- | :--- |
| **Mature Moderate Spenders (Cluster 0)** | Emphasise trust, quality, comfort, and loyalty rewards. Provide senior-friendly shopping experiences, reliable warranties, and straightforward membership discounts to sustain repeat visits. |
| **Young Moderate Spenders (Cluster 1)** | Nurture long-term brand affinity via digital/mobile engagement, flexible payment options, personalised recommendations, and tiered rewards that encourage gradual basket-size growth. |
| **High-Income Low Spenders (Cluster 2)** | **Biggest untapped opportunity.** Investigate friction points through surveys and win back attention with curated product quality messaging, personalised concierge offers, and exclusive preview invitations rather than generic discounts. |
| **High-Income High Spenders (Cluster 3)** | **Top priority retention group.** Launch VIP loyalty tiers, early access to premium/new collections, priority service, and high-margin cross-selling bundles to protect and expand revenue. |
| **Low-Income High Spenders (Cluster 4)** | Target with flash sales, seasonal drops, social media campaigns, bundle deals, and gamified loyalty points tailored to younger, trend-focused shoppers. |
| **Low-Income Low Spenders (Cluster 5)** | Focus on affordable essentials, clear everyday low pricing, and cost-effective mass promotions while allocating lower personalised marketing spend to preserve ROI. |

---

## 🖼️ 18. Visualisation Gallery

All plots below are generated directly from the completed notebook and stored in [`results/visualisations/`](results/visualisations/).

### 18.1 Exploratory Data Analysis

<table>
  <tr>
    <td align="center" width="50%">
      <img src="results/visualisations/gender_distribution.png" alt="Gender Distribution" width="100%" />
      <br /><sub><b>Figure 1:</b> Customer Gender Distribution (Female: 112, Male: 88)</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/visualisations/age_distribution.png" alt="Age Distribution" width="100%" />
      <br /><sub><b>Figure 2:</b> Customer Age Distribution with KDE &amp; Mean Line (38.9 yrs)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="results/visualisations/annual_income_distribution.png" alt="Annual Income Distribution" width="100%" />
      <br /><sub><b>Figure 3:</b> Annual Income Distribution with KDE &amp; Mean Line (60.6k)</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/visualisations/spending_score_distribution.png" alt="Spending Score Distribution" width="100%" />
      <br /><sub><b>Figure 4:</b> Spending Score Distribution with KDE &amp; Mean Line (50.2)</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="50%">
      <img src="results/visualisations/age_vs_annual_income.png" alt="Age vs Annual Income" width="100%" />
      <br /><sub><b>Figure 5:</b> Customer Age vs Annual Income Coloured by Gender</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/visualisations/income_vs_spending_score.png" alt="Annual Income vs Spending Score" width="100%" />
      <br /><sub><b>Figure 6:</b> Annual Income vs Spending Score Coloured by Gender</sub>
    </td>
  </tr>
</table>

### 18.2 Optimal Cluster Selection

<table>
  <tr>
    <td align="center" width="50%">
      <img src="results/visualisations/elbow_method.png" alt="Elbow Method" width="100%" />
      <br /><sub><b>Figure 7:</b> Elbow Method — WCSS (Inertia) for K = 1 to 10</sub>
    </td>
    <td align="center" width="50%">
      <img src="results/visualisations/silhouette_score.png" alt="Silhouette Score" width="100%" />
      <br /><sub><b>Figure 8:</b> Silhouette Score Analysis (Peak at K = 6: 0.4284)</sub>
    </td>
  </tr>
</table>

### 18.3 Final Customer Clusters & Segment Profiles

<div align="center">
  <img src="results/visualisations/final_customer_clusters.png" alt="Final Customer Clusters (K=6)" width="90%" />
  <br /><sub><b>Figure 9:</b> Final Customer Segmentation Using K-Means (K = 6) with Inverse-Transformed Cluster Centres</sub>
</div>

<br />

<table>
  <tr>
    <td align="center" width="100%">
      <img src="results/visualisations/cluster_segment_profiles.png" alt="Cluster Segment Profiles" width="100%" />
      <br /><sub><b>Figure 10:</b> Average Annual Income &amp; Average Spending Score by Cluster</sub>
    </td>
  </tr>
  <tr>
    <td align="center" width="100%">
      <img src="results/visualisations/customer_segment_comparison.png" alt="Customer Segment Comparison" width="100%" />
      <br /><sub><b>Figure 11:</b> Average Customer Age &amp; Customer Count by Cluster</sub>
    </td>
  </tr>
</table>

---

## 💻 19. Installation Instructions (Windows)

### Prerequisites
- **Python 3.10+** (verify with `python --version`)
- **Git** (verify with `git --version`)

### Step 1: Clone the GitHub Repository

Open **PowerShell** or **Command Prompt** and run:

```powershell
git clone https://github.com/malarvizhi2007/PRODIGY_ML_02.git
cd PRODIGY_ML_02
```

### Step 2: Create and Activate a Virtual Environment

```powershell
python -m venv venv
venv\Scripts\activate
```

### Step 3: Install Required Dependencies

```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

To open and run the Jupyter Notebook locally, also install Jupyter if it is not already installed in your environment:

```powershell
pip install jupyter
```

---

## ▶️ 20. Execution Instructions (Windows)

### Option A: Open and View/Run the Completed Jupyter Notebook

1. Launch Jupyter Notebook from the project root directory:

   ```powershell
   jupyter notebook
   ```

2. Open [`notebooks/customer_segmentationfinal.ipynb`](notebooks/customer_segmentationfinal.ipynb) in the browser window.
3. All cells already contain their executed outputs and visualisations from the completed run.
4. > **Note:** The notebook was originally executed in **Google Colab** and references Google Drive paths (`/content/drive/MyDrive/PRODIGY_ML_02`). To re-execute it locally on Windows, remove or comment out the `google.colab` drive-mount lines and change `PROJECT_DIR` to `"."` (the repository root directory).

### Option B: Run the Modular Python Pipeline

The `src/` folder provides three reusable Python modules (`preprocessing.py`, `train.py`, and `evaluate.py`). Run the complete pipeline directly from the repository root in PowerShell using:

```powershell
python -c "import sys; sys.path.insert(0, 'src'); from preprocessing import load_data, preprocess_data; from train import train_model; from evaluate import evaluate_model; df = load_data('data/Mall_Customers.csv'); X, X_scaled, scaler = preprocess_data(df); model, labels = train_model(X_scaled, n_clusters=6); results = evaluate_model(model, X_scaled, labels); print('\n'.join(f'{k}: {v:.4f}' for k, v in results.items()))"
```

Expected output metrics:

```text
Inertia: 133.8684
Silhouette Score: 0.4284
Davies-Bouldin Index: 0.8254
Calinski-Harabasz Score: 135.1021
```

---

## ✅ 21. Project Outcomes

- Successfully segmented **200 retail customers** into **6 distinct, interpretable customer groups** using K-Means clustering on standardised `Age`, `Annual Income (k$)`, and `Spending Score (1-100)` features.
- Validated **K = 6** as the optimal cluster count, achieving the highest **Silhouette Score (`0.4284`)**, a strong **Davies-Bouldin Index (`0.8254`)**, a **Calinski-Harabasz Score of `135.1021`**, and **Inertia of `133.8684`**.
- Identified clear, actionable retail marketing strategies for every customer segment — from retaining high-value VIPs (**Cluster 3**) to unlocking under-engaged affluent buyers (**Cluster 2**).
- Produced **11 publication-quality visualisations**, saved the trained K-Means model and `StandardScaler`, exported segment CSVs, and structured the workflow into clean, reusable Python modules.

---

## 🎓 22. Internship Task Information

| Field | Details |
| :--- | :--- |
| **Organisation** | Prodigy InfoTech |
| **Track** | Machine Learning Internship |
| **Task Number** | Task 02 (`PRODIGY_ML_02`) |
| **Task Title** | Implement a K-Means Clustering Algorithm to Group Customers of a Retail Store Based on Their Purchase History |
| **Status** | Completed |

---

## 👩‍💻 23. Author Information

<div align="center">

**Malarvizhi** (`@malarvizhi2007`)

[![GitHub Profile](https://img.shields.io/badge/GitHub-malarvizhi2007-181717?style=for-the-badge&logo=github&logoColor=white)](https://github.com/malarvizhi2007)
[![Repository](https://img.shields.io/badge/Repository-PRODIGY__ML__02-6C63FF?style=for-the-badge&logo=git&logoColor=white)](https://github.com/malarvizhi2007/PRODIGY_ML_02)

<br />

<img width="100%" src="https://capsule-render.vercel.app/api?type=waving&color=0:6C63FF,50:26D0CE,100:1A2980&height=110&section=footer" alt="Footer Wave" />

</div>
