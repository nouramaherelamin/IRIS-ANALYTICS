# 🌸 IRIS ANALYTICS — Advanced Data Analytics & Machine Learning

> A complete, statistically rigorous analytics project built around the Iris dataset.

## ✦ Project Overview

**IRIS ANALYTICS LAB** takes the classic Iris dataset through the complete data science lifecycle:

**Data Quality → EDA → Statistics → Feature Engineering → PCA → Clustering → Classification → Explainability → Dashboard → Testing**

The goal is not to maximize algorithm count. The goal is to demonstrate **correct methodology, statistical reasoning, reproducibility, and clear analytical communication**.

---

## 📊 Dataset

| Property | Value |
|---|---:|
| Samples | 150 |
| Species | 3 |
| Original Features | 4 |
| Target | Species |
| Identifier | Id |
| Missing analytical values | 0 |

### Original Features

- `SepalLengthCm`
- `SepalWidthCm`
- `PetalLengthCm`
- `PetalWidthCm`

### Leakage Prevention

`Id` is deliberately excluded from modeling because its sequence is aligned with the target classes and could create artificial predictive signal.

---

# 🔬 Analytical Phases

## Phase 1 — Dataset Audit & Data Quality

- Dataset profiling
- Data dictionary
- Missing values
- Duplicates
- Duplicate observations ignoring `Id`
- Invalid/impossible values
- Outlier investigation
- Leakage detection
- Raw → Cleaned → Processed layers

## Phase 2 — Exploratory Data Analysis

- Descriptive statistics
- Distribution analysis
- Species balance
- Boxplots
- Scatter plots
- Pairwise relationships
- Correlation analysis
- Species separability

## Phase 3 — Statistical Analysis

- Shapiro-Wilk
- Levene's test
- One-way ANOVA
- Eta-squared
- Omega-squared
- Tukey HSD
- Kruskal-Wallis
- Mann-Whitney + Holm correction
- Confidence intervals

## Phase 4 — Feature Engineering & PCA

- Petal Area
- Sepal Area
- Aspect ratios
- Ratio features
- Redundancy analysis
- VIF
- Mutual information
- Standardization
- PCA
- Loadings
- Explained variance

**PC1 + PC2 explain approximately 95.80% of the standardized variance.**

## Phase 5 — Unsupervised Learning

- K-Means
- Elbow analysis
- Silhouette analysis
- K=2 and K=3
- Hierarchical clustering
- Ward / Complete / Average linkage
- Dendrograms
- Adjusted Rand Index
- Cluster/species comparison

## Phase 6 — Supervised Machine Learning

Models:

- Logistic Regression
- KNN
- Decision Tree
- Random Forest
- SVM

Validation:

- Stratified 5-Fold CV
- Pipeline-based preprocessing
- Limited GridSearchCV
- Accuracy
- Macro Precision
- Macro Recall
- Macro F1
- Confusion matrices
- Error analysis

The strongest candidates reach approximately **97% out-of-fold performance**, while the project avoids claiming that small differences imply universal superiority.

## Phase 7 — IRIS ANALYTICS LAB

Interactive Streamlit application:

- Overview
- Species Explorer
- Feature Analysis
- Relationships
- Statistics
- PCA & Clustering
- Machine Learning
- Live Prediction

### Visual Theme

🌲 Forest Green  
🤍 Ivory / Cream  
💜 Lavender / Plum  
🌸 Botanical Iris identity

## Phase 8 — Final Portfolio Package

- Final report
- README
- Source modules
- Tests
- Reproducibility files
- Dashboard
- Saved model
- Figures
- Reports
- Notebooks

---

# 🧠 Key Analytical Findings

### 1. Species structure is not equally separated

Setosa occupies a distinct region of the measurement space, while Versicolor and Virginica overlap more strongly.

### 2. Petal measurements are highly informative

Petal Length and Petal Width show strong relationships and contribute substantially to species discrimination.

### 3. Statistical significance is supported by effect-size analysis

ANOVA results are accompanied by effect sizes and confidence intervals rather than relying on p-values alone.

### 4. Unsupervised learning recovers meaningful structure

Clustering can recover strong species-related structure without using the Species label during cluster formation.

### 5. Classification errors reflect the underlying overlap

The most persistent classification boundary is Versicolor ↔ Virginica.

---

# 🗂️ Project Structure

```text
Iris-Advanced-Analytics/
│
├── data/
│   ├── raw/
│   ├── cleaned/
│   └── processed/
│
├── notebooks/
│   ├── 01_dataset_audit.ipynb
│   ├── 02_eda.ipynb
│   ├── 03_statistical_analysis.ipynb
│   ├── 04_feature_engineering_pca.ipynb
│   ├── 05_clustering.ipynb
│   ├── 06_classification.ipynb
│   └── 07_final_analysis.ipynb
│
├── src/
│   ├── data_cleaning.py
│   ├── feature_engineering.py
│   ├── statistics.py
│   ├── clustering.py
│   ├── modeling.py
│   └── visualization.py
│
├── dashboard/
│   ├── app.py
│   ├── theme.css
│   ├── components/
│   ├── utils/
│   └── assets/
│
├── models/
├── figures/
├── reports/
├── tests/
│
├── requirements.txt
├── README.md
└── .gitignore
```

---

# 🚀 Run Locally

### 1. Clone the repository

```bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd Iris-Advanced-Analytics
```

### 2. Create environment

```bash
python -m venv .venv
```

### 3. Activate

Windows:

```bash
.venv\Scripts\activate
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Run tests

```bash
pytest -q
```

### 6. Launch dashboard

```bash
streamlit run dashboard/app.py
```

---

# 🧪 Testing

The project contains tests for:

- Data loading
- Dataset schema
- Feature engineering
- Leakage prevention
- Model prediction
- Saved model artifact
- PCA artifact
- Dashboard artifact structure

Run:

```bash
pytest -q
```

---

# ⚠️ Limitations

The Iris dataset is intentionally small and simple.

This project therefore does **not** claim that benchmark classification performance represents production performance on real-world iris populations.

Important limitations include:

- Small sample size
- Limited measurements
- Historical benchmark dataset
- Cross-sectional observations
- Limited external generalizability
- No causal inference

---

# 🌸 Dashboard

**IRIS ANALYTICS LAB**

> *Small Flowers. Big Insights.*

The dashboard transforms the analytical results into an interactive visual product while preserving the project's statistical and ML methodology.

---

## 👩‍💻 Portfolio

Built as a complete Data Analytics + Machine Learning portfolio project.

**Author:** Noura Maher Elamin

---

## 📄 Final Report

See:

```text
reports/FINAL_REPORT.md
```


## Dashboard Redesign

The Streamlit dashboard was redesigned around the supplied Iris Analytics reference and asset set. It uses a compact four-item navigation: Overview, Analysis, Machine Learning, and Prediction. The UI uses an Iris-only palette of deep purple, violet, lavender, white, cool lavender-gray, and subtle gold. The analytical backend, reports, saved model, and dataset remain unchanged.

Run with:

```bash
python -m streamlit run dashboard/app.py
```
