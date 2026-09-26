# 🌸 IRIS ANALYTICS

> **A complete Iris Data Science & Machine Learning analytics project**
>
> Scientific exploration • Statistical analysis • PCA • Clustering •
> Machine Learning • Explainability • Interactive Streamlit Dashboard

------------------------------------------------------------------------

## 📌 Project Overview

**IRIS ANALYTICS** is an end-to-end data science project built around
the classic **Iris dataset**.

The project combines:

-   Data understanding and validation
-   Exploratory Data Analysis (EDA)
-   Descriptive statistics
-   Statistical hypothesis testing
-   Correlation analysis
-   Principal Component Analysis (PCA)
-   Unsupervised clustering
-   Supervised machine learning
-   Cross-validation
-   Model evaluation
-   Feature importance / explainability
-   Interactive prediction
-   A polished Streamlit dashboard

The final application presents the analysis through a visual,
interactive interface designed around an **Iris / lavender / scientific
analytics** visual identity.

------------------------------------------------------------------------

## 🎯 Project Objectives

The project aims to answer the following questions:

1.  What does the Iris dataset look like?
2.  How are the three Iris species distributed?
3.  Which measurements differ most between species?
4.  How strongly are the four measurements correlated?
5.  Which features explain the separation between species?
6.  Can PCA represent the structure of the dataset in a
    lower-dimensional space?
7.  Can clustering recover meaningful groups?
8.  Which classification models perform well?
9.  How stable are the models under cross-validation?
10. Which features contribute most to model predictions?
11. Can the trained model classify a new Iris flower interactively?

------------------------------------------------------------------------

# 📂 Project Structure

A recommended complete project structure is:

``` text
IRIS_ANALYTICS/
│
├── data/
│   └── Iris dataset / cleaned dataset
│
├── reports/
│   ├── anova_results.csv
│   ├── confidence_intervals.csv
│   ├── tukey_results.csv
│   ├── variance_tests.csv
│   ├── pca_explained_variance.csv
│   ├── pca_loadings.csv
│   ├── clustering_results.csv
│   ├── model_comparison.csv
│   ├── permutation_importance.csv
│   └── final_test_metrics.csv
│
├── models/
│   └── trained model artifacts, when available
│
├── dashboard/
│   ├── app.py
│   ├── theme.css
│   └── assets/
│       ├── hero images
│       ├── Iris species images
│       └── interface graphics
│
├── notebooks/
│   └── analysis notebooks, when included
│
├── README.md
└── requirements.txt
```

> The dashboard reads analytical outputs from the `reports/` directory
> and the dataset from `data/`. Optional report files are handled
> conditionally where supported by the application.

------------------------------------------------------------------------

# 🧰 Technologies Used

## Programming Language

-   Python

## Data Analysis

-   Pandas
-   NumPy
-   SciPy

## Machine Learning

-   Scikit-learn

## Visualization

-   Plotly

## Dashboard

-   Streamlit

## Front-End Styling

-   HTML
-   CSS
-   Custom Streamlit CSS
-   Google Fonts / typography styling where configured

------------------------------------------------------------------------

# 🌸 Dataset

The project uses the **Iris flower dataset**, containing measurements
for three species:

-   **Iris setosa**
-   **Iris versicolor**
-   **Iris virginica**

The four primary numerical measurements are:

  Feature           Description
  ----------------- --------------
  `SepalLengthCm`   Sepal length
  `SepalWidthCm`    Sepal width
  `PetalLengthCm`   Petal length
  `PetalWidthCm`    Petal width

The classification target is:

``` text
Species
```

The dataset contains:

-   **150 samples**
-   **3 species**
-   **4 numerical features**

------------------------------------------------------------------------

# 🔬 Analysis Workflow

## 1. Exploratory Data Analysis

The project explores:

-   Dataset structure
-   Feature distributions
-   Species distribution
-   Feature relationships
-   Scatter plots
-   Box plots
-   Feature comparisons
-   Correlation matrix

The dashboard provides interactive visualizations for exploring these
relationships.

------------------------------------------------------------------------

## 2. Statistical Analysis

The statistical analysis includes:

### One-Way ANOVA

Used to investigate whether the mean of each feature differs across Iris
species.

Output:

``` text
reports/anova_results.csv
```

### Confidence Intervals

Feature-level confidence intervals are provided through:

``` text
reports/confidence_intervals.csv
```

### Tukey HSD

Pairwise post-hoc comparisons can be stored in:

``` text
reports/tukey_results.csv
```

### Variance / Assumption Tests

Where available:

``` text
reports/variance_tests.csv
```

------------------------------------------------------------------------

# 📉 Correlation Analysis

The project investigates relationships between:

-   Sepal Length
-   Sepal Width
-   Petal Length
-   Petal Width

A correlation matrix is displayed in the dashboard to make relationships
between measurements easy to interpret.

The analysis is particularly useful for understanding the relationship
between petal measurements and species separation.

------------------------------------------------------------------------

# 🧮 Principal Component Analysis

PCA is used to reduce the four-dimensional feature space into principal
components.

Outputs include:

``` text
reports/pca_explained_variance.csv
reports/pca_loadings.csv
```

The dashboard visualizes:

-   PCA species projection
-   Explained variance
-   PCA loadings

This provides a lower-dimensional view of the dataset while preserving
as much variance as possible.

------------------------------------------------------------------------

# 🔵 Clustering

The project also explores the dataset using unsupervised learning.

The clustering analysis is presented through:

-   Cluster visualization
-   PCA-based cluster visualization when available
-   Cluster result tables

Relevant output:

``` text
reports/clustering_results.csv
```

The purpose is to investigate whether natural groups in the measurements
correspond to the known Iris species.

------------------------------------------------------------------------

# 🤖 Machine Learning

The classification section compares multiple models.

The dashboard supports the following model families:

### Logistic Regression

A linear classification model used as a strong baseline for the Iris
classification task.

### K-Nearest Neighbors (KNN)

Classifies observations according to nearby training examples.

### Decision Tree

A rule-based tree model that creates interpretable decision boundaries.

### Random Forest

A tree-ensemble model represented in the saved model-comparison results
when available.

### Support Vector Machine (SVM)

A margin-based classifier suitable for the relatively small, structured
Iris dataset.

### Gaussian Naive Bayes

Used as a lightweight probabilistic classifier where included in the
live evaluation workflow.

------------------------------------------------------------------------

# 📊 Model Evaluation

The project evaluates classification performance using:

-   Accuracy
-   Accuracy standard deviation
-   Macro Precision
-   Macro Recall
-   Macro F1

The saved model comparison is loaded from:

``` text
reports/model_comparison.csv
```

The dashboard provides a visual comparison between models and a detailed
metrics table.

------------------------------------------------------------------------

# 🔁 Cross-Validation

The project uses **5-fold cross-validation** for model comparison.

Cross-validation helps estimate model performance across multiple
train/validation splits rather than relying on a single split.

The dashboard presents the cross-validation results through:

-   Comparison charts
-   Accuracy
-   Precision
-   Recall
-   F1
-   Model metrics

------------------------------------------------------------------------

# 🔍 Explainability

The project includes permutation-based feature importance where
available.

Output:

``` text
reports/permutation_importance.csv
```

The dashboard visualizes the relative importance of:

-   Petal Length
-   Petal Width
-   Sepal Length
-   Sepal Width

This helps explain which measurements contribute most strongly to
classification performance.

------------------------------------------------------------------------

# 🧪 Final Evaluation

The dashboard provides a dedicated **Final Evaluation** section.

Depending on the available project artifacts, it can display:

-   Accuracy
-   Macro Precision
-   Macro Recall
-   Macro F1
-   Confusion Matrix

If dedicated final-test metrics are available, the dashboard reads:

``` text
reports/final_test_metrics.csv
```

Otherwise, the application can use a leakage-safe out-of-fold evaluation
of the saved classifier workflow where configured.

------------------------------------------------------------------------

# 🎯 Interactive Prediction

The dashboard includes an interactive prediction page.

Users can provide:

``` text
Sepal Length
Sepal Width
Petal Length
Petal Width
```

The application then returns the predicted Iris species.

The prediction interface is designed to make the machine-learning
workflow understandable without requiring users to write Python code.

------------------------------------------------------------------------

# 🖥️ Streamlit Dashboard

The final dashboard is organized into four primary sections:

``` text
Overview
Analysis
Machine Learning
Prediction
```

------------------------------------------------------------------------

## 🏠 Overview

The Overview page introduces the project and provides a visual summary
of the Iris dataset.

It includes:

-   Project hero section
-   Dataset KPIs
-   Species distribution
-   Feature relationships
-   Correlation matrix
-   Species characteristics
-   Iris imagery
-   Quick-access navigation

------------------------------------------------------------------------

## 📊 Analysis

The Analysis area contains the scientific exploration workflow:

``` text
EDA
Statistics
PCA
Clustering
```

The interface allows users to explore different analytical perspectives
without leaving the dashboard.

------------------------------------------------------------------------

## 🤖 Machine Learning

The Machine Learning page includes:

-   Cross-validation comparison
-   Model metrics
-   Explainability
-   Feature importance
-   Final evaluation
-   Confusion matrix

The goal is to connect model performance with interpretable analytical
evidence.

------------------------------------------------------------------------

## 🔮 Prediction

The Prediction page provides an interactive interface for entering
flower measurements and obtaining a model prediction.

------------------------------------------------------------------------

# 🎨 UI / UX Design

The dashboard uses a custom **Iris-inspired lavender and purple theme**.

### Main visual characteristics

-   Deep purple sidebar
-   Lavender accent colors
-   White analytical cards
-   Rounded containers
-   Soft shadows
-   Iris flower imagery
-   Serif display typography
-   Clean scientific dashboard layout
-   Interactive Plotly charts
-   Hover transitions
-   Lightweight page transitions

The styling is separated into:

``` text
dashboard/theme.css
```

so visual changes can be made without modifying the core Python logic.

------------------------------------------------------------------------

# ⚡ Performance

The dashboard is designed to avoid unnecessary recomputation.

Caching is used where appropriate for:

-   Dataset loading
-   Report loading
-   Asset loading
-   Model-related resources

Interactive visualizations use Plotly with unnecessary browser controls
disabled where appropriate.

The application also avoids rendering unnecessary analytical sections
when possible.

------------------------------------------------------------------------

# 🚀 Installation

## 1. Clone the repository

``` bash
git clone <YOUR_GITHUB_REPOSITORY_URL>
cd IRIS_ANALYTICS
```

## 2. Create a virtual environment

### Windows

``` bash
python -m venv .venv
.venv\Scripts\activate
```

### macOS / Linux

``` bash
python3 -m venv .venv
source .venv/bin/activate
```

## 3. Install dependencies

``` bash
pip install -r requirements.txt
```

If the project does not yet contain a `requirements.txt`, install the
core dependencies:

``` bash
pip install streamlit pandas numpy scipy scikit-learn plotly
```

------------------------------------------------------------------------

# ▶️ Run the Dashboard

From the project root:

``` bash
python -m streamlit run dashboard/app.py
```

Streamlit will provide a local URL similar to:

``` text
http://localhost:8501
```

Open the displayed URL in your browser.

------------------------------------------------------------------------

# 📦 Requirements

A typical `requirements.txt` for the dashboard is:

``` text
streamlit>=1.36,<2.0
pandas>=2.1,<3.0
numpy>=1.26,<3.0
scipy>=1.11,<2.0
scikit-learn>=1.4,<2.0
plotly>=5.20,<7.0
```

------------------------------------------------------------------------

# 🧭 Application Flow

``` text
                ┌─────────────────────┐
                │     Iris Dataset    │
                └──────────┬──────────┘
                           │
                           ▼
                ┌─────────────────────┐
                │ Data Understanding  │
                └──────────┬──────────┘
                           │
            ┌──────────────┼──────────────┐
            ▼              ▼              ▼
         EDA          Statistics         PCA
            │              │              │
            └──────────────┼──────────────┘
                           ▼
                     Clustering
                           │
                           ▼
                 Machine Learning
                           │
            ┌──────────────┼──────────────┐
            ▼              ▼              ▼
       Cross-Val       Explainability   Evaluation
            │              │              │
            └──────────────┼──────────────┘
                           ▼
                     Prediction
                           │
                           ▼
                 Streamlit Dashboard
```

------------------------------------------------------------------------

# 📈 Key Deliverables

The project brings together:

-   Clean analytical data
-   Statistical reports
-   PCA outputs
-   Clustering outputs
-   Model comparison
-   Explainability results
-   Final evaluation
-   Interactive dashboard
-   Interactive prediction
-   Custom visual theme

------------------------------------------------------------------------

# 🧪 Quality & Validation

Before running the dashboard, it is recommended to verify:

``` text
✓ Dataset exists
✓ reports/ exists
✓ Required report CSV files exist
✓ dashboard/app.py exists
✓ dashboard/theme.css exists
✓ Assets exist
✓ requirements are installed
✓ Streamlit starts successfully
```

------------------------------------------------------------------------

# 🛠️ Troubleshooting

## Streamlit is not recognized

Use:

``` bash
python -m streamlit run dashboard/app.py
```

instead of:

``` bash
streamlit run dashboard/app.py
```

------------------------------------------------------------------------

## ModuleNotFoundError

Install dependencies:

``` bash
pip install -r requirements.txt
```

------------------------------------------------------------------------

## Port already in use

Run Streamlit on another port:

``` bash
python -m streamlit run dashboard/app.py --server.port 8502
```

------------------------------------------------------------------------

## Missing report file

Some analytical sections depend on CSV files under:

``` text
reports/
```

Make sure the required report files generated during the analysis
workflow are present.

Optional outputs are handled conditionally where implemented by the
dashboard.

------------------------------------------------------------------------

# 🌐 Deployment

The application can be deployed to a Streamlit-compatible hosting
service.

Before deployment, make sure the repository contains:

``` text
dashboard/app.py
dashboard/theme.css
data/
reports/
models/
requirements.txt
```

and that all required assets use repository-relative paths.

------------------------------------------------------------------------

# 🔐 Reproducibility

For reproducible results:

-   Keep the same dataset version.
-   Keep the same feature definitions.
-   Keep random seeds where configured.
-   Preserve the generated report files.
-   Use the project requirements file.
-   Run the dashboard from the project root.

------------------------------------------------------------------------

# 👩‍💻 Author

**Noura Maher Elamin**

Data Analysis • Machine Learning • Data Science • Web Development

### LinkedIn

https://www.linkedin.com/in/nouramaherelamin/

### GitHub

https://github.com/nouramaherelamin

------------------------------------------------------------------------

# 📜 Project Status

**Status: Completed Interactive Analytics Dashboard**

The project combines statistical analysis, unsupervised learning,
supervised machine learning, model evaluation, explainability, and
interactive prediction in one Streamlit application.

------------------------------------------------------------------------

# ⭐ Highlights

``` text
🌸 Iris Dataset Analytics
📊 Exploratory Data Analysis
📐 Statistical Testing
🔗 Correlation Analysis
🧮 PCA
🔵 Clustering
🤖 Machine Learning
🔁 5-Fold Cross-Validation
📈 Model Comparison
🔍 Explainability
🎯 Final Evaluation
🔮 Interactive Prediction
🎨 Custom Streamlit UI
⚡ Cached / optimized dashboard workflow
```

------------------------------------------------------------------------

## © 2026 IRIS ANALYTICS

Created & Developed by **Noura Maher Elamin**
