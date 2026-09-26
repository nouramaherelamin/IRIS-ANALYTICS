# IRIS ADVANCED ANALYTICS
## Final Analytical Report — Phase 8

### Executive Summary

This project applies a complete analytical lifecycle to the classic Iris dataset:
data quality → exploratory analysis → statistical inference → feature engineering → PCA → clustering → supervised classification → explainability → interactive dashboard.

The project intentionally avoids using the `Id` identifier as a predictive feature because its ordering is aligned with the species labels and could create target leakage.

### Dataset

- Observations: **150**
- Original analytical measurements: **4**
- Species: **3**
- Target: **Species**
- Identifier: **Id**
- Missing values in cleaned analytical features: **0**

### Data Quality

The project separates raw/cleaned/processed data and preserves the original analytical structure. Quality checks include missing values, duplicates, identifier leakage, data types, invalid values, and outlier investigation.

Outliers were investigated rather than automatically removed because legitimate biological observations should not be discarded solely because they are statistically unusual.

### Exploratory Analysis

The EDA examined distributions, species balance, feature relationships, boxplots, pairwise structure, and correlations.

The strongest original-feature relationship is between petal length and petal width. The visual analysis also shows that Setosa occupies a more distinct region, while Versicolor and Virginica have more overlap.

### Statistical Analysis

One-way ANOVA was performed for each original measurement.

All four features showed statistically significant species-level mean differences at the project's alpha level. Effect sizes were also calculated so that statistical significance was not interpreted in isolation.

Variance diagnostics showed that equal-variance assumptions were not uniformly satisfied across features. Therefore, the project also includes non-parametric validation and multiple-comparison procedures.

### Feature Engineering

Candidate engineered features included:

- Petal area
- Sepal area
- Sepal aspect ratio
- Petal-to-sepal length ratio
- Petal-to-sepal width ratio

Redundancy analysis showed strong correlations among several engineered variables and their source measurements. This is why engineered features are treated as analytical candidates rather than automatically included in every model.

### PCA

PCA was performed on the four standardized original measurements.

The first two components explain approximately **95.80%** of the standardized feature variance.

This provides a compact two-dimensional representation useful for visualization and clustering analysis.

### Unsupervised Learning

K-Means and hierarchical clustering were evaluated without using the Species label as an input.

K-Means was evaluated across multiple values of K, with explicit comparison of K=2 and K=3. Silhouette Score measured internal cluster structure, while Adjusted Rand Index was used only after clustering to compare discovered groups with the known species labels.

The results show strong structure around Setosa and greater overlap between Versicolor and Virginica.

### Supervised Machine Learning

The classification task predicts Species from:

- Sepal Length
- Sepal Width
- Petal Length
- Petal Width

`Id` is excluded.

Models evaluated:

- Logistic Regression
- KNN
- Decision Tree
- Random Forest
- SVM

Validation uses Stratified 5-Fold Cross Validation. Preprocessing is kept inside pipelines where required.

The naive majority-class baseline is approximately 33.3% accuracy because the three species are balanced.

The tuned-model evaluation produced approximately **97% out-of-fold accuracy / Macro F1 for the strongest candidates**, with small differences among the leading models. The project therefore avoids presenting a tiny performance difference as evidence of universal superiority.

The saved deployment candidate follows the predefined selection rule of highest out-of-fold Macro F1:

**Logistic Regression** with selection value approximately **0.9733**.

### Error Analysis

Model errors are concentrated around the **Versicolor ↔ Virginica** boundary. This is consistent with the unsupervised and exploratory findings showing greater overlap between those two species.

### Explainability

Permutation importance was computed to provide a model-agnostic feature-importance view.

Feature importance is presented as an explanation of model behavior, not as evidence of biological causation.

### Dashboard

The project includes **IRIS ANALYTICS LAB**, a Streamlit dashboard with:

1. Overview
2. Species Explorer
3. Feature Analysis
4. Relationships
5. Statistics
6. PCA & Clustering
7. Machine Learning
8. Live Prediction

The dashboard uses the supplied visual direction: forest green, ivory/cream, lavender/plum accents, botanical imagery, rounded analytical cards, and a scientific/editorial presentation.

### Limitations

1. The dataset contains only 150 observations.
2. It is a classic, historically used benchmark dataset.
3. The feature space contains only four original measurements.
4. The observations are cross-sectional.
5. Excellent benchmark performance should not be generalized to unseen real-world populations without external validation.
6. Clustering agreement with labels does not establish biological causality.
7. Statistical significance does not automatically imply practical or biological importance.

### Reproducibility

The repository includes:

- `requirements.txt`
- `.gitignore`
- reusable source modules
- phase-specific notebooks
- tests
- saved model pipeline
- processed analytical artifacts
- dashboard
- figures
- reports

### Final Analytical Flow

```text
RAW DATA
   ↓
DATA QUALITY
   ↓
EDA
   ↓
STATISTICS
   ↓
FEATURE ENGINEERING
   ↓
PCA
   ↓
CLUSTERING
   ↓
CLASSIFICATION
   ↓
MODEL EVALUATION
   ↓
EXPLAINABILITY
   ↓
DASHBOARD
   ↓
TESTING + DOCUMENTATION
   ↓
PORTFOLIO
```

### Conclusion

The completed project demonstrates a reproducible analytical workflow rather than an algorithm collection. The strongest recurring finding across the phases is the separation of Setosa from the other species and the greater overlap between Versicolor and Virginica, supported by exploratory structure, statistical analysis, unsupervised clustering, and classification error analysis.
