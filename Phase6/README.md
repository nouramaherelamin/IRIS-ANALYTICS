# Iris Advanced Analytics — Phase 6: Supervised Machine Learning

## Problem
Predict `Species` from the four morphological measurements.

## Features
- SepalLengthCm
- SepalWidthCm
- PetalLengthCm
- PetalWidthCm

`Id` is explicitly excluded because Phase 1 identified it as a leakage-prone identifier.

## Baseline
A majority-class DummyClassifier establishes a naive reference point.

## Models
- Logistic Regression
- KNN
- Decision Tree
- Random Forest
- SVM

## Validation
- Stratified 5-Fold Cross Validation
- Shuffle=True
- Random state=42
- Preprocessing is inside model pipelines where required.

## Tuning
Limited GridSearchCV was used to avoid excessive tuning on a dataset with only 150 observations.
The tuning objective was Macro F1.

## Evaluation
- Accuracy
- Macro Precision
- Macro Recall
- Macro F1
- Confusion matrices
- Classification reports
- Out-of-fold error analysis

## Explainability
Permutation importance was computed as a descriptive explanation artifact.

## Candidate deployment model
The candidate is selected by highest out-of-fold Macro F1 among the tuned models:
**Logistic Regression**

Candidate OOF Macro F1:
**0.9733**

This is not presented as universal superiority; it is the selection rule used for the project artifact.
