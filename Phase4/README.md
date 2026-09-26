# Iris Advanced Analytics — Phase 4: Feature Engineering & PCA

## Objectives
- Create interpretable derived features.
- Investigate redundancy and multicollinearity.
- Quantify feature-target information.
- Standardize original features correctly for PCA.
- Reduce dimensionality using PCA.
- Interpret explained variance and loadings.
- Visualize species in reduced-dimensional space.

## Engineered features
- PetalArea
- SepalArea
- SepalAspectRatio
- PetalToSepalLengthRatio
- PetalToSepalWidthRatio

Engineered features are treated as analytical candidates, not automatically retained as modeling features.

## PCA
PCA is performed on the four original numerical measurements after standardization. `Id` and `Species` are excluded.

## Leakage note
No target or identifier is used as a PCA input.

## Important
Feature usefulness is assessed descriptively and with a compact cross-validation comparison. Final model selection is reserved for Phase 6.
