# Iris Advanced Analytics — Phase 5: Unsupervised Learning

## Objective
Test whether the natural structure of the four Iris measurements can recover the known species without using the Species label during clustering.

## Methods
### K-Means
- K=2 and K=3 explicitly evaluated
- K=2..8 evaluated for inertia and silhouette
- Standardized original numerical features
- PCA used only for visualization

### Hierarchical clustering
- Ward linkage
- Complete linkage
- Average linkage
- K=2 and K=3 evaluations
- Dendrograms

## Evaluation
After clusters are created, they are compared with the known Species labels using:
- Silhouette Score
- Adjusted Rand Index (ARI)
- Cluster/species contingency tables
- Descriptive cluster purity

## Leakage rule
`Species` is NEVER used as an input to clustering.
`Id` is NEVER used as a clustering feature.

Species labels are introduced only after clustering for external evaluation.

## Interpretation
Clustering quality metrics describe structure; they do not establish biological truth or causality.
