from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def test_phase_artifacts():
    expected = [
        ROOT / "data" / "cleaned" / "iris_cleaned.csv",
        ROOT / "data" / "processed" / "pca_scores.csv",
        ROOT / "data" / "processed" / "cluster_assignments.csv",
        ROOT / "models" / "trained_model.pkl",
        ROOT / "dashboard" / "app.py",
        ROOT / "dashboard" / "theme.css",
    ]
    missing = [str(p) for p in expected if not p.exists()]
    assert not missing, f"Missing artifacts: {missing}"

def test_pca_artifact_shape():
    path = ROOT / "data" / "processed" / "pca_scores.csv"
    if path.exists():
        df = pd.read_csv(path)
        assert len(df) == 150
        assert {"PC1","PC2","Species","Id"}.issubset(df.columns)
