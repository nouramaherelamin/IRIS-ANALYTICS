
from pathlib import Path
import pandas as pd
import pickle

ROOT = Path(__file__).resolve().parents[2]

def load_data():
    return pd.read_csv(ROOT / "data" / "iris_cleaned.csv")

def load_csv(name):
    return pd.read_csv(ROOT / "reports" / name)

def load_pca_scores():
    return pd.read_csv(ROOT / "data" / "pca_scores.csv")

def load_clusters():
    return pd.read_csv(ROOT / "data" / "cluster_assignments.csv")

def load_model():
    with open(ROOT / "models" / "trained_model.pkl", "rb") as f:
        return pickle.load(f)
