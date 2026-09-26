from pathlib import Path
import sys
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.modeling import build_baseline_logistic_pipeline, FEATURES

def test_model_prediction():
    df = pd.read_csv(ROOT / "data" / "cleaned" / "iris_cleaned.csv")
    model = build_baseline_logistic_pipeline()
    model.fit(df[FEATURES], df["Species"])
    pred = model.predict(df[FEATURES].iloc[[0]])
    assert len(pred) == 1
    assert pred[0] in df["Species"].unique()

def test_saved_model_exists():
    assert (ROOT / "models" / "trained_model.pkl").exists()
