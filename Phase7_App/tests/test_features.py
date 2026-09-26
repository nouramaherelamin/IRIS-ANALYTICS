import pandas as pd
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.feature_engineering import add_engineered_features

def test_feature_engineering_values():
    df = pd.DataFrame({
        "SepalLengthCm":[5.0],
        "SepalWidthCm":[2.0],
        "PetalLengthCm":[3.0],
        "PetalWidthCm":[1.0],
    })
    out = add_engineered_features(df)
    assert out.loc[0, "PetalArea"] == 3.0
    assert out.loc[0, "SepalArea"] == 10.0
    assert out.loc[0, "SepalAspectRatio"] == 2.5
