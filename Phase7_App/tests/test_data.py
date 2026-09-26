from pathlib import Path
import pandas as pd
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_cleaning import validate_schema, FEATURES, TARGET

def test_clean_dataset_exists():
    path = ROOT / "data" / "cleaned" / "iris_cleaned.csv"
    assert path.exists()

def test_clean_dataset_schema():
    df = pd.read_csv(ROOT / "data" / "cleaned" / "iris_cleaned.csv")
    assert validate_schema(df)
    assert len(df) == 150
    assert df[TARGET].nunique() == 3
    assert df[FEATURES].isna().sum().sum() == 0

def test_id_not_used_as_model_feature():
    assert "Id" not in FEATURES
