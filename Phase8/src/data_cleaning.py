from pathlib import Path
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
TARGET = "Species"

def load_clean_data():
    return pd.read_csv(PROJECT_ROOT / "data" / "cleaned" / "iris_cleaned.csv")

def validate_schema(df):
    required = {"Id", *FEATURES, TARGET}
    missing = required.difference(df.columns)
    if missing:
        raise ValueError(f"Missing required columns: {sorted(missing)}")
    return True
