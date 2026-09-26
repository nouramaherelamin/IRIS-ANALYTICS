from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]

def build_baseline_logistic_pipeline():
    return Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(C=10, max_iter=5000, random_state=42))
    ])

def prepare_features(df):
    if "Id" in df.columns:
        return df[FEATURES].copy()
    return df[FEATURES].copy()
