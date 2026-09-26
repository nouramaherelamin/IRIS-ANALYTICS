import numpy as np
import pandas as pd

def add_engineered_features(df):
    out = df.copy()
    out["PetalArea"] = out["PetalLengthCm"] * out["PetalWidthCm"]
    out["SepalArea"] = out["SepalLengthCm"] * out["SepalWidthCm"]
    out["SepalAspectRatio"] = out["SepalLengthCm"] / out["SepalWidthCm"]
    out["PetalToSepalLengthRatio"] = out["PetalLengthCm"] / out["SepalLengthCm"]
    out["PetalToSepalWidthRatio"] = out["PetalWidthCm"] / out["SepalWidthCm"]
    return out
