import pandas as pd
from scipy import stats

def one_way_anova(df, feature):
    groups = [g[feature].dropna().to_numpy()
              for _, g in df.groupby("Species", sort=True)]
    return stats.f_oneway(*groups)
