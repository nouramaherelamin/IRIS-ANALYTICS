from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score

FEATURES = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]

def kmeans_evaluate(df, k):
    X = StandardScaler().fit_transform(df[FEATURES])
    labels = KMeans(n_clusters=k, n_init=50, random_state=42).fit_predict(X)
    return {
        "labels": labels,
        "silhouette": silhouette_score(X, labels),
        "ari": adjusted_rand_score(df["Species"], labels)
    }
