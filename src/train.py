
from sklearn.cluster import KMeans


def train_model(X_scaled, n_clusters=6):

    model = KMeans(
        n_clusters=n_clusters,
        init="k-means++",
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    return model, labels
