
from sklearn.metrics import (
    silhouette_score,
    davies_bouldin_score,
    calinski_harabasz_score
)


def evaluate_model(model, X_scaled, labels):

    results = {
        "Inertia": model.inertia_,
        "Silhouette Score": silhouette_score(
            X_scaled, labels
        ),
        "Davies-Bouldin Index": davies_bouldin_score(
            X_scaled, labels
        ),
        "Calinski-Harabasz Score": calinski_harabasz_score(
            X_scaled, labels
        )
    }

    return results
