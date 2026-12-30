
import pandas as pd
from sklearn.preprocessing import StandardScaler


FEATURES = [
    "Age",
    "Annual Income (k$)",
    "Spending Score (1-100)"
]


def load_data(path):
    """Load customer dataset."""
    return pd.read_csv(path)


def preprocess_data(df):
    """Select and scale numerical features."""

    X = df[FEATURES].copy()

    scaler = StandardScaler()

    X_scaled = scaler.fit_transform(X)

    return X, X_scaled, scaler
