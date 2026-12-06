"""K-Means clustering of study habits, with evaluation."""
import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score, silhouette_score

from .data import DataError, encode, transform

logger = logging.getLogger(__name__)


@dataclass
class HabitModel:
    scaler: object
    kmeans: KMeans
    labels: np.ndarray
    scores: pd.DataFrame
    k: int
    silhouette: float
    stability: float

    def prepare(self, frame):
        """Scale new records exactly like the training data."""
        return self.scaler.transform(encode(frame))


def train(frame, k_min=2, k_max=6, random_state=42, n_init=10):
    """Try each k, keep the best silhouette score, and check seed stability."""
    matrix, scaler = transform(frame)
    distinct = len(np.unique(matrix, axis=0))
    upper = min(k_max, distinct - 1)
    if upper < k_min:
        raise DataError("Not enough different student records to form clusters.")
    rows, models = [], {}
    for k in range(k_min, upper + 1):
        model = KMeans(n_clusters=k, random_state=random_state, n_init=n_init).fit(matrix)
        rows.append({"k": k, "silhouette": silhouette_score(matrix, model.labels_),
                     "inertia": model.inertia_})
        models[k] = model
    scores = pd.DataFrame(rows)
    best = scores.loc[scores["silhouette"].idxmax()]
    k = int(best["k"])
    chosen = models[k]
    # Stability: mean agreement with runs that start from different random seeds.
    agreement = [
        adjusted_rand_score(chosen.labels_, KMeans(
            n_clusters=k, random_state=random_state + i, n_init=n_init).fit_predict(matrix))
        for i in range(1, 6)
    ]
    logger.info("Chose k=%d (silhouette %.3f)", k, best["silhouette"])
    return HabitModel(scaler, chosen, chosen.labels_, scores, k,
                      float(best["silhouette"]), float(np.mean(agreement)))


def cluster_profiles(frame, labels):
    """Average habits and size of each cluster, for interpretation."""
    table = encode(frame)
    table["cluster"] = labels
    profiles = table.groupby("cluster").mean()
    profiles["size"] = table.groupby("cluster").size()
    return profiles
