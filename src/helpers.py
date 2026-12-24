import numpy as np
from pathlib import Path
from sklearn.cluster import KMeans

from src.constants import GROUP


def subdir(out_dir, name):
    path = Path(out_dir) / name
    path.mkdir(parents=True, exist_ok=True)
    return path


def augment_enabled(cfg):
    return cfg["augment"]["enabled"]


def get_detectors(scores):
    return [c for c in scores.columns if c != GROUP]


def scores_to_ranks(scores):
    return scores.groupby(GROUP)[get_detectors(scores)].rank(pct=True)


def cluster_and_relable_by_size(X, n_clusters, random_state):
    if n_clusters == 1:
        return np.zeros(len(X), dtype=int)

    labels = KMeans(n_clusters, n_init=10, random_state=random_state).fit_predict(X)
    sorted = np.argsort(-np.bincount(labels))
    return np.argsort(sorted)[labels]


def validate_sequence_indices(scores_by_method):
    methods = list(scores_by_method)
    reference_idx= scores_by_method[methods[0]].index

    for method in methods[1:]:
        method_idx = scores_by_method[method].index

        if not method_idx.equals(reference_idx):
            raise ValueError(f"Sequence indices differ between {methods[0]}' and '{method}")