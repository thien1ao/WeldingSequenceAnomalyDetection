import numpy as np
from sklearn.cluster import KMeans
import pandas as pd

from src.metrics import threshold_summary, agreement_matrix, detection_metrics

GROUP = "group"


def cluster_and_relable_by_size(X, n_clusters, random_state):
    if n_clusters == 1:
        return np.zeros(len(X), dtype=int)

    labels = KMeans(n_clusters, n_init=10, random_state=random_state).fit_predict(X)
    sorted = np.argsort(-np.bincount(labels))
    return np.argsort(sorted)[labels]


def consistency_check(scores_by_method):
    methods = list(scores_by_method)
    ref = scores_by_method[methods[0]].index

    for method in methods[1:]:
        if not scores_by_method[method].index.equals(ref):
            raise ValueError(f"sequences are not consistent")


def compare_resamplers(scores_by_method, top_k, out_dir):
    """ Measures agreement rate between resamplers, using Spearman correlation and top-k overlap """

    consistency_check(scores_by_method)

    methods = list(scores_by_method)
    ranks = {method: scores_to_ranks(scores_by_method[method]) for method in methods}

    for detector in get_cols(scores_by_method[methods[0]]):
        ranks_for_detector = {method: ranks[method][detector].to_numpy() for method in methods}

        spearman, kendall, overlap = agreement_matrix(ranks_for_detector, k=top_k)
        result = pd.concat({"spearman": spearman, "kendall": kendall, f"top{top_k}_overlap": overlap})
        result.to_csv(out_dir / f"resamplers_{detector}.csv")


def scores_cache_config(cfg, method):
    exp_cfg = cfg["experiment"]
    detectors = list(exp_cfg["detectors"])

    out = {
        "data": {k: v for k, v in cfg["data"].items() if k != "cache_dir"},
        "preprocessing": {**cfg["preprocessing"], "resampler": method},
        "grouping": exp_cfg["grouping"],
        "detectors": {name: cfg["detectors"][name] for name in detectors},
        "detector_order": detectors,
    }

    if exp_cfg["augment"]:
        out["augment"] = out["augment"]
    return out
