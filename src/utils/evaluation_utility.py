import hashlib
import json

import pandas as pd

from src.metrics import agreement_matrix
from ..helpers import scores_to_ranks, get_detectors, validate_sequence_indices, augment_enabled, subdir


# ============
# Augmentation
# ============

def augment_enabled(cfg):
    return cfg["augment"]["enabled"]


def augment_seeds(cfg):
    aug = cfg["augment"]
    return aug["seeds"] or [aug["random_state"]]


def augment_seeds_cfg(cfg, seed):
    aug_cfg = {k: v for k, v in cfg["augment"].items() if k != "seeds"}
    return {**cfg, "augment": {**aug_cfg, "random_state": seed}}


def save_resampler_metrics(scores_by_method, top_k, out_dir):
    validate_sequence_indices(scores_by_method)

    methods = list(scores_by_method)
    ranks = {method: scores_to_ranks(scores_by_method[method]) for method in methods}

    for detector in get_detectors(scores_by_method[methods[0]]):
        detector_ranks = {method: ranks[method][detector].to_numpy() for method in methods}

        spearman, kendall, overlap = agreement_matrix(detector_ranks, k=top_k)

        metrics = pd.concat({"spearman": spearman, "kendall": kendall, f"top{top_k}_overlap": overlap})
        metrics.to_csv(subdir(out_dir, "metrics") / f"resamplers_{detector}.csv")


# =======
# Caching
# =======

def scores_cache_path(cfg, method, out_dir):
    exp_cfg = cfg["experiment"]

    scores_path_cfg = {
        "data": cfg["data"],
        "preprocessing": {**cfg["preprocessing"], "resampler": method},
        "grouping": exp_cfg["grouping"],
        "detectors": {name: cfg["detectors"][name] for name in exp_cfg["detectors"]},
        "augment": cfg["augment"] if augment_enabled(cfg) else None,
    }

    n_samples = cfg["preprocessing"]["n_samples"]
    txt = json.dumps(scores_path_cfg, sort_keys=True)
    sha256 = hashlib.sha256(txt.encode()).hexdigest()[:10]

    return subdir(out_dir, "scores") / f"scores_{method}_N_{n_samples}_{sha256}.parquet", scores_path_cfg


def scores_by_type(run_cfg, method, scores, detectors, out_dir):
    path, _ = scores_cache_path(run_cfg, method, out_dir)
    labels = pd.read_csv(path.with_name(f"{path.stem}_augment.csv"), index_col="seq_id")
    types = labels.groupby(level=0)["type"].first()

    ranks = scores_to_ranks(scores)
    clean = ranks.drop(index=types.index)

    return pd.concat([pd.DataFrame({"detector": d, "type": types.values, "auc": [(clean[d] < r).mean() 
                    for r in ranks.loc[types.index, d]]}) for d in detectors])