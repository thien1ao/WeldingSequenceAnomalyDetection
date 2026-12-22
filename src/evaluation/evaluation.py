import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from models import model_wrapper
from src.evaluation.helpers import cluster_and_relable_by_size, save_metrics, compare_resamplers
from src.evaluation.helpers import save_detection_report, save_detection_summary, GROUP
from src.data.dataset import build_dataset
from src.data.augment import inject_anomalies


# TODO romove this function since moved to helpers in evaluation 


def run_detectors(X, index, groups, detectors, detectors_cfg, fit_per_group):
    scores = pd.DataFrame(index=index)

    # если обучаем на всех, считаем, что группа одна
    fit_groups = groups if fit_per_group else np.zeros(len(X), dtype=int)

    for name in detectors:
        values = np.zeros(len(X))
        for group in np.unique(fit_groups):
            mask = fit_groups == group
            values[mask] = model_wrapper.run(name, X[mask], detectors_cfg[name])
        scores[name] = values

    scores["group"] = groups
    return scores


def augment_enabled(cfg):
    return cfg["augment"]["enabled"]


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


def scores_cache_path(cfg, method, out_dir):
    """ Cache file name contains resampler, N and a hash of the config that produced the scores """

    key_cfg = scores_cache_config(cfg, method)
    digest = hashlib.sha1(json.dumps(key_cfg, sort_keys=True, default=str).encode()).hexdigest()[:10]
    n_samples = cfg["preprocessing"]["n_samples"]
    return out_dir / f"scores_{method}_N{n_samples}_{digest}.parquet", key_cfg


def evaluate_resampler(cfg, method, out_dir, tag=None):
    """
    Computes anomaly scores and metrics using resampling method.
    tag is appended to output file names (e.g. 'aug3' for augmentation seed 3).
    Returns (scores, detection report or None).
    """

    exp_cfg = cfg["experiment"]
    scores_path, key_cfg = scores_cache_path(cfg, method, out_dir)
    injected_path = scores_path.with_name(scores_path.stem.replace("scores_", "injected_", 1) + ".csv")
    injected, report = None, None
    label = method if tag is None else f"{method}_{tag}"

    if scores_path.exists():
        scores = pd.read_parquet(scores_path)
        if cfg["augment"]:
            injected = pd.read_csv(injected_path, index_col="seq_id")
    else:
        pp_cfg = key_cfg["preprocessing"]
        df, features = build_dataset(cfg["data"], pp_cfg)

        X = df.to_numpy()
        if augment_enabled(cfg):
            X, injected = inject_anomalies(X, df.index, features, pp_cfg["n_samples"], cfg["augment"])
            injected.to_csv(injected_path)

        grouping = exp_cfg["grouping"]
        groups = cluster_and_relable_by_size(X, grouping["n_clusters"], grouping["random_state"])

        scores = run_detectors(X, df.index, groups, exp_cfg["detectors"], cfg["detectors"])
        scores.to_parquet(scores_path)
        scores_path.with_suffix(".json").write_text(json.dumps(key_cfg, indent=2, default=str))

    save_metrics(scores, label, exp_cfg["top_k"], cfg["evaluation"]["threshold"], out_dir)
    if injected is not None:
        report = save_detection_report(scores, injected, label, out_dir)
    return scores, report


def augment_seeds(cfg):
    aug = cfg["augment"]
    return list(aug.get("seeds") or [aug["random_state"]])


def cfg_for_seed(cfg, seed):
    """ Single-seed config: 'seeds' removed so the cache hash depends only on this seed """
    aug = {k: v for k, v in cfg["augment"].items() if k != "seeds"}
    return {**cfg, "augment": {**aug, "random_state": seed}}


def evaluate_resampler_augmented(cfg, method, out_dir):
    """ Repeats the augmented run for every augmentation seed and averages the detection reports """

    reports, first_scores = {}, None
    for seed in augment_seeds(cfg):
        scores, reports[seed] = evaluate_resampler(cfg_for_seed(cfg, seed), method, out_dir, tag=f"aug{seed}")
        if first_scores is None:
            first_scores = scores

    save_detection_summary(reports, method, out_dir)
    return first_scores


def run_experiment(cfg):
    exp_cfg = cfg["experiment"]
    out_dir = Path(exp_cfg["output_dir"])
    out_dir.mkdir(parents=True, exist_ok=True)

    scores_by_method = {}
    for method in exp_cfg["resamplers"]:
        if augment_enabled(cfg):
            scores = evaluate_resampler_augmented(cfg, method, out_dir)
        else:
            scores, _ = evaluate_resampler(cfg, method, out_dir)
        scores_by_method[method] = scores

    if len(scores_by_method) > 1:
        compare_resamplers(scores_by_method, exp_cfg["top_k"], out_dir)

    return scores_by_method