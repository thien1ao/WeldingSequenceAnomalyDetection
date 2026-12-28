import json
from pathlib import Path

import numpy as np
import pandas as pd

from src import model_wrapper
from src.data.augment import augment
from src.data.build_dataset import build_dataset
from src.data.prepare import drop_features, load_normalized
from src.utils.evaluation_utility import save_resampler_metrics, scores_cache_path, augment_seeds, augment_seeds_cfg
from src.helpers import cluster_and_relable_by_size, augment_enabled
from src.utils.metric_utility import save_metrics, save_detection_metrics, save_detection_metrics_summary


def run_detectors(X, idx, groups, detectors, detectors_cfg, fit_per_group):
    fit_groups = groups if fit_per_group else np.zeros(len(X), dtype=int)
    scores = pd.DataFrame(index=idx)

    for detector in detectors:
        detector_scores = np.zeros(len(X))
        for group in np.unique(fit_groups):
            mask = fit_groups == group
            detector_scores[mask] = model_wrapper.run(detector, X[mask], detectors_cfg[detector])
        scores[detector] = detector_scores

    scores["group"] = groups
    return scores


def evaluate_resampler(cfg, method, out_dir, tag=None):
    exp_cfg = cfg["experiment"]
    scores_path, scores_path_cfg = scores_cache_path(cfg, method, out_dir)
    
    augmented_path = scores_path.with_name(f"{scores_path.stem}_augment.csv")
    augmented, report = None, None

    label = method if tag is None else f"{method}_{tag}"

    if scores_path.exists():
        scores = pd.read_parquet(scores_path)
        if augment_enabled(cfg):
            augmented = pd.read_csv(augmented_path, index_col="seq_id")

    else:
        pp_cfg = scores_path_cfg["preprocessing"]
        df, features = build_dataset(cfg["data"], pp_cfg)
        df, features = drop_features(df, features, cfg["data"]["exclude"])
        X = df.to_numpy()

        grouping = exp_cfg["grouping"]
        groups = cluster_and_relable_by_size(X, grouping["n_clusters"], grouping["random_state"])

        if augment_enabled(cfg):
            lf = load_normalized(cfg["data"])
            X, augmented = augment(X, df.index, features, lf, method, pp_cfg["n_samples"], cfg["augment"])
            augmented.to_csv(augmented_path)

        scores = run_detectors(X, df.index, groups, exp_cfg["detectors"], cfg["detectors"], grouping["fit_per_group"])
        scores.to_parquet(scores_path)
        scores_path.with_suffix(".json").write_text(json.dumps(scores_path_cfg, indent=2, default=str))

    save_metrics(scores, label, exp_cfg["top_k"], exp_cfg["threshold"], out_dir)

    if augmented is not None:
        report = save_detection_metrics(scores, augmented, label, out_dir)

    return scores, report


def evaluate_resampler_augmented(cfg, method, out_dir):
    reports, first_scores = {}, None
    for seed in augment_seeds(cfg):
        scores, reports[seed] = evaluate_resampler(augment_seeds_cfg(cfg, seed), method, out_dir, tag=f"aug{seed}")
        if first_scores is None:
            first_scores = scores

    save_detection_metrics_summary(reports, method, out_dir)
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
        save_resampler_metrics(scores_by_method, exp_cfg["top_k"], out_dir)

    return scores_by_method