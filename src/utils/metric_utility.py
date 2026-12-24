import numpy as np
import pandas as pd

from src.metrics import agreement_matrix, compute_thresholds, detection_metrics, compute_robust_threshold, threshold_metrics
from src.helpers import get_detectors, scores_to_ranks, subdir
from src.constants import GROUP

# ===================
# Baseline Evaluation
# ===================

def threshold_summary(scores, k=3, percentile=95):
    scores = np.asarray(scores, dtype=float)
    threshold_values = compute_thresholds(scores, k, percentile)

    summary = []

    for method, threshold in threshold_values.items():
        anomalies = scores >= threshold
        n_anomalies = anomalies.sum()

        n_anom = int(n_anomalies)
        frac_anomlies = float(anomalies.mean())

        tmp = {"method": method, "threshold": threshold, "n_anomalies": n_anom, "frac_anomalies": frac_anomlies}
        summary.append(tmp)

    return pd.DataFrame(summary).set_index("method")


def save_agreement(scores, ranks, detectors, method, top_k, out_dir):
    matrices = agreement_matrix({d: ranks[d].to_numpy() for d in detectors}, top_k)

    for name, matrix in zip(["spearman", "kendall", "topk"], matrices):
        matrix.to_csv(subdir(out_dir, "agreement") / f"agreement_{name}_{method}.csv")

    for group, subgroup in ranks.groupby(scores[GROUP]):
        spearman, kendall, _ = agreement_matrix({d: subgroup[d].to_numpy() for d in detectors}, k=top_k)

        spearman.to_csv(subdir(out_dir, "agreement") / f"agreement_spearman_{method}_group{group}.csv")
        kendall.to_csv(subdir(out_dir, "agreement") / f"agreement_kendall_{method}_group{group}.csv")


def save_thresholds(scores, detectors, method, k, out_dir):
    thresholds = {}

    for group, subgroup in scores.groupby(GROUP):
        for detector in detectors:
            values = subgroup[detector].to_numpy()
            thresholds[(group, detector)] = threshold_summary(values, k)

    thresholds = pd.concat(thresholds, names=[GROUP, "detector"])
    thresholds.to_csv(subdir(out_dir, "thresholds") / f"thresholds_{method}.csv")


def save_consensus(ranks, scores, method, out_dir):
    consensus = pd.DataFrame({"consensus": ranks.mean(1), GROUP: scores[GROUP]})
    consensus = consensus.sort_values("consensus", ascending=False)
    consensus.to_csv(subdir(out_dir, "consensus") / f"consensus_{method}.csv")


def save_metrics(scores, method, top_k, k, out_dir):
    ranks = scores_to_ranks(scores)
    detectors = get_detectors(scores)

    save_agreement(scores, ranks, detectors, method, top_k, out_dir)
    save_thresholds(scores, detectors, method, k, out_dir)
    save_consensus(ranks, scores, method, out_dir)


# =======================
# Augmentation Evaluation
# =======================

def save_threshold_metrics(scores, augmented, method, k, out_dir):
    y_true = scores.index.isin(augmented.index)
    rows = {}

    for detector in get_detectors(scores):
        thresholds = scores.groupby(GROUP)[detector].transform(compute_robust_threshold, k)
        y_pred = (scores[detector] >= thresholds).to_numpy()
        rows[detector] = threshold_metrics(y_true, y_pred)

    res = pd.DataFrame.from_dict(rows, orient="index").rename_axis("detector")
    res.to_csv(subdir(out_dir, "metrics") / f"threshold_metrics_{method}.csv")
    return res


def save_detection_metrics(scores, augmented, method, out_dir):
    y_true = scores.index.isin(augmented.index)
    rows = {}

    ranks = scores_to_ranks(scores)
    ranks["consensus"] = ranks.mean(axis=1)

    for detector in ranks.columns:
        rows[detector] = detection_metrics(y_true, ranks[detector])

    res = pd.DataFrame.from_dict(rows, orient="index").rename_axis("detector")
    res.to_csv(subdir(out_dir, "metrics") / f"detection_metrics_{method}.csv")
    return res


# ===============================
# Augmentation Evaluation Summary
# ===============================

def aggregate_metrics(res_by_seed, metrics):
    results = pd.concat(res_by_seed, names=["seed"])

    summary = results.groupby("detector")[metrics].agg(["mean", "std"])
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary


def save_threshold_metrics_summary(res_by_seed, method, out_dir):
    metrics = ["precision", "recall", "f1", "n_flagged"]

    summary = aggregate_metrics(res_by_seed, metrics)
    summary.to_csv(out_dir / f"threshold_metrics_{method}_summary.csv")
    return summary


def save_detection_metrics_summary(res_by_seed, method, out_dir):
    metrics = ["roc_auc", "pr_auc", "precision_at_20"]

    summary = aggregate_metrics(res_by_seed, metrics)
    summary.to_csv(out_dir / f"detection_metrics_{method}_summary.csv")
    return summary


# TODO add q95 min max aggregations 