import itertools

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support


# ===================
# Score and Threshold
# ===================

def compute_robust_z(scores):
    scores = np.asarray(scores, dtype=float)
    median = np.median(scores)
    mad = 1.4826 * np.median(np.abs(scores - median))
    return (scores - median) / (mad if mad > 0 else 1.0)


def compute_robust_threshold(scores, k=3):
    scores = np.asarray(scores, dtype=float)
    median = np.median(scores)
    return median + k * 1.4826 * np.median(np.abs(scores - median))


def compute_thresholds(scores, k=3, percentile=95):
    scores = np.asarray(scores, dtype=float)
    Q1, Q3 = np.percentile(scores, [25, 75])

    std = scores.mean() + k * scores.std()
    mad = compute_robust_threshold(scores, k)
    IQR = Q3 + 1.5 * (Q3 - Q1)
    percentile = np.percentile(scores, percentile)

    return {"std": std, "mad": mad, "percentile": percentile, "IQR": IQR}


# =================
# Ranking Agreement
# =================

def compute_rank_agreement(scores_a, scores_b):
    return float(spearmanr(scores_a, scores_b).statistic)


def top_k(scores, k):
    return set(np.argsort(scores)[-k:].tolist())


def top_k_overlap(scores_a, scores_b, k=20):
    a, b = top_k(scores_a, k), top_k(scores_b, k)
    return len(a & b) / len(a | b)


def compute_kendall(scores_a, scores_b):
    return float(kendalltau(scores_a, scores_b).statistic)


def agreement_matrix(scores_by_name, k=20):
    names = list(scores_by_name)

    spearman = pd.DataFrame(np.eye(len(names)), index=names, columns=names)
    kendall = spearman.copy()
    overlap = spearman.copy()

    for a, b in itertools.combinations(names, 2):
        sa, sb = scores_by_name[a], scores_by_name[b]
        spearman.loc[a, b] = spearman.loc[b, a] = compute_rank_agreement(sa, sb)
        kendall.loc[a, b] = kendall.loc[b, a] = compute_kendall(sa, sb)
        overlap.loc[a, b] = overlap.loc[b, a] = top_k_overlap(sa, sb, k)

    return spearman, kendall, overlap


def compute_consensus_rank(scores_by_name):
    detector_ranks = []

    for scores in scores_by_name.values():
        ranks = pd.Series(scores).rank(pct=True)
        detector_ranks.append(ranks.to_numpy())

    consensus_rank = np.mean(detector_ranks, axis=0)

    return consensus_rank


# ====================
# Detection Evaluation
# ====================

def precision_at_k(y_true, scores, k):
    top = np.argsort(scores)[-k:]
    return float(y_true[top].mean())


def detection_metrics(y_true, scores, k=20):
    y_true = np.asarray(y_true, dtype=bool)
    scores = np.asarray(scores, dtype=float)
    n_pos = int(y_true.sum())

    metrics = {"roc_auc": np.nan, "pr_auc": np.nan, f"precision_at_{k}": np.nan, "pr_baseline": np.nan, "n_pos": n_pos}

    if 0 < n_pos < len(y_true):
        metrics["roc_auc"] = roc_auc_score(y_true, scores)
        metrics["pr_auc"] = average_precision_score(y_true, scores)
        metrics[f"precision_at_{k}"] = precision_at_k(y_true, scores, k)
        metrics["pr_baseline"] = n_pos / len(y_true) # random detector

    return metrics


def threshold_metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {"precision": precision, "recall": recall, "f1": f1, "n_flagged": y_pred.sum()}


# ==========
# Aggegation
# ==========


def top_anomaly_mean(x, k):
    return np.sort(x, 1)[:, -k:].mean(1)


def aggregate(err, method, k=5, eps=1e-6):
    """[N, F, T] --> [N,] """
    if method == "q95_top5":
        feature_err = np.quantile(err, 0.95, axis=2)
        return top_anomaly_mean(feature_err / (np.median(feature_err, axis=0) + eps), k)

    if method == "log_top5":
        feature_err = np.log(err.mean(axis=2) + eps)
        return top_anomaly_mean(feature_err - np.median(feature_err, axis=0), k)

    raise ValueError(f"Unknown aggregation '{method}'")