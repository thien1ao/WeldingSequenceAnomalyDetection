import itertools

import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
from scipy.special import logsumexp
from sklearn.metrics import roc_auc_score, average_precision_score, precision_recall_fscore_support

import torch
import torch.nn.functional as F


def robust_z(scores):
    scores = np.asarray(scores, dtype=float)
    median = np.median(scores)
    mad = 1.4826 * np.median(np.abs(scores - median))
    return (scores - median) / (mad if mad > 0 else 1.0)


def robust_threshold(scores, k=3):
    scores = np.asarray(scores, dtype=float)
    median = np.median(scores)
    return median + k * 1.4826 * np.median(np.abs(scores - median))


def get_thresholds(scores, k=3, percentile=95):
    scores = np.asarray(scores, dtype=float)
    std = scores.mean() + k * scores.std()
    mad = robust_threshold(scores, k)

    percentile = np.percentile(scores, percentile)

    Q1, Q3 = np.percentile(scores, [25, 75])
    IQR = Q3 + 1.5 * (Q3 - Q1)

    return {"std": std, "mad": mad, "percentile": percentile, "IQR": IQR}


def spearman_rank_correlation(scores_a, scores_b):
    return float(spearmanr(scores_a, scores_b).statistic)


def top_k_indices(scores, k):
    return set(np.argsort(scores)[-k:].tolist())


def jaccard_top_k_similarity(scores_a, scores_b, k=20):
    a, b = top_k_indices(scores_a, k), top_k_indices(scores_b, k)
    return len(a & b) / len(a | b)


def kendall_tau_correlation(scores_a, scores_b):
    return float(kendalltau(scores_a, scores_b).statistic)


def pairwise_rank_agreement(scores_by_name, k=20):
    names = list(scores_by_name)
    eye = np.eye(len(names))

    spearman = pd.DataFrame(eye.copy(), index=names, columns=names)
    kendall = pd.DataFrame(eye.copy(), index=names, columns=names)
    top_k_jaccard = pd.DataFrame(eye.copy(), index=names, columns=names)

    for a, b in itertools.combinations(names, 2):
        s_a, s_b = scores_by_name[a], scores_by_name[b]

        spearman.loc[a, b] = spearman.loc[b, a] = spearman_rank_correlation(s_a, s_b)
        kendall.loc[a, b] = kendall.loc[b, a] = kendall_tau_correlation(s_a, s_b)
        top_k_jaccard.loc[a, b] = top_k_jaccard.loc[b, a] = jaccard_top_k_similarity(s_a, s_b, k)

    return spearman, kendall, top_k_jaccard


def consensus_percentile_rank(scores_by_name):
    ranks = [pd.Series(scores).rank(pct=True).to_numpy() for scores in scores_by_name.values()]
    return np.mean(ranks, axis=0)


def precision_at_k(y_true, scores, k):
    top = np.argsort(scores)[-k:]
    return float(y_true[top].mean())


def detection_metrics(y_true, scores, k=20):
    y_true = np.asarray(y_true, dtype=bool)
    scores = np.asarray(scores, dtype=float)

    if y_true.shape != scores.shape:
        raise ValueError("y_true and scores have different shapes")

    n_pos = int(y_true.sum())
    pr_key = f"precision_at_{k}"

    metrics = {"roc_auc": np.nan, "pr_auc": np.nan, pr_key: np.nan, "pr_baseline": np.nan, "n_pos": n_pos}

    if 0 < n_pos < len(y_true):
        metrics["roc_auc"] = roc_auc_score(y_true, scores)
        metrics["pr_auc"] = average_precision_score(y_true, scores)
        metrics[f"precision_at_{k}"] = precision_at_k(y_true, scores, k)
        metrics["pr_baseline"] = n_pos / len(y_true)

    return metrics


def threshold_metrics(y_true, y_pred):
    precision, recall, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="binary", zero_division=0)
    return {"precision": precision, "recall": recall, "f1": f1, "n_flagged": y_pred.sum()}


def top_k_scores_mean(scores, k):
    scores = np.asarray(scores)
    top_k = np.partition(scores, -k, axis=1)[:, -k:]
    return top_k.mean(axis=1)


def aggregate_err(err, time_aggregation="mean", feature_aggregation="topk_mean", k=5, eps=1e-6):
    err = np.asarray(err, dtype=float)
    time_reducers = {"max": np.max, "mean": np.mean, "median": np.median}

    feature_err = time_reducers[time_aggregation](err, axis=2)
    baseline = np.median(feature_err, axis=0)
    feature_scores = np.log(feature_err + eps) - np.log(baseline + eps)

    if feature_aggregation == "max":
        return np.max(feature_scores, axis=1)
    if feature_aggregation == "mean":
        return np.mean(feature_scores, axis=1)
    if feature_aggregation == "median":
        return np.median(feature_scores, axis=1)
    if feature_aggregation == "topk_mean":
        return top_k_scores_mean(feature_scores, k)
    if feature_aggregation == "logmeanexp":
        return logsumexp(feature_scores, axis=1) - np.log(feature_scores.shape[1])


def reconstruction_loss(x_hat, x, loss="mse", eps=1e-12, delta=1.0):
    if loss == "mse":
        return ((x_hat - x)**2).mean(dim=(1, 2))
    if loss == "mae":
        return (x_hat - x).abs().mean(dim=(1, 2))
    if loss == "rmse":
        return torch.sqrt(((x_hat - x) ** 2).mean(dim=(1, 2)) + eps)
    if loss == "huber":
        return F.huber_loss(h_hat, reduction="none", delta=delta).mean(dim=(1, 2))