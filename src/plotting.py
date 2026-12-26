from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt

from sklearn.decomposition import PCA as SklearnPCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_samples

from models.IsolationForest import IsolationForest
from models.KNN import KNN
from models.LOF import LOF
from models.PCA import PCA

from src.constants import GROUP
from src.helpers import cluster_and_relable_by_size
from src.metrics import compute_thresholds

from sklearn.metrics import (
    roc_curve, 
    roc_auc_score, 
    precision_recall_curve,
    average_precision_score,
    precision_recall_fscore_support
)

ROOT = Path(__file__).parent


def _save(fig, path):
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")


# ===================
# Training-Validation
# ===================

def plot_loss(history, val_history, best_epoch=None, log_scale=False, loss="MSE"):
    fig = plt.figure(figsize=(7, 4), layout="constrained")
    ax = fig.add_subplot()
    epochs = range(1, len(history) + 1)
    ax.plot(epochs, history, marker="o", markersize=3, label="Train")

    if val_history is not None:
        ax.plot(range(1, len(val_history) + 1), val_history, marker="o", markersize=3, label="Validation")

    if best_epoch is not None:
        ax.axvline(best_epoch, color="gray", ls="--", label="Best epoch")

    ax.set_xlabel("Epoch")
    ax.set_ylabel(f"Loss ({loss})")
    ax.set_title("Loss per epoch")
    if log_scale:
        ax.set_yscale("log")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


# =========================
# ROC, Threshold, PR-Recall
# =========================

def plot_roc(y_true, scores):
    fp, tp, _ = roc_curve(y_true, scores)
    auc = roc_auc_score(y_true, scores)

    fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
    ax.plot(fp, tp, lw=2, label=f"Detector (AUC = {auc:.2f})")
    ax.plot([0, 1], [0, 1], color="gray", ls="--", label="Random (AUC = 0.50)")
    
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    fig.legend(loc="outside lower center", ncols=2)
    ax.grid(alpha=0.3)
    return fig


def plot_precision_recall(y_true, scores):
    precision, recall, _ = precision_recall_curve(y_true, scores)
    ap = average_precision_score(y_true, scores)
    baseline = np.mean(y_true)

    fig, ax = plt.subplots(figsize=(5, 5), layout="constrained")
    ax.step(recall, precision, where="post", lw=2, label=f"Detector (PR-AUC = {ap:.2f})")
    ax.axhline(baseline, color="gray", ls="--", label=f"Random (PR-AUC = {baseline:.2f})")

    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curve")
    ax.set_ylim(0, 1.05)
    fig.legend(loc="outside lower center", ncols=2)
    ax.grid(alpha=0.3)
    return fig


def plot_threshold(y_true, z, k=3):
    ks = np.linspace(0, 10, 101)
    results = [precision_recall_fscore_support(y_true, z >= t, average="binary", zero_division=0)[:3] for t in ks]
    precision, recall, f1 = np.array(results).T

    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.plot(ks, precision, lw=2, color="#257de0", label="Precision")
    ax.plot(ks, recall, lw=2, color="#f47230", label="Recall")
    ax.plot(ks, f1, lw=2, color="black", label="F1")
    ax.axvline(k, color="gray", ls="--", label=f"Current threshold (k = {k})")

    ax.set_xlabel("Threshold k (median + k * MAD)")
    ax.set_ylabel("Score")
    ax.set_title("Precision, recall and F1 by threshold")
    ax.set_ylim(0, 1.05)
    fig.legend(loc="outside lower center", ncols=2)
    ax.grid(alpha=0.3)
    return fig


# =================================
# PCA, LOF, Isoalation Foresth, KNN 
# =================================

def project_2d(X, standardize):
    X = StandardScaler().fit_transform(X) if standardize else X
    pca = SklearnPCA(n_components=2, random_state=0)
    return pca.fit_transform(X), pca.explained_variance_ratio_


def _finish(fig, ax, title, var, path):
    ax.set(title=title, xlabel=f"PC1 ({var[0]:.1%})", ylabel=f"PC2 ({var[1]:.1%})")
    ax.legend(loc="upper left")
    if path is not None:
        fig.savefig(path, dpi=150, bbox_inches="tight")


def _plot_levels(model, X, cfg, title, top_k, grid_size, path):
    X = np.asarray(X, dtype=float).reshape(len(X), -1)
    scores = model(cfg).fit(X).decision_scores_.ravel()
    is_top = np.zeros(len(X), dtype=bool)
    is_top[np.argsort(scores)[-top_k:]] = True


    X_2d, var = project_2d(X, cfg.get("standardize", False))
    model_2d = model({**cfg, "standardize": False}).fit(X_2d)

    low, high = X_2d.min(axis=0), X_2d.max(axis=0)
    pad = 0.1 * (high - low)
    xx, yy = np.meshgrid(np.linspace(low[0] - pad[0], high[0] + pad[0], grid_size),
                         np.linspace(low[1] - pad[1], high[1] + pad[1], grid_size))

    Z = model_2d.decision_function(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    fig, ax = plt.subplots(figsize=(8, 6))
    levels = np.linspace(Z.min(), np.percentile(Z, 95), 20)
    contour = ax.contourf(xx, yy, Z, levels=levels, cmap="Blues", extend="max")
    fig.colorbar(contour, ax=ax, label="anomaly score (2D)")
    ax.scatter(*X_2d[~is_top].T, c="white", edgecolor="k", s=20, label="normal")
    ax.scatter(*X_2d[is_top].T, c="red", edgecolor="k", s=30, label=f"top-{top_k}")

    _finish(fig, ax, title, var, path)
    return fig, ax, scores


def plot_lof(X, cfg, top_k=20, grid_size=100, path=None):
    return _plot_levels(LOF, X, cfg, "LOF", top_k, grid_size, path)


def plot_knn(X, cfg, top_k=20, grid_size=100, path=None):
    return _plot_levels(KNN, X, cfg, f"KNN (k={cfg['n_neighbors']}, {cfg['method']})", top_k, grid_size, path)


def plot_isolation_forest(X, cfg, top_k=20, grid_size=100, path=None):
    return _plot_levels(IsolationForest, X, cfg, "Isolation Forest", top_k, grid_size, path)


def plot_pca(X, cfg, top_k=20, path=None):
    X = np.asarray(X, dtype=float).reshape(len(X), -1)
    scores = PCA(cfg).fit(X).decision_scores_
    order = np.argsort(scores)
    top = order[-top_k:]

    X_2d, var = project_2d(X, cfg["standardize"])

    fig, ax = plt.subplots(figsize=(8, 6))
    points = ax.scatter(*X_2d[order].T, c=scores[order], cmap="Blues", edgecolor="k", 
                        s=30, vmax=np.percentile(scores, 95))

    fig.colorbar(points, ax=ax, label="reconstruction error", extend="max")
    ax.scatter(*X_2d[top].T, facecolor="none", edgecolor="red", linewidth=1.5, s=80, label=f"top-{top_k}")

    _finish(fig, ax, f"PCA ({cfg['n_components']} components)", var, path)
    return fig, ax, scores


# ============================
# Scree, sulhoutte, Score hist
# ============================

def plot_score_hist(scores, detector, k=3, percentile=95, bins=50, path=None):
    groups = scores.groupby(GROUP)[detector]

    fig, axes = plt.subplots(1, groups.ngroups, figsize=(6 * groups.ngroups, 4), squeeze=False, layout="constrained")

    for ax, (group, values) in zip(axes[0], groups):
        values = values.to_numpy()
        ax.hist(values, bins=bins, color="lightsteelblue", edgecolor="white")

        for i, (name, threshold) in enumerate(compute_thresholds(values, k, percentile).items()):
            n = int((values >= threshold).sum())
            ax.axvline(threshold, color=f"C{i + 1}", ls="--", label=f"{name}: {threshold:.3g} (n={n})")

        ax.set_yscale("log")
        ax.set(title=f"{detector}, group {group} (N={len(values)})", xlabel="score", ylabel="count")
        ax.legend()

    _save(fig, path)
    return fig


def plot_silhoutte(X, grouping, k_max=8, path=None):
    X = np.asarray(X, dtype=float).reshape(len(X), -1)
    curr = max(2, grouping["n_clusters"])
    ks = sorted({*range(2, k_max + 1), curr})

    labels = {k: cluster_and_relable_by_size(X, k, grouping["random_state"]) for k in ks}
    samples = {k: silhouette_samples(X, labels[k]) for k in ks}

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.5), layout="constrained")
    left.plot(ks, [samples[k].mean() for k in ks], marker="o")
    left.set(title="Mean silhouette", xlabel="number of clusters", ylabel="silhouette")
    left.grid(alpha=0.3)

    X_2d, var = project_2d(X, standardize=False)
    for group in range(curr):
        points = X_2d[labels[curr] == group]
        right.scatter(*points.T, s=25, alpha=0.7, edgecolor="white", linewidth=0.5, color=f"C{group}")

        right.scatter(*points.mean(axis=0), marker="X", s=180, color=f"C{group}", edgecolor="black")

    right.set(title=f"K-Means groups, k={curr} (X = centroid)", xlabel=f"PC1 ({var[0]:.1%})", ylabel=f"PC2 ({var[1]:.1%})")

    right.grid(alpha=0.3)

    _save(fig, path)
    return fig


def plot_heatmap(matrix, title, vmin=0, vmax=1, cmap="Blues", path=None):
    values = matrix.to_numpy(dtype=float)
    n_rows, n_cols = values.shape

    fig, ax = plt.subplots(figsize=(1.2 * n_cols + 2, 0.9 * n_rows + 1.5), layout="constrained")
    im = ax.imshow(values, vmin=vmin, vmax=vmax, cmap=cmap, aspect="auto")
    fig.colorbar(im, ax=ax)

    for i in range(n_rows):
        for j in range(n_cols):
            r, g, b, _ = im.cmap(im.norm(values[i, j]))
            dark = 0.299 * r + 0.587 * g + 0.114 * b < 0.5
            ax.text(j, i, f"{values[i, j]:.2f}", ha="center", va="center", color="white" if dark else "black")

    ax.set_xticks(range(n_cols), matrix.columns, rotation=45, ha="right")
    ax.set_yticks(range(n_rows), matrix.index)
    ax.set_title(title)

    _save(fig, path)
    return fig


def plot_scree(X, cfg, max_components=50, path=None):
    X = np.asarray(X, dtype=float).reshape(len(X), -1)
    X = StandardScaler().fit_transform(X) if cfg["standardize"] else X

    n = min(max_components, *X.shape)
    ratio = SklearnPCA(n_components=n, random_state=0).fit(X).explained_variance_ratio_
    cumulative = np.cumsum(ratio)
    components = np.arange(1, n + 1)
    current = cfg["n_components"]

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.bar(components, ratio, color="lightsteelblue", label="per component")
    ax.plot(components, cumulative, marker="o", markersize=3, label="cumulative")

    if current <= n:
        ax.axvline(current, color="red", ls="--", label=f"n_components={current}: {cumulative[current - 1]:.1%}")
    ax.set(title="PCA scree plot", xlabel="component", ylabel="explained variance ratio", ylim=(0, 1.02))
    ax.legend()
    ax.grid(alpha=0.3)

    _save(fig, path)
    return fig


# ===============
# Reconstructions
# ===============

def plot_anomaly(x, x_hat, features, title, n_features=3, path=None):
    err = (x - x_hat) ** 2
    order = np.argsort(err.mean(1))[::-1]
    t = np.linspace(0, 100, x.shape[1])

    fig, axes = plt.subplots(n_features + 1, 1, figsize=(12, 2.2 * n_features + 4), sharex=True,
                             layout="constrained", height_ratios=[1] * n_features + [2])

    for ax, f in zip(axes, order[:n_features]):
        ax.plot(t, x[f], color="steelblue", lw=1, label="signal")
        ax.plot(t, x_hat[f], color="darkorange", lw=1, label="reconstruction")
        ax.fill_between(t, x[f], x_hat[f], color="red", alpha=0.25, label="error")
        ax.set_title(f"{features[f][-60:]} | MSE={err[f].mean():.2f}", fontsize=9)
        ax.set_ylabel("std")

    axes[0].legend(fontsize=8, ncol=3)

    ax = axes[-1]

    im = ax.imshow(err[order], aspect="auto", cmap="Reds", interpolation="nearest",
                   extent=[0, 100, len(order), 0], vmin=0, vmax=np.percentile(err, 99))
    ax.set_yticks(np.arange(len(order)) + 0.5, [features[f][-35:] for f in order], fontsize=6)
    ax.set_xlabel("% of weld")
    fig.colorbar(im, ax=ax, label="squared error", extend="max")

    fig.suptitle(title)
    _save(fig, path)
    return fig


def plot_anomalies(x, x_hat, z, features, seq_ids, top_k=5, n_features=3, out_dir=None):
    z = np.asarray(z)
    if out_dir is not None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)

    figs = []
    for i in np.argsort(z)[::-1][:top_k]:
        path = None if out_dir is None else Path(out_dir) / f"anomaly_seq{seq_ids[i]}.png"
        title = f"seq {seq_ids[i]}, robust z = {z[i]:.1f}"
        figs.append(plot_anomaly(x[i], x_hat[i], features, title, n_features, path))
    return figs


def plot_error_hist(errors, bins=40, path=None):
    """ errors: {loss: (error per sequence, y_true)}, normal vs. synthetic anomalies """
    fig, axes = plt.subplots(2, int(np.ceil(len(errors) / 2)), figsize=(11, 7), squeeze=False, layout="constrained")

    for ax in axes.flat[len(errors):]:
        ax.set_visible(False)

    for ax, (loss, (values, y_true)) in zip(axes.flat, errors.items()):
        values, y_true = np.asarray(values, dtype=float), np.asarray(y_true, dtype=bool)
        edges = np.geomspace(values.min(), values.max(), bins + 1)

        for mask, color, label in [(~y_true, "#2a78d6", "normal"), (y_true, "#eb6834", "synthetic anomaly")]:
            group = values[mask]
            weights = np.full(len(group), 100 / len(group))
            ax.hist(group, bins=edges, weights=weights, histtype="stepfilled", color=color, alpha=0.3)
            ax.hist(group, bins=edges, weights=weights, histtype="step", color=color, lw=2, label=f"{label} (n={len(group)})")
            ax.axvline(np.median(group), color=color, ls="--", lw=1.5)

        ax.set_xscale("log")
        ax.set_title(loss.upper())

        i = list(errors.keys()).index(loss)

        if i // axes.shape[1] == 1:
            ax.set_xlabel("Reconstruction error per sequence (log scale)")

        if i % axes.shape[1] == 0:
            ax.set_ylabel("% of sequences per class")

        ax.grid(alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)

    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=2, frameon=False)
    fig.suptitle("Reconstruction error by training loss (dashed: median)")

    _save(fig, path)
    return fig


def plot_loss_metrics(res, path=None):
    """ res: E4 results, mean and std over the seeds, score = training loss """
    names = {"mse": "MSE", "rmse": "RMSE", "huber": "Huber", "mae": "MAE"}
    metrics = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "precision_at_20": "Precision@20"}

    own = res[res["loss"] == res["score"]].groupby("loss")[list(metrics)]
    mean, std = own.mean().loc[list(names)], own.std().loc[list(names)]

    fig, axes = plt.subplots(1, len(metrics), figsize=(11, 3.8), sharey=True, layout="constrained")

    for ax, (metric, title) in zip(axes, metrics.items()):
        ax.bar(list(names.values()), mean[metric], yerr=std[metric], width=0.55, color="#2a78d6",
               error_kw={"ecolor": "#52514e", "elinewidth": 1.2, "capsize": 3})

        for i, value in enumerate(mean[metric]):
            ax.text(i, 0.03, f"{value:.3f}", ha="center", color="white", fontsize=9, fontweight="bold")

        ax.set_title(title)
        ax.set_ylim(0, 1)
        ax.set_axisbelow(True)
        ax.grid(axis="y", alpha=0.2)
        ax.spines[["top", "right"]].set_visible(False)

    axes[0].set_ylabel("Score")
    fig.suptitle(f"Detection performance by training loss (mean ± std, {res['seed'].nunique()} seeds)")

    _save(fig, path)
    return fig
