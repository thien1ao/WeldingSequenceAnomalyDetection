from pathlib import Path
import json
import numpy as np
import matplotlib.pyplot as plt

ROOT = Path(__file__).parent


def save(fig, path, show):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    else:
        plt.close(fig)


def plot_loss(history, val_history, best_epoch=None, log_scale=False):
    fig = plt.figure(figsize=(7, 4), layout="constrained")
    ax = fig.add_subplot()
    epochs = range(1, len(history) + 1)
    ax.plot(epochs, history, marker="o", markersize=3, label="Train")

    if val_history is not None:
        ax.plot(range(1, len(val_history) + 1), val_history, marker="o", markersize=3, label="Validation")

    if best_epoch is not None:
        ax.axvline(best_epoch, color="gray", ls="--", label="Best epoch")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (MSE)")
    ax.set_title("Loss per epoch")
    if log_scale:
        ax.set_yscale("log")
    ax.legend()
    ax.grid(alpha=0.3)
    return fig


def plot_anomalies(anomaly_scores, freq, threshold):
    plt.figure(figsize=(12, 6))

    scatter = plt.scatter(range(len(anomaly_scores)), anomaly_scores, C=anomaly_scores, cmap='coolwarm',
                          norm=plt.Normalize(vmin=0, vmax=threshold*2))

    plt.colorbar(scatter, label='Anomaly Score')
    plt.axhline(y=threshold, color='g', linestyle='--', label='Threshold')
    plt.title(f'Anomaly Scores at frequency {freq}')
    plt.xlabel('Sample Index')
    plt.ylabel('Anomaly Score')
    plt.legend()
    plt.show()

    anomalies_detected = sum(anomaly_scores > threshold)
    return anomalies_detected