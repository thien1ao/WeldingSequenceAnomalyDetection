import numpy as np
import pandas as pd

from src.data.prepare import load_sequences
from src.resample import resamplers_wrapper

COLUMNS = ["type", "feature", "magnitude", "start", "length"]


def sample_segment(rng, n_samples, min_length_frac, max_length_frac):
    length = int(n_samples * rng.uniform(min_length_frac, max_length_frac))
    length = min(n_samples, max(1, length))
    start = int(rng.integers(0, n_samples - length + 1))

    return start, length


def _sign(rng):
    return rng.choice([-1.0, 1.0])


def spike(x, rng, m):
    length = int(rng.integers(1, min(10, len(x) + 1)))
    start = int(rng.integers(0, len(x) - length + 1))
    x[start:start + length] += _sign(rng) * m
    return start, length


def dropout(x, rng, m):
    start, length = sample_segment(rng, len(x), 0.05, 0.1)
    x[start:start + length] = x.min() - m
    return start, length


def level_shift(x, rng, m):
    start, length = sample_segment(rng, len(x), 0.10, 0.3)
    x[start:start + length] += _sign(rng) * m
    return start, length


def drift(x, rng, m):
    x += np.linspace(0.0, _sign(rng) * m, len(x))
    return 0, len(x)


def stuck(x, rng, m):
    start, length = sample_segment(rng, len(x), 0.10, 0.3)
    x[start:start + length] = x[start]
    return start, length


def noise(x, rng, m):
    start, length = sample_segment(rng, len(x), 0.10, 0.3)
    x[start:start + length] += rng.normal(0.0, m, length)
    return start, length


AUGMENTATIONS = {
    "spike": spike,
    "dropout": dropout,
    "level_shift": level_shift,
    "drift": drift,
    "stuck": stuck,
    "noise": noise,
}


def apply_augmentation(type, x, rng, magnitude):
    try:
        augmentation = AUGMENTATIONS[type]
    except KeyError:
        raise ValueError(f"Unknow augmentation type")

    return augmentation(x, rng, magnitude)
 

def augment(x, seq_ids, features, lf, method, n_samples, cfg):
    seq_ids = np.asarray(seq_ids)
    x = np.asarray(x, dtype=float)

    fraction = float(cfg["fraction"])
    n_features = min(int(cfg["n_features"]), len(features))
    types = tuple(cfg["types"])
    magnitudes = tuple(cfg["magnitudes"])

    rng = np.random.default_rng(cfg["random_state"])
    rows = rng.choice(len(x), int(round(fraction * len(x))), replace=False)
    selected_ids = [int(seq_ids[row]) for row in rows]   

    sequences = load_sequences(lf, selected_ids, features)
    labels = []

    for row in rows:
        seq_id = int(seq_ids[row])
        t, values = sequences[seq_id]
        values = values.copy()

        type_ = rng.choice(types)
        magnitude = float(rng.choice(magnitudes))
        feature_indices = rng.choice(len(features), n_features, replace=False)

        for feature_idx in feature_indices:
            start, length = apply_augmentation(type_, values[:, feature_idx], rng, magnitude)

            labels.append({"seq_id": seq_id, "type": type_, "feature": features[feature_idx],
                        "magnitude": magnitude, "start": start, "length": length})

        resampled = resamplers_wrapper.run(method, t, values, n_samples)
        x[row] = resampled.ravel()

    label_frame = pd.DataFrame(labels, columns=["seq_id", *COLUMNS]).set_index("seq_id")

    return x, labels