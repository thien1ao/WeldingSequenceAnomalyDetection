import numpy as np
import pandas as pd

from src.data.preprocess import load_sequences
from src.resample import resamplers_wrapper

COLUMNS = ["type", "feature", "magnitude", "start", "length"]


def sample_segment(rng, n_samples, min_length_frac, max_length_frac):
    segment_duration = int(n_samples * rng.uniform(min_length_frac, max_length_frac))
    segment_duration = max(1, segment_duration)

    return rng.integers(0, n_samples - segment_duration + 1), segment_duration


def _sign(rng):
    return rng.choice([-1.0, 1.0])


def spike(x, rng, m):
    """ Short impulse: 1-3 ms, short spike: 2-10 ms """
    length = int(rng.integers(1, 11))
    start = int(rng.integers(0, len(x) - length + 1))
    x[start:start + length] += _sign(rng) * m
    return start, length


def dropout(x, rng, m):
    """ 5-10% dropout below min """
    start, length = sample_segment(rng, len(x), 0.05, 0.1)
    x[start:start + length] = x.min() - m
    return start, length


def level_shift(x, rng, m):
    """ 10-30% baseline shift """
    start, length = sample_segment(rng, len(x), 0.10, 0.3)
    x[start:start + length] += _sign(rng) * m
    return start, length


def drift(x, rng, m):
    """ Linear baseline drift """
    x += np.linspace(0.0, _sign(rng) * m, len(x))
    return 0, len(x)


def stuck(x, rng, m):
    """ 10-30% freeze """
    start, length = sample_segment(rng, len(x), 0.10, 0.3)
    x[start:start + length] = x[start]
    return start, length


def noise(x, rng, m):
    """ Gaussian noise with std m  """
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


def apply_augmentation(type, x, rng, m):
    try:
        augmentation = AUGMENTATIONS[type]
    except KeyError:
        raise ValueError(f"Unknow augmentation type")

    return augmentation(x, rng, m)
 

def augment(x, seq_ids, features, lf, method, n_samples, cfg):
    rng = np.random.default_rng(cfg["random_state"])
    x = np.asarray(x, dtype=float)

    n_aug = int(round(cfg["fraction"] * len(x)))
    rows = rng.choice(len(x), n_aug, replace=False)
    n_features = min(cfg["n_features"], len(features))

    sequences = load_sequences(lf, [int(seq_ids[row]) for row in rows], features)
    labels = []

    for row in rows:
        seq_id = seq_ids[row]
        t, values = sequences[seq_id]
        values = values.copy()

        type_= str(rng.choice(cfg["types"]))
        magnitude = float(rng.choice(cfg["magnitudes"]))

        for idx in rng.choice(len(features), n_features, replace=False):
            start, length = apply_augmentation(type_, values[:, idx], rng, magnitude)

            labels.append({"seq_id": seq_id, "type": type_, "feature": features[idx],
                        "magnitude": magnitude, "start": start, "length": length})

        x[row] = resamplers_wrapper.run(method, t, values, n_samples).ravel()

    labels = pd.DataFrame(labels, columns=["seq_id", *COLUMNS]).set_index("seq_id")

    return x, labels