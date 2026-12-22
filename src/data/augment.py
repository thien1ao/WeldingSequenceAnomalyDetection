import numpy as np
import pandas as pd


LABEL_COLUMNS = ["type", "feature", "magnitude", "start", "length"]


def _segment(rng, T, min_frac, max_frac):
    length = max(1, int(T * rng.uniform(min_frac, max_frac)))
    start = int(rng.integers(0, T - length + 1))
    return start, length


def _sign(rng):
    return rng.choice([-1.0, 1.0])


def spike(x, rng, m):
    """ Short impulse on 1-3 points, e.g. current spike """
    length = int(rng.integers(1, 4))
    start = int(rng.integers(0, len(x) - length + 1))
    x[start:start + length] += _sign(rng) * m
    return start, length


def dropout(x, rng, m):
    """ Segment of 5-10% drops below the sequence minimum, e.g. arc interruption """
    start, length = _segment(rng, len(x), 0.05, 0.10)
    x[start:start + length] = x.min() - m
    return start, length


def level_shift(x, rng, m):
    """ Segment of 10-30% shifted up or down, e.g. change of operating point """
    start, length = _segment(rng, len(x), 0.10, 0.30)
    x[start:start + length] += _sign(rng) * m
    return start, length


def drift(x, rng, m):
    """ Linear ramp from 0 to +-m over the whole sequence, e.g. heating """
    x += np.linspace(0.0, _sign(rng) * m, len(x))
    return 0, len(x)


def stuck(x, rng, m):
    """ Segment of 10-30% frozen at its first value, e.g. stuck sensor (magnitude unused) """
    start, length = _segment(rng, len(x), 0.10, 0.30)
    x[start:start + length] = x[start]
    return start, length


def noise(x, rng, m):
    """ Gaussian noise with std m on a segment of 10-30%, e.g. interference """
    start, length = _segment(rng, len(x), 0.10, 0.30)
    x[start:start + length] += rng.normal(0.0, m, length)
    return start, length


INJECTORS = {
    "spike": spike,
    "dropout": dropout,
    "level_shift": level_shift,
    "drift": drift,
    "stuck": stuck,
    "noise": noise,
}


def inject_anomalies(X, seq_ids, features, seq_len, cfg):
    """
    Injects one anomaly into a random fraction of sequences.
    X [N, F*T] --> (X_aug [N, F*T], labels DataFrame indexed by seq_id with LABEL_COLUMNS)
    """
    unknown = set(cfg["types"]) - set(INJECTORS)
    if unknown:
        raise ValueError(f"Unknown anomaly types {sorted(unknown)}, available: {list(INJECTORS)}")

    rng = np.random.default_rng(cfg["random_state"])
    X = np.array(X, dtype=float).reshape(len(X), len(features), seq_len)

    n_inject = int(round(cfg["fraction"] * len(X)))
    rows = rng.choice(len(X), n_inject, replace=False)

    labels = []
    for row in rows:
        kind = str(rng.choice(cfg["types"]))
        magnitude = float(rng.choice(cfg["magnitudes"]))
        f = int(rng.integers(len(features)))

        start, length = INJECTORS[kind](X[row, f], rng, magnitude)   # view -> modified in place
        labels.append({"seq_id": seq_ids[row], "type": kind, "feature": features[f],
                       "magnitude": magnitude, "start": start, "length": length})

    labels = pd.DataFrame(labels, columns=["seq_id", *LABEL_COLUMNS]).set_index("seq_id")
    return X.reshape(len(X), -1), labels
