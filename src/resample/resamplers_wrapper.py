import numpy as np
from src.resample import resamplers


POOL = ['linear', 'bin_mean', 'bin_max']


def run(method, t, values, N):
    if method not in POOL:
        raise ValueError(f"Unknown resampler '{method}', available: {POOL}")
    fn_to_call = globals()[f'run_{method}']
    return fn_to_call(t, values, N)


def run_per_feature(t, values, N, fn):
    t = np.asarray(t, dtype=float)
    t_new = np.linspace(t[0], t[-1], N)

    out = np.zeros((values.shape[1], N))

    for j in range(values.shape[1]):
        mask = np.isfinite(values[:, j])
        t_j, idx = np.unique(t[mask], return_index=True)
        y_j = values[mask, j][idx]

        if len(t_j) == 0:
            continue
        if len(t_j) == 1:
            out[j] = y_j[0]
            continue

        out[j] = fn(t_j, y_j, np.clip(t_new, t_j[0], t_j[-1]))

    return out


def run_linear(t, values, N):
    return run_per_feature(t, values, N, resamplers.linear)


def run_bin_mean(t, values, N):
    return run_per_feature(t, values, N, resamplers.bin_mean)


def run_bin_max(t, values, N):
    return run_per_feature(t, values, N, resamplers.bin_max)