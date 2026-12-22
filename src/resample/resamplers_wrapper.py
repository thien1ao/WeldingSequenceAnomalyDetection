import numpy as np
from src.resample import resamplers


Pool = ['linear', 'nearest', 'akima', 'cubic', 'bin_mean', 'bin_max']


def run(method, t, values, N):
    if method not in Pool:
        raise ValueError(f"Unknown resampler '{method}', available: {Pool}")
    fn_to_call = globals()[f'run_{method}']
    return fn_to_call(t, values, N)


def run_per_feature(t, values, N, fn):
    t = np.asarray(t, dtype=float)
    t_new = np.linspace(t[0], t[-1], N)
    out = np.zeros((values.shape[1], N))

    for j in range(values.shape[1]):
        mask = np.isfinite(values[:, j])
        tj, idx = np.unique(t[mask], return_index=True)
        yj = values[mask, j][idx]

        if len(tj) == 0:
            continue
        if len(tj) == 1:
            out[j] = yj[0]
            continue
        out[j] = fn(tj, yj, np.clip(t_new, tj[0], tj[-1]))

    return out


def run_linear(t, values, N):
    return run_per_feature(t, values, N, resamplers.linear)


def run_nearest(t, values, N):
    return run_per_feature(t, values, N, resamplers.nearest)


def run_akima(t, values, N):
    return run_per_feature(t, values, N, resamplers.akima)


def run_cubic(t, values, N):
    return run_per_feature(t, values, N, resamplers.cubic)


def run_bin_mean(t, values, N):
    return run_per_feature(t, values, N, resamplers.bin_mean)


def run_bin_max(t, values, N):
    return run_per_feature(t, values, N, resamplers.bin_max)