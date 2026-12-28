import numpy as np
from src.resample import resamplers


RESAMPLERS = {
    "linear": resamplers.linear,
    "bin_mean": resamplers.bin_mean,
    "bin_max": resamplers.bin_max,
}


def run(method, t, values, N):
    dn = RESAMPLERS[method]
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