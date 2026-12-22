import numpy as np
from scipy import interpolate, signal


def linear(t, y, t_new):
    return np.interp(t_new, t, y)


def nearest(t, y, t_new):
    return interpolate.interp1d(t, y, kind='nearest')(t_new)


def akima(t, y, t_new):
    if len(t) < 3:
        return linear(t, y, t_new)
    return interpolate.Akima1DInterpolator(t, y)(t_new)


def cubic(t, y, t_new):
    if len(t) < 4:
        return linear(t, y, t_new)
    return interpolate.CubicSpline(t, y)(t_new)


def bin_mean(t, y, t_new):
    idx, centers = _bins(t, t_new)
    sums = np.bincount(idx, weights=y, minlength=len(t_new))
    counts = np.bincount(idx, minlength=len(t_new))
    out = np.full(len(t_new), np.nan)
    out[counts > 0] = sums[counts > 0] / counts[counts > 0]
    return _fill_empty(out, centers)


def bin_max(t, y, t_new):
    idx, centers = _bins(t, t_new)
    out = np.full(len(t_new), -np.inf)
    np.maximum.at(out, idx, y)
    out[np.isinf(out)] = np.nan
    return _fill_empty(out, centers)


def _bins(t, t_new):
    edges = np.linspace(t[0], t[-1], len(t_new) + 1)
    idx = np.clip(np.searchsorted(edges, t, side='right') - 1, 0, len(t_new) - 1)
    centers = 0.5 * (edges[:-1] + edges[1:])
    return idx, centers


def _fill_empty(out, centers):
    empty = np.isnan(out)
    out[empty] = np.interp(centers[empty], centers[~empty], out[~empty])
    return out