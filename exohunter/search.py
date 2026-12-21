"""Box Least Squares period search (Kovacs et al. 2002) with signal detection efficiency."""
from __future__ import annotations

import numpy as np
from astropy.timeseries import BoxLeastSquares

DURATIONS_HR = np.array([1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 6.5, 8.0])


def in_transit(t, period, t0, duration_hr, pad=1.5):
    phase = ((t - t0 + 0.5 * period) % period) - 0.5 * period
    return np.abs(phase) < pad * duration_hr / 24 / 2


def bls_search(t, f, pmin=0.5, pmax=None, min_transits=3):
    span = t.max() - t.min()
    pmax = span / min_transits if pmax is None else pmax
    model = BoxLeastSquares(t, f, dy=np.full_like(f, np.std(f)))
    res = model.autopower(DURATIONS_HR / 24, minimum_period=pmin, maximum_period=pmax,
                          frequency_factor=4.0, objective="likelihood")
    power = np.nan_to_num(res.power)
    # remove the slowly varying noise floor, then signal detection efficiency (SDE)
    win = max(101, len(power) // 40) | 1
    from scipy.ndimage import median_filter
    floor = median_filter(power, size=win, mode="nearest")
    rel = power - floor
    i = int(np.argmax(rel))
    sde = (rel[i] - rel.mean()) / rel.std()
    return {"period": float(res.period[i]), "t0": float(res.transit_time[i]),
            "duration_hr": float(res.duration[i] * 24), "depth": float(res.depth[i]),
            "depth_err": float(res.depth_err[i]), "sde": float(sde),
            "periods": np.asarray(res.period), "power": rel}
