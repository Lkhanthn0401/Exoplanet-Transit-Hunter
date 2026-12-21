"""Remove star-spot variability while keeping transits (robust sliding biweight)."""
from __future__ import annotations

import numpy as np


def _biweight(x, c=5.0, iters=5):
    loc = np.median(x)
    for _ in range(iters):
        mad = np.median(np.abs(x - loc)) or 1e-12
        u = (x - loc) / (c * mad)
        w = (1 - u ** 2) ** 2 * (np.abs(u) < 1)
        if w.sum() == 0:
            break
        loc = (w * x).sum() / w.sum()
    return loc


def flatten(t, f, window_d=0.75, mask=None):
    """Divide out a sliding robust trend (time-windowed running median, two passes).

    The window must be about 3x the longest transit so a transit cannot pull
    the trend down (Hippke et al. 2019). `mask` marks points to ignore when
    estimating the trend, e.g. known transits, so the trend bridges them.
    """
    import pandas as pd
    t, f = np.asarray(t, float), np.asarray(f, float)
    f = f / np.nanmedian(f)
    g = pd.Series(np.where(mask, np.nan, f) if mask is not None else f,
                  index=pd.to_datetime(t, unit="D"))
    trend = g.rolling(pd.Timedelta(days=window_d), center=True, min_periods=5).median().to_numpy()
    # second pass ignores points far below the first trend (unknown transits)
    resid = f / trend - 1
    s = 1.4826 * np.nanmedian(np.abs(resid - np.nanmedian(resid)))
    g2 = g.where(~(resid < -3 * s))
    trend = g2.rolling(pd.Timedelta(days=window_d), center=True, min_periods=5).median().to_numpy()
    flat = f / trend
    ok = np.isfinite(flat)
    resid = flat[ok] - 1
    s = 1.4826 * np.median(np.abs(resid - np.median(resid)))
    ok[ok] = resid < 4 * s            # clip upward outliers only (transits are downward)
    return t[ok], flat[ok], trend[ok]
