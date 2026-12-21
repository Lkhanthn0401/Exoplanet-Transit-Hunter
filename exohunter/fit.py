"""Fit the physical transit model to a BLS detection."""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .model import R_SUN_EARTH, a_over_rs, duration_hr, transit_flux
from .search import in_transit


def red_noise(t, f, mask_in, dur_hr):
    """Scatter of the flux averaged over one transit duration, out of transit (Pont et al. 2006)."""
    tt, ff = t[~mask_in], f[~mask_in]
    if len(tt) < 20:
        return float(np.std(f))
    w = dur_hr / 24
    edges = np.arange(tt.min(), tt.max() + w, w)
    idx = np.digitize(tt, edges)
    means = np.array([ff[idx == i].mean() for i in np.unique(idx) if (idx == i).sum() >= 3])
    return float(np.std(means)) if len(means) > 5 else float(np.std(ff))


def fit_transit(t, f, det, r_star=1.0, exp_time=None):
    exp_time = float(np.median(np.diff(t))) if exp_time is None else exp_time
    P0, t00, d0 = det["period"], det["t0"], det["duration_hr"]
    near = in_transit(t, P0, t00, d0, pad=4.0)
    tt, ff = t[near], f[near]
    k0 = np.sqrt(max(det["depth"], 1e-6))
    a0 = max(a_over_rs(P0) , 1.5 * (1 + k0))

    def model(x):
        t0, P, k, a, b = x
        inc = np.degrees(np.arccos(np.clip(b / a, 0, 1)))
        return transit_flux(tt, t0, P, k, a, inc, exp_time=exp_time)

    x0 = [t00, P0, k0, a0, 0.3]
    lo = [t00 - d0 / 24, P0 * 0.995, 1e-3, 1.5, 0.0]
    hi = [t00 + d0 / 24, P0 * 1.005, 0.5, 300.0, 1.2]
    r = least_squares(lambda x: model(x) - ff, x0, bounds=(lo, hi), x_scale=[0.01, 1e-3, 0.01, 1.0, 0.1])
    t0, P, k, a, b = r.x
    dur = duration_hr(P, k, a, b) if b < 1 + k else d0
    dur = float(min(dur, P * 24 * 0.2))           # guard against degenerate fits
    m_in = in_transit(t, P, t0, max(dur, 0.5), pad=1.0)
    depth = float(1 - transit_flux(np.array([t0]), t0, P, k, a, np.degrees(np.arccos(min(b / a, 1))), exp_time=exp_time)[0])
    sig = red_noise(t, f, in_transit(t, P, t0, max(dur, 0.5), pad=1.5), max(dur, 0.5))
    epochs = np.unique(np.round((t[m_in] - t0) / P))
    snr = depth / sig * np.sqrt(len(epochs)) if sig > 0 else 0.0
    return {"t0": float(t0), "period": float(P), "k": float(k), "a_rs": float(a), "b": float(b),
            "inc": float(np.degrees(np.arccos(np.clip(b / a, 0, 1)))),
            "rp_earth": float(k * R_SUN_EARTH * r_star), "depth_ppm": depth * 1e6,
            "duration_hr": float(dur), "snr": float(snr), "n_transits": int(len(epochs)),
            "noise_ppm": sig * 1e6, "exp_time": exp_time}
