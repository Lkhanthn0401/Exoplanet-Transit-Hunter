"""
Kepler-like synthetic light curves for testing: a real pipeline must cope with
star spots, correlated noise, data gaps and outliers, so all are included.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import R_SUN_EARTH, a_over_rs, inc_from_b, transit_flux

CADENCE_D = 29.4 / 60 / 24


@dataclass
class Planet:
    period: float          # days
    rp_earth: float        # planet radius, Earth radii
    b: float = 0.3         # impact parameter
    t0: float | None = None


def make_lightcurve(planets=(), seed=0, days=90.0, white_ppm=150.0, red_ppm=60.0,
                    spot_ppm=2000.0, rot_period=None, eb=None):
    """Return (time, flux, truth). eb = (period, primary depth, secondary depth) adds an eclipsing binary."""
    rng = np.random.default_rng(seed)
    t = np.arange(0, days, CADENCE_D)
    # two data gaps (spacecraft downlinks / safe modes)
    for g in rng.uniform(5, days - 5, 2):
        t = t[(t < g) | (t > g + rng.uniform(0.5, 1.5))]
    n = len(t)

    # rotational star-spot modulation with evolving amplitude
    prot = rot_period or rng.uniform(8, 25)
    amp = spot_ppm * 1e-6 * (1 + 0.3 * np.sin(2 * np.pi * t / rng.uniform(30, 60) + rng.uniform(0, 6)))
    spots = amp * (np.sin(2 * np.pi * t / prot + rng.uniform(0, 6))
                   + 0.4 * np.sin(4 * np.pi * t / prot + rng.uniform(0, 6)))
    # red (correlated) noise: AR(1) with ~2 h memory
    phi = np.exp(-CADENCE_D / (2 / 24))
    red = np.zeros(n)
    e = rng.normal(0, red_ppm * 1e-6 * np.sqrt(1 - phi ** 2), n)
    for i in range(1, n):
        red[i] = phi * red[i - 1] + e[i]
    flux = 1 + spots + red + rng.normal(0, white_ppm * 1e-6, n)

    truth = []
    for p in planets:
        t0 = p.t0 if p.t0 is not None else rng.uniform(0, p.period)
        k = p.rp_earth / R_SUN_EARTH
        a = a_over_rs(p.period)
        flux *= transit_flux(t, t0, p.period, k, a, inc_from_b(p.b, a))
        truth.append({"period": p.period, "t0": t0, "rp_earth": p.rp_earth, "b": p.b})

    if eb is not None:
        P, d1, d2 = eb
        t0 = rng.uniform(0, P)
        a = a_over_rs(P, m_star=1.8, r_star=1.0)
        k1 = np.sqrt(d1) * 1.15
        flux *= 1 - (1 - transit_flux(t, t0, P, k1, a, 90.0)) * 1.0
        k2 = np.sqrt(d2) * 1.15
        flux *= 1 - (1 - transit_flux(t, t0 + P / 2, P, k2, a, 90.0))
        truth.append({"eb_period": P, "t0": t0, "d1": d1, "d2": d2})

    # cosmic-ray / momentum-dump outliers
    idx = rng.choice(n, size=max(1, n // 800), replace=False)
    flux[idx] += rng.choice([-1, 1], len(idx)) * rng.uniform(5, 15, len(idx)) * white_ppm * 1e-6
    return t, flux, truth
