"""Physical transit model (Mandel & Agol 2002, quadratic limb darkening, via batman)."""
from __future__ import annotations

import batman
import numpy as np

R_SUN_EARTH = 109.1          # solar radius in Earth radii
U_DEFAULT = (0.40, 0.26)     # quadratic limb darkening, Sun-like star in the Kepler band
KEPLER_EXP_D = 29.4 / 60 / 24


def a_over_rs(period_d, m_star=1.0, r_star=1.0):
    """Kepler's third law: semi-major axis in stellar radii."""
    return 215.03 * (m_star * (period_d / 365.25) ** 2) ** (1 / 3) / r_star


def inc_from_b(b, a_rs):
    return float(np.degrees(np.arccos(np.clip(b / a_rs, 0, 1))))


def duration_hr(period_d, k, a_rs, b):
    """Total transit duration T14 (Seager & Mallen-Ornelas 2003)."""
    arg = np.sqrt(max((1 + k) ** 2 - b ** 2, 0)) / (a_rs * np.sqrt(max(1 - (b / a_rs) ** 2, 1e-12)))
    return period_d / np.pi * np.arcsin(min(arg, 1.0)) * 24


def stellar_density(period_d, a_rs):
    """Mean stellar density (g/cm^3) implied by the transit shape (Seager & Mallen-Ornelas 2003)."""
    G = 6.674e-8
    P = period_d * 86400
    return 3 * np.pi * a_rs ** 3 / (G * P ** 2)


def transit_flux(t, t0, period, k, a_rs, inc, u=U_DEFAULT, exp_time=KEPLER_EXP_D):
    """Relative flux of a star with one transiting planet (circular orbit)."""
    p = batman.TransitParams()
    p.t0, p.per, p.rp, p.a, p.inc = t0, period, k, a_rs, inc
    p.ecc, p.w, p.u, p.limb_dark = 0.0, 90.0, list(u), "quadratic"
    m = batman.TransitModel(p, np.asarray(t, float), supersample_factor=5, exp_time=exp_time)
    return m.light_curve(p)
