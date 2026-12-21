"""
Vetting: is a periodic dip a planet, or something pretending to be one?
Tests follow the Kepler Robovetter (Thompson et al. 2018) in simplified form.

| Test                 | Catches                                                     |
|----------------------|-------------------------------------------------------------|
| SNR >= 7.1           | noise (the Kepler mission threshold)                        |
| >= 3 transits        | one-off events                                              |
| odd-even depths      | eclipsing binary at twice the period (unequal eclipses)     |
| secondary eclipse    | eclipsing binary (a planet's secondary is far too faint)    |
| radius < 22 Earth    | an object too big to be a planet: a small star              |
| event consistency    | a single glitch or flare dominating the signal              |
| stellar density      | transit too short or long for its period around this star   |
"""
from __future__ import annotations

import numpy as np

from .model import stellar_density, transit_flux
from .search import in_transit

RHO_SUN = 1.41


def _scaled_depth(shape, dip, m):
    w = (shape[m] ** 2).sum()
    return ((shape[m] * dip[m]).sum() / w) if w > 0 else np.nan


def vet(t, f, fit, rho_star=RHO_SUN, snr_min=7.1, other=None):
    """`other` marks points inside OTHER signals' transits: they are left out of the
    in-transit, baseline and secondary windows so another planet cannot distort the tests."""
    other = np.zeros_like(t, bool) if other is None else other
    P, t0, dur = fit["period"], fit["t0"], max(fit["duration_hr"], 0.5)
    m_in = in_transit(t, P, t0, dur, pad=1.0) & ~other
    m_out = ~in_transit(t, P, t0, dur, pad=2.0) & ~other
    sig_dur = fit["noise_ppm"] * 1e-6          # noise of one transit-length average, includes red noise
    shape = 1 - transit_flux(t, t0, P, fit["k"], fit["a_rs"], fit["inc"], exp_time=fit.get("exp_time", 29.4 / 1440))
    shape = shape / max(shape.max(), 1e-12)                       # unit-depth template
    dip = 1 - f
    epoch = np.round((t - t0) / P).astype(int)
    out = {"snr": fit["snr"], "snr_ok": fit["snr"] >= snr_min,
           "n_transits": fit["n_transits"], "transits_ok": fit["n_transits"] >= 3}

    base = float(np.median(dip[m_out]))
    # odd vs even depth (each transit's error = noise of one transit-length average)
    n_ev = lambda m: max(len(np.unique(epoch[m])), 1)
    mo, me = m_in & (epoch % 2 == 1), m_in & (epoch % 2 == 0)
    d_odd, d_even = _scaled_depth(shape, dip - base, mo), _scaled_depth(shape, dip - base, me)
    if np.isfinite(d_odd) and np.isfinite(d_even) and mo.any() and me.any():
        out["odd_even_sigma"] = float(abs(d_odd - d_even) / (sig_dur * np.sqrt(1 / n_ev(mo) + 1 / n_ev(me))))
    else:
        out["odd_even_sigma"] = 0.0
    out["odd_even_ok"] = out["odd_even_sigma"] < 3.0

    # secondary eclipse at phase 0.5, same duration
    m_sec = in_transit(t, P, t0 + P / 2, dur, pad=1.0) & ~other
    if m_sec.sum() > 3:
        d_sec = float(np.mean(dip[m_sec]) - base)
        out["secondary_ppm"], out["secondary_sigma"] = d_sec * 1e6, d_sec / (sig_dur / np.sqrt(n_ev(m_sec)))
    else:
        out["secondary_ppm"], out["secondary_sigma"] = 0.0, 0.0
    out["secondary_ok"] = out["secondary_sigma"] < 3.0

    out["size_ok"] = fit["rp_earth"] < 22.0

    # no single event may dominate
    ev = []
    for e in np.unique(epoch[m_in]):
        m = m_in & (epoch == e)
        d = _scaled_depth(shape, dip - base, m)
        if np.isfinite(d):
            ev.append(d / sig_dur)
    ev = np.array(ev) if ev else np.array([0.0])
    pos = np.clip(ev, 0, None)
    out["max_event_share"] = float((pos ** 2).max() / max((pos ** 2).sum(), 1e-12))
    out["consistency_ok"] = out["max_event_share"] < 0.6

    # transit shape vs star: only meaningful for strong, non-grazing transits
    out["density_ratio"] = float(stellar_density(P, fit["a_rs"]) / rho_star)
    # a transit far too short for its period cannot orbit this star (typical of eclipsing-binary leftovers);
    # grazing transits (b > 0.7) are exempt because they are naturally short
    out["density_ok"] = bool(0.1 < out["density_ratio"] < 10 or fit["b"] > 0.7)

    keys = ["snr_ok", "transits_ok", "odd_even_ok", "secondary_ok", "size_ok", "consistency_ok", "density_ok"]
    failed = [k[:-3] for k in keys if not out[k]]
    out["failed"] = failed
    if not out["snr_ok"] or not out["transits_ok"]:
        out["verdict"] = "NOT SIGNIFICANT"
    elif failed:
        out["verdict"] = "FALSE POSITIVE"
    else:
        out["verdict"] = "PLANET CANDIDATE"
    return out
