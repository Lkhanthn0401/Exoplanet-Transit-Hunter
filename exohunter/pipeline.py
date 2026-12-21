"""End to end: detrend -> BLS search -> transit fit -> vet, repeated to find several planets."""
from __future__ import annotations

import numpy as np

from .detrend import flatten
from .fit import fit_transit
from .search import bls_search, in_transit
from .vet import RHO_SUN, vet


def search(t, f, max_planets=3, r_star=1.0, rho_star=RHO_SUN, sde_min=6.0, window_d=0.75, verbose=False):
    t, f = np.asarray(t, float), np.asarray(f, float)
    o = np.argsort(t)
    t, f = t[o], f[o]
    mask = np.zeros_like(t, bool)
    found = []
    for _ in range(max_planets + 1):              # +1 lets an eclipsing binary's second signal be absorbed
        tt, ff, _ = flatten(t, f, window_d, mask=mask)
        keep = ~np.isin(tt, t[mask])
        det = bls_search(tt[keep], ff[keep])
        if det["sde"] < sde_min:
            break
        # re-detrend with this signal's transits masked, so the trend bridges them
        # instead of being pulled down by them (keeps depths and odd/even honest)
        m_c = in_transit(t, det["period"], det["t0"], min(det["duration_hr"], det["period"] * 24 * 0.1), pad=1.5)
        tt, ff, _ = flatten(t, f, window_d, mask=mask | m_c)
        keep = ~np.isin(tt, t[mask])
        if keep.sum() < 200:
            break
        fit = fit_transit(tt[keep], ff[keep], det, r_star)
        v = vet(tt[keep], ff[keep], fit, rho_star)
        cand = {"bls": {k: det[k] for k in ("period", "t0", "duration_hr", "depth", "sde")}, "fit": fit, "vet": v}
        if verbose:
            print(f"P={fit['period']:.4f} d  Rp={fit['rp_earth']:.2f} Re  SNR={fit['snr']:.1f}  "
                  f"SDE={det['sde']:.1f}  -> {v['verdict']} {v['failed']}")
        if v["verdict"] == "NOT SIGNIFICANT":
            break
        # an echo (same period or a simple multiple) of a stronger signal already found is a
        # leftover of that signal, not a new object: hide it and keep searching
        echo = any(abs(fit["period"] / o["fit"]["period"] - x) < 0.01 * x
                   for o in found for x in (1.0, 2.0, 0.5, 3.0, 1 / 3) if o["fit"]["snr"] >= fit["snr"])
        if not echo:
            found.append(cand)
        mask |= in_transit(t, fit["period"], fit["t0"], max(fit["duration_hr"], 1.0), pad=1.5)
        mask |= in_transit(t, fit["period"], fit["t0"] + fit["period"] / 2, max(fit["duration_hr"], 1.0), pad=1.5) \
            if not v["secondary_ok"] else False
        if len([c for c in found if c["vet"]["verdict"] == "PLANET CANDIDATE"]) >= max_planets:
            break

    # re-vet every signal with the OTHER signals' transits left out of its baseline and
    # secondary-eclipse window, so one planet cannot look like another's secondary eclipse
    if len(found) > 1:
        tt, ff, _ = flatten(t, f, window_d, mask=mask)
        for c in found:
            other = np.zeros_like(tt, bool)
            for o in found:
                strong = o["vet"]["verdict"] == "PLANET CANDIDATE" or not (o["vet"]["odd_even_ok"] and o["vet"]["secondary_ok"])
                if o is not c and strong:
                    fo = o["fit"]
                    other |= in_transit(tt, fo["period"], fo["t0"], max(fo["duration_hr"], 1.0), pad=1.5)
            c["vet"] = vet(tt, ff, c["fit"], rho_star, other=other)

    # a signal at a simple ratio of an eclipsing binary's period is a leftover of that binary
    eb_periods = [c["fit"]["period"] for c in found if c["vet"]["verdict"] == "FALSE POSITIVE"
                  and not (c["vet"]["odd_even_ok"] and c["vet"]["secondary_ok"])]
    for c in found:
        if c["vet"]["verdict"] != "PLANET CANDIDATE":
            continue
        for pe in eb_periods:
            r = c["fit"]["period"] / pe
            if any(abs(r - x) < 0.01 * x for x in (0.5, 1.0, 2.0, 1 / 3, 3.0)):
                c["vet"]["verdict"] = "FALSE POSITIVE"
                c["vet"]["failed"].append("eb_alias")
    tt, ff, _ = flatten(t, f, window_d, mask=mask)
    return {"t": tt, "flux": ff, "candidates": found}


def recovered(cands, period, tol=0.01):
    """The planet candidate matching a true period (also accepts the fitted period exactly), else None."""
    for c in cands:
        if c["vet"]["verdict"] == "PLANET CANDIDATE" and abs(c["fit"]["period"] / period - 1) < tol:
            return c
    return None
