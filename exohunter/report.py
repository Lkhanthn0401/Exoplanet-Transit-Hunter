"""One-page figure: the flattened light curve, then each candidate folded on its period."""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from .model import transit_flux

BLUE, ORANGE, AQUA, GRAY, INK, INK2 = "#257de0", "#f47230", "#00b894", "#9c9c9c", "#191919", "#666666"
COLORS = [BLUE, ORANGE, AQUA]


def plot_search(res, title="", path="figures/search.png", truth=None):
    t, f, cands = res["t"], res["flux"], res["candidates"]
    n = max(len(cands), 1)
    fig = plt.figure(figsize=(4.2 * n, 6.5))
    gs = fig.add_gridspec(2, n, height_ratios=[1, 1.2], hspace=0.45, wspace=0.3)
    ax = fig.add_subplot(gs[0, :])
    ax.plot(t, (f - 1) * 1e6, ".", ms=1.5, color=GRAY)
    for i, c in enumerate(cands):
        fit = c["fit"]
        ep = np.arange(np.ceil((t.min() - fit["t0"]) / fit["period"]), np.floor((t.max() - fit["t0"]) / fit["period"]) + 1)
        col = COLORS[i % 3] if c["vet"]["verdict"] == "PLANET CANDIDATE" else INK2
        ax.plot(fit["t0"] + ep * fit["period"], np.full(len(ep), ax.get_ylim()[1] * 0.9 if i == 0 else
                (f.max() - 1) * 1e6 * (0.9 - 0.12 * i)), "v", color=col, ms=6)
    ax.set_xlabel("Time (days)"); ax.set_ylabel("Flux change (ppm)")
    ax.set_title(f"{title}: detrended light curve (triangles mark each signal's transits)", loc="left", color=INK, fontsize=10)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)

    for i, c in enumerate(cands):
        fit, v = c["fit"], c["vet"]
        a = fig.add_subplot(gs[1, i])
        ph = ((t - fit["t0"] + 0.5 * fit["period"]) % fit["period"] - 0.5 * fit["period"]) * 24
        w = max(3 * fit["duration_hr"], 6)
        m = np.abs(ph) < w
        a.plot(ph[m], (f[m] - 1) * 1e6, ".", ms=2, color=GRAY)
        # binned points
        bins = np.linspace(-w, w, 41)
        idx = np.digitize(ph[m], bins)
        bx = [ph[m][idx == j].mean() for j in range(1, len(bins)) if (idx == j).sum() > 2]
        by = [(f[m][idx == j].mean() - 1) * 1e6 for j in range(1, len(bins)) if (idx == j).sum() > 2]
        a.plot(bx, by, "o", ms=3.5, color=INK)
        xm = np.linspace(-w, w, 400)
        mod = transit_flux(fit["t0"] + xm / 24, fit["t0"], fit["period"], fit["k"], fit["a_rs"], fit["inc"],
                           exp_time=fit.get("exp_time", 29.4 / 1440))
        col = COLORS[i % 3] if v["verdict"] == "PLANET CANDIDATE" else INK2
        a.plot(xm, (mod - 1) * 1e6, color=col, lw=2)
        a.set_xlabel("Hours from mid-transit"); a.set_ylabel("ppm")
        reason = "" if v["verdict"] == "PLANET CANDIDATE" else f"\nfailed: {', '.join(v['failed'])}"
        a.set_title(f"P = {fit['period']:.3f} d, Rp = {fit['rp_earth']:.2f} Earth\nSNR {fit['snr']:.0f}: "
                    f"{v['verdict'].lower()}{reason}", loc="left", fontsize=9, color=INK)
        for s in ("top", "right"):
            a.spines[s].set_visible(False)
    fig.savefig(path, dpi=140, bbox_inches="tight")
    plt.close(fig)
    return path
