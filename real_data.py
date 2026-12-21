"""
Run the pipeline on REAL NASA data (needs internet).

    python real_data.py "Kepler-10" --mission Kepler --quarters 3 4 5 --rstar 1.07
    python real_data.py "Pi Mensae" --mission TESS --sectors 1 --rstar 1.10

Light curves come from NASA's MAST archive through lightkurve (PDCSAP flux,
already corrected for most spacecraft systematics). Compare what you find with
the NASA Exoplanet Archive: https://exoplanetarchive.ipac.caltech.edu

Good stars to start with (check the archive for the latest values):
    Kepler-10   b: ~0.84 d, a hot rocky super-Earth    (Kepler)
    Kepler-8    b: ~3.52 d, a hot Jupiter              (Kepler)
    Pi Mensae   c: ~6.27 d, a super-Earth              (TESS)
    TOI-270     b, c, d: ~3.4, ~5.7, ~11.4 d           (TESS, M dwarf, use --rstar 0.38 --rho 9)
"""
import argparse

import numpy as np

from exohunter.pipeline import search
from exohunter.report import plot_search


def load(target, mission, quarters=None, sectors=None):
    import lightkurve as lk
    kw = {"mission": mission}
    if mission.lower() == "kepler":
        kw.update(author="Kepler", exptime=1800, quarter=quarters)
    else:
        kw.update(author="SPOC", exptime=120, sector=sectors)
    res = lk.search_lightcurve(target, **kw)
    if len(res) == 0:
        raise SystemExit(f"No light curves found for {target}")
    lc = res.download_all(flux_column="pdcsap_flux").stitch().remove_nans()
    t = np.asarray(lc.time.value, float)
    f = np.asarray(lc.flux.value, float)
    return t, f / np.nanmedian(f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("target")
    ap.add_argument("--mission", default="Kepler")
    ap.add_argument("--quarters", type=int, nargs="*")
    ap.add_argument("--sectors", type=int, nargs="*")
    ap.add_argument("--rstar", type=float, default=1.0, help="stellar radius (solar radii)")
    ap.add_argument("--rho", type=float, default=1.41, help="stellar density (g/cm3), 1.41 = Sun")
    ap.add_argument("--max-planets", type=int, default=3)
    a = ap.parse_args()
    t, f = load(a.target, a.mission, a.quarters, a.sectors)
    print(f"{len(t)} points over {t.max() - t.min():.1f} days")
    res = search(t, f, max_planets=a.max_planets, r_star=a.rstar, rho_star=a.rho, verbose=True)
    out = f"figures/{a.target.replace(' ', '_')}.png"
    plot_search(res, title=a.target, path=out)
    print("figure:", out)
