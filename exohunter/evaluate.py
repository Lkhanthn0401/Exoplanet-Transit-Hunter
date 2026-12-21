"""
Injection-recovery and false-positive tests.

* Injection-recovery: planets of known size and period are injected into
  synthetic Kepler-like light curves (90 days, spots, red noise, gaps,
  outliers). A planet counts as found only if a PLANET CANDIDATE is reported
  within 1% of its true period.
* False positives: stars with NO planet, and eclipsing binaries, must not
  produce a PLANET CANDIDATE.

Results are written line by line to results/*.jsonl so an interrupted run resumes.
"""
from __future__ import annotations

import itertools
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from .pipeline import recovered, search
from .synthetic import Planet, make_lightcurve

PERIODS = [1.5, 4.0, 10.0, 20.0]
RADII = [0.8, 1.2, 1.6, 2.0, 3.0]
SEEDS = range(3)
N_FP = 12
FP_SEEDS = range(200, 200 + N_FP)    # fresh stars, not used while developing the vetting rules


def _inj(case):
    P, rp, s = case
    t, f, _ = make_lightcurve([Planet(P, rp, b=0.3)], seed=1000 + 97 * s + int(P * 10) + int(rp * 100))
    c = recovered(search(t, f, max_planets=2)["candidates"], P)
    return {"period": P, "rp_true": rp, "seed": s, "recovered": c is not None,
            "rp_fit": c["fit"]["rp_earth"] if c else None, "snr": c["fit"]["snr"] if c else None}


def _fp(case):
    kind, s = case
    rng = np.random.default_rng(500 + s)
    if kind == "eclipsing binary":
        P = rng.uniform(1, 12)
        d1 = rng.uniform(0.005, 0.03)
        d2 = d1 * (rng.uniform(0.85, 1.0) if s % 2 == 0 else rng.uniform(0.1, 0.4))
        t, f, _ = make_lightcurve([], seed=7000 + s, eb=(P, d1, d2))
    else:
        t, f, _ = make_lightcurve([], seed=9000 + s)
    cands = search(t, f, max_planets=2)["candidates"]
    planets = [c for c in cands if c["vet"]["verdict"] == "PLANET CANDIDATE"]
    return {"type": kind, "seed": s, "flagged": len(planets) > 0,
            "verdicts": [(round(c["fit"]["period"], 3), c["vet"]["verdict"], c["vet"]["failed"]) for c in cands]}


def _run(fn, cases, path, key):
    done = set()
    if os.path.exists(path):
        done = {tuple(json.loads(l)[k] for k in key) for l in open(path)}
    todo = [c for c in cases if tuple(c) not in done]
    with ProcessPoolExecutor(max_workers=os.cpu_count() or 2) as ex, open(path, "a") as fh:
        for r in ex.map(fn, todo):
            fh.write(json.dumps(r) + "\n"); fh.flush()
            print(r, flush=True)


if __name__ == "__main__":
    os.makedirs("results", exist_ok=True)
    _run(_inj, list(itertools.product(PERIODS, RADII, SEEDS)), "results/injection.jsonl", ("period", "rp_true", "seed"))
    _run(_fp, [(k, s) for k in ("no planet", "eclipsing binary") for s in FP_SEEDS],
         "results/false_positives.jsonl", ("type", "seed"))
    print("DONE", flush=True)
