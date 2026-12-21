# Exoplanet Transit Hunter

A planet-finding pipeline for NASA **Kepler** and **TESS** light curves. It cleans the star's brightness record, searches for repeating dips, fits a physical transit model to measure the planet's size and orbit, and then **vets** each signal to reject impostors such as eclipsing binary stars. These are the same steps NASA's Kepler pipeline uses, in simplified form.

![Three-planet demo](figures/demo_three_planets.png)

## Understand it in 5 minutes

**The transit method.** When a planet passes in front of its star, the star dims very slightly. An Earth-sized planet crossing a Sun-like star blocks about **84 parts per million** (0.0084%) of its light. The dip repeats every orbit, so its period gives the orbit and its depth gives the planet's size: depth ≈ (planet radius / star radius)².

**The pipeline, step by step:**
1. **Detrend:** stars flicker and spots rotate in and out of view, causing changes thousands of ppm larger than a small planet's dip. A sliding robust median, about 3 times longer than a transit, removes this variability but leaves the short dips alone.
2. **Search:** a **Box Least Squares** periodogram (Kovács et al. 2002) tries hundreds of thousands of periods and durations and picks the strongest repeating box-shaped dip.
3. **Fit:** a physical transit model (Mandel & Agol 2002, with limb darkening, via `batman`) is fitted to measure the planet radius, orbital distance and impact parameter.
4. **Vet:** most strong signals are not planets. Seven tests, modelled on the Kepler Robovetter (Thompson et al. 2018), reject impostors:

| Test | Catches |
|---|---|
| SNR ≥ 7.1 (red-noise aware) | noise (7.1 is the Kepler mission threshold) |
| ≥ 3 transits | one-off events |
| Odd vs even depth | an eclipsing binary at twice the period, whose two eclipses differ |
| Secondary eclipse | an eclipsing binary, since a planet's secondary eclipse is far too faint to see here |
| Radius < 22 Earth | an object too big to be a planet |
| Event consistency | one glitch dominating the signal |
| Stellar density | a dip too short or too long for its orbit around this star |

5. **Repeat:** mask the transits found so far, re-detrend and search again, to find more planets in the same system. Echoes of a signal already found are ignored, and every signal is re-vetted with the other planets' transits left out, so one planet can't make another look like an eclipsing binary.

## Results

**Injection-recovery test.** Planets of known size and period were added to synthetic Kepler-like stars: 90 days of data, 150 ppm noise per 30-minute point, correlated noise, star spots, data gaps and outliers. A planet counts as found only if it is reported as a planet candidate within 1% of its true period.

![Injection recovery](figures/injection_recovery.png)

- **96%** of planets 1.6× Earth's size or bigger with periods up to 10 days were found (26 of 27).
- **81%** of planets 1.6× Earth or bigger were found across all periods tested (29 of 36). Long periods are harder because 90 days holds only 4 transits, and a data gap can leave fewer than the 3 required.
- Planet sizes were measured to within a median of **1.9%** (32 recovered planets).
- Earth-sized planets (0.8×) were **not** detectable at this noise level. That's expected: Kepler needed about 4 years of data to find them.

**False-positive test.** This was run on 24 new stars that weren't used while developing the vetting rules: 12 with no planet and 12 eclipsing binaries.

| Star type | Wrongly reported as a planet |
|---|---|
| No planet | 1 of 12 |
| Eclipsing binary | 1 of 12 (the binary itself was always rejected; a leftover long-period signal was not) |

Both mistakes are **long-period signals (18–24 days) with only 3–4 transits**, which is where noise most easily looks like a planet. The real Kepler pipeline had the same weakness, so a human or extra tests always review long-period candidates. These numbers are reported as they came out, with no re-tuning on the test stars.

## Interactive app

```bash
streamlit run app.py
```

A space-themed dashboard. Build a star system (or choose a preset: hot Jupiter, three-planet system, eclipsing-binary impostor, quiet star), or download a real Kepler/TESS star, then press **🚀 Hunt for planets**. The tabs show:

- **🪐 Discoveries:** each signal's size class, orbit, distance, temperature and its 7 vetting checks (✅/❌)
- **🎬 Transit animation:** the planet crossing its star next to the dip it makes in the light curve
- **📈 Light curve:** raw vs cleaned data, the period search, and the stacked transits
- **🌌 System view:** a top-down map of the planetary system

## Run it on real NASA data

This part needs internet, so run it on your own computer:

```bash
python real_data.py "Kepler-10" --mission Kepler --quarters 3 4 5 --rstar 1.07
python real_data.py "Pi Mensae" --mission TESS --sectors 1 --rstar 1.10
```

Light curves are downloaded from NASA's MAST archive with `lightkurve`. Compare what you find with the [NASA Exoplanet Archive](https://exoplanetarchive.ipac.caltech.edu). Good first targets are Kepler-10 b (about 0.84 d), Kepler-8 b (about 3.5 d) and Pi Mensae c (about 6.3 d). **Not yet validated on real data:** the development workspace had no internet access, so this is the first thing to do.

## Tests

```
python -m pytest -v      →  10 passed
```

The tests check the physics (depth = radius ratio², Kepler's third law, Earth's 13-hour transit, the Sun's density recovered from the transit shape) and the pipeline: it finds a hot Jupiter and a super-Earth together and measures their sizes, rejects two kinds of eclipsing binary, reports nothing on a quiet star, and finds a planet on a spotted star.

## How to run

```bash
pip install -r requirements.txt
python -m pytest -v
streamlit run app.py              # interactive app
python demo.py                    # synthetic 3-planet star + eclipsing binary → figures/
python -m exohunter.evaluate      # injection-recovery + false-positive tests (about 20 min)
python real_data.py "Kepler-10" --mission Kepler --quarters 3 4 5
```

## Project structure

```
├── app.py                    interactive Streamlit app
├── real_data.py              run on real Kepler / TESS data (internet)
├── demo.py
├── exohunter/
│   ├── model.py              Mandel-Agol transit model, Kepler's law, transit duration, stellar density
│   ├── synthetic.py          Kepler-like light curves: spots, red noise, gaps, outliers, eclipsing binaries
│   ├── detrend.py            sliding robust median with transit masking
│   ├── search.py             Box Least Squares periodogram
│   ├── fit.py                transit fit + red-noise SNR
│   ├── vet.py                7 Robovetter-style tests
│   ├── pipeline.py           detrend → search → fit → vet, repeated for multi-planet systems
│   ├── report.py             figures
│   └── evaluate.py           injection-recovery and false-positive tests
├── results/                  CSV results (results/dev = development runs)
└── tests/
```

## Limitations

- Tested on synthetic data only. Real data has spacecraft systematics that PDCSAP flux mostly, but not fully, removes.
- Very active, fast-rotating stars (over about 0.4% spot amplitude, rotation under 5 days) leave detrending residuals that can trigger the odd/even test on real planets. A Gaussian-process detrender would help here.
- Circular orbits only. The host star is assumed Sun-like unless you give `--rstar` and `--rho`.
- Validated planets need follow-up observations (spectroscopy, imaging) that no light-curve pipeline can replace.

## Design decisions

- **Vetting, not just SNR.** Eclipsing binaries make deep, clean, periodic dips, often stronger than any planet's, so a strong signal alone proves nothing. Seven vetting tests separate planets from stars.
- **Detrending window ≈ 3× the transit duration.** Too short and the filter eats the transit; too long and star-spot variability leaks through.
- **Mask transits, then re-detrend.** Otherwise the trend is pulled down inside each transit and the planet looks smaller. Masking cut the median size error to about 2%.
- **Red-noise-aware SNR.** Correlated noise (granulation, instrument drift) doesn't average down like white noise, so the SNR uses scatter measured over a transit-length window.
<<<<<<< HEAD
- **Multi-planet re-vetting.** In a multi-planet system, one planet's transit can land where another planet's secondary eclipse would be. Each signal is therefore re-checked with the other planets' transits removed.
=======
>>>>>>> 8f84f98b83307f5ffaa14536e01b1382c329e631

## Author

Lakshmi Khanthn, Mechanical Engineering, Universiti Teknologi PETRONAS

## License

MIT
