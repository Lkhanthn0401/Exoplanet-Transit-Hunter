"""Demo on a synthetic three-planet star plus an eclipsing binary (no internet needed)."""
from exohunter.pipeline import search
from exohunter.report import plot_search
from exohunter.synthetic import Planet, make_lightcurve

truth_planets = [Planet(2.8, 1.4), Planet(7.3, 2.6), Planet(16.1, 4.2)]
t, f, truth = make_lightcurve(truth_planets, seed=11)
res = search(t, f, verbose=True)
plot_search(res, "Synthetic star with 3 planets", "figures/demo_three_planets.png")
print("truth:", [(p.period, p.rp_earth) for p in truth_planets])

t, f, _ = make_lightcurve([], seed=3, eb=(4.0, 0.02, 0.004))
res = search(t, f, max_planets=1, verbose=True)
plot_search(res, "Eclipsing binary (should be rejected)", "figures/demo_eclipsing_binary.png")
