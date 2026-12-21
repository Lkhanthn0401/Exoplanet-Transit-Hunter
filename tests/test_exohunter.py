import numpy as np
import pytest

from exohunter.model import R_SUN_EARTH, a_over_rs, duration_hr, stellar_density, transit_flux
from exohunter.pipeline import recovered, search
from exohunter.synthetic import Planet, make_lightcurve


def test_uniform_disk_depth_is_radius_ratio_squared():
    f = transit_flux(np.array([0.0]), 0.0, 10.0, 0.1, 20.0, 90.0, u=(0, 0), exp_time=1e-4)
    assert 1 - f[0] == pytest.approx(0.01, rel=1e-3)


def test_kepler_third_law_earth_orbit():
    assert a_over_rs(365.25) == pytest.approx(215.0, rel=0.01)


def test_earth_transit_lasts_about_13_hours():
    assert duration_hr(365.25, 1 / R_SUN_EARTH, a_over_rs(365.25), 0.0) == pytest.approx(13.0, abs=0.3)


def test_density_from_transit_shape_recovers_the_sun():
    assert stellar_density(10.0, a_over_rs(10.0)) == pytest.approx(1.41, rel=0.02)


@pytest.fixture(scope="module")
def two_planets():
    t, f, _ = make_lightcurve([Planet(3.52, 11.0), Planet(9.7, 2.5)], seed=1)
    return search(t, f)


def test_finds_hot_jupiter_and_super_earth(two_planets):
    for P in (3.52, 9.7):
        assert recovered(two_planets["candidates"], P) is not None


def test_measures_planet_size(two_planets):
    assert recovered(two_planets["candidates"], 3.52)["fit"]["rp_earth"] == pytest.approx(11.0, rel=0.08)
    assert recovered(two_planets["candidates"], 9.7)["fit"]["rp_earth"] == pytest.approx(2.5, rel=0.15)


def test_rejects_eclipsing_binary_with_secondary():
    t, f, _ = make_lightcurve([], seed=3, eb=(4.0, 0.02, 0.004))
    c = search(t, f, max_planets=1)["candidates"]
    assert c and all(x["vet"]["verdict"] != "PLANET CANDIDATE" for x in c)


def test_rejects_eclipsing_binary_with_unequal_eclipses():
    t, f, _ = make_lightcurve([], seed=4, eb=(6.0, 0.03, 0.012))
    c = search(t, f, max_planets=1)["candidates"]
    assert all(x["vet"]["verdict"] != "PLANET CANDIDATE" for x in c)


def test_quiet_star_gives_no_planet():
    t, f, _ = make_lightcurve([], seed=2)
    c = search(t, f, max_planets=1)["candidates"]
    assert all(x["vet"]["verdict"] != "PLANET CANDIDATE" for x in c)


def test_spotted_star_does_not_hide_planet():
    # default synthetic star already has ~0.2% spot modulation, 8-25 day rotation
    t, f, _ = make_lightcurve([Planet(5.0, 3.0)], seed=6)
    assert recovered(search(t, f, max_planets=1)["candidates"], 5.0) is not None
