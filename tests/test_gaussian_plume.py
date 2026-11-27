"""
Physics correctness tests for simulators/gaussian_plume.py.

These check that the implementation actually obeys the physics it claims
to (mass conservation, correct plume geometry, correct response to wind
and stability), not just that it runs without raising an exception.
"""
import numpy as np
import pytest
from scipy import integrate

from simulators.gaussian_plume import (
    MIN_DISPERSION_DISTANCE_KM,
    PG_PARAMS,
    SIGMA_V_MS,
    MetConditions,
    Source,
    WIND_FLOOR_MS,
    _effective_wind_and_meander_weight,
    get_stability_class,
    plume_concentration,
    plume_concentration_lowwind,
    sigma_y_z,
    simulate_concentration_field_grid,
    simulate_concentration_field_grid_lowwind,
)


def mass_flux(source, met, x_downwind, z_top=None):
    """Numerically integrate concentration over the full downwind cross
    section (all crosswind y, ground to z_top) and multiply by wind speed.
    Integration bounds scale with sigma_y/sigma_z so the plume's tails are
    actually captured at every distance, not just close to the source. The
    default z_top is anchored at the source height, not just at zero: for
    an elevated source with a narrow sigma_z (e.g. close range, very stable
    atmosphere), almost all the plume mass sits in a thin band around the
    source height, not near the ground, and a bound measured only from
    ground level can miss it entirely."""
    sy, sz = sigma_y_z(x_downwind / 1000, met.stability_class)
    y_bound = 8 * sy
    if z_top is None:
        z_top = source.height + 8 * sz

    def integrand(z, y):
        return plume_concentration(x_downwind, y, z, source, met)

    flux, _ = integrate.dblquad(integrand, -y_bound, y_bound, 0, z_top, epsabs=1, epsrel=1e-5)
    return flux * met.wind_speed


@pytest.mark.parametrize("stability", ["A", "D", "F"])
@pytest.mark.parametrize("x_downwind", [50, 500, 5000])
def test_mass_conservation_unlidded(stability, x_downwind):
    """With no mixing-height lid in effect, integrating concentration over
    the whole downwind cross-section and multiplying by wind speed must
    recover the source emission rate Q. Nothing in this model removes
    mass, so this has to hold exactly (within numerical integration
    tolerance) for the front-of-equation normalisation to be correct."""
    Q = 1e7
    source = Source(x=0, y=0, emission_rate=Q, height=5.0)
    met = MetConditions(wind_speed=3.0, wind_direction=270, stability_class=stability,
                         mixing_height=100_000)  # effectively "no lid"
    flux = mass_flux(source, met, x_downwind)
    assert flux == pytest.approx(Q, rel=0.01)


@pytest.mark.parametrize("x_downwind", [3000, 8000])
def test_mass_conservation_lidded(x_downwind):
    """Once sigma_z grows past the mixing-height lid threshold, the model
    switches to a vertically-uniform formula. Mass should still be
    conserved, now confined between the ground and the mixing height."""
    Q = 1e7
    mixing_height = 300.0
    source = Source(x=0, y=0, emission_rate=Q, height=2.0)
    met = MetConditions(wind_speed=3.0, wind_direction=270, stability_class="A",
                         mixing_height=mixing_height)
    sy, sz = sigma_y_z(x_downwind / 1000, "A")
    assert sz > 0.47 * mixing_height, "test setup should actually be in the lidded regime"
    flux = mass_flux(source, met, x_downwind, z_top=mixing_height)
    assert flux == pytest.approx(Q, rel=0.01)


@pytest.mark.parametrize("stability", list(PG_PARAMS))
def test_dispersion_coefficients_grow_with_distance(stability):
    xs = [0.05, 0.5, 5, 20]
    sigmas_y = [sigma_y_z(x, stability)[0] for x in xs]
    sigmas_z = [sigma_y_z(x, stability)[1] for x in xs]
    assert all(a < b for a, b in zip(sigmas_y, sigmas_y[1:]))
    assert all(a < b for a, b in zip(sigmas_z, sigmas_z[1:]))


@pytest.mark.parametrize("x_km", [0.5, 5])
def test_stability_ordering(x_km):
    """A (most turbulent) should disperse fastest, so it must produce the
    widest plume; F (most stable) the narrowest, at the same distance."""
    order = ["A", "B", "C", "D", "E", "F"]
    sigmas_y = [sigma_y_z(x_km, s)[0] for s in order]
    sigmas_z = [sigma_y_z(x_km, s)[1] for s in order]
    assert all(a > b for a, b in zip(sigmas_y, sigmas_y[1:]))
    assert all(a > b for a, b in zip(sigmas_z, sigmas_z[1:]))


def test_zero_concentration_upwind():
    source = Source(x=0, y=0, emission_rate=1e7, height=5.0)
    met = MetConditions(wind_speed=3.0, wind_direction=270, stability_class="D", mixing_height=800)
    assert plume_concentration(-100, 0, 2, source, met) == 0.0


def test_plume_peaks_on_centreline_and_is_symmetric():
    source = Source(x=0, y=0, emission_rate=1e7, height=5.0)
    met = MetConditions(wind_speed=3.0, wind_direction=270, stability_class="D", mixing_height=800)
    c_centre = plume_concentration(500, 0, 5, source, met)
    c_left = plume_concentration(500, 50, 5, source, met)
    c_right = plume_concentration(500, -50, 5, source, met)
    assert c_centre > c_left
    assert c_centre > c_right
    assert c_left == pytest.approx(c_right, rel=1e-9)


def test_concentration_decays_with_distance():
    source = Source(x=0, y=0, emission_rate=1e7, height=5.0)
    met = MetConditions(wind_speed=3.0, wind_direction=270, stability_class="D", mixing_height=800)
    c_near = plume_concentration(200, 0, 5, source, met)
    c_far = plume_concentration(3000, 0, 5, source, met)
    assert c_near > c_far


@pytest.mark.parametrize(
    "wind_direction,downwind_point,crosswind_point",
    [
        (270, (300, 0), (0, 300)),      # wind from west -> travels east
        (0, (0, -300), (300, 0)),       # wind from north -> travels south
        (225, (300, 300), (-300, 300)),  # wind from southwest -> travels northeast
    ],
)
def test_wind_direction_rotates_plume_correctly(wind_direction, downwind_point, crosswind_point):
    source = Source(x=0, y=0, emission_rate=1e7, height=2.0)
    met = MetConditions(wind_speed=3.0, wind_direction=wind_direction, stability_class="D", mixing_height=800)
    assert plume_concentration(*downwind_point, 2, source, met) > 0
    assert plume_concentration(*crosswind_point, 2, source, met) == 0


def test_faster_wind_dilutes_concentration():
    source = Source(x=0, y=0, emission_rate=1e7, height=2.0)
    met_slow = MetConditions(wind_speed=1.0, wind_direction=270, stability_class="D", mixing_height=800)
    met_fast = MetConditions(wind_speed=8.0, wind_direction=270, stability_class="D", mixing_height=800)
    c_slow = plume_concentration(500, 0, 2, source, met_slow)
    c_fast = plume_concentration(500, 0, 2, source, met_fast)
    assert c_fast < c_slow


@pytest.mark.parametrize("stability", ["A", "D", "F"])
@pytest.mark.parametrize("n_sources", [1, 2])
@pytest.mark.parametrize("mixing_height", [800.0, 150.0])  # 150 forces the well-mixed branch to trigger
def test_vectorized_grid_matches_scalar_pointwise(stability, n_sources, mixing_height):
    """simulate_concentration_field_grid() (Stage E1's vectorized version, for
    evaluating a dense (H, W) field per training sample) must compute exactly
    the same physics as plume_concentration() (the original, per-point
    scalar version), point for point, including both the well-mixed and
    normal branches and the elevated-source case."""
    sources = [Source(x=0, y=0, emission_rate=1e7, height=2.0)]
    if n_sources == 2:
        sources.append(Source(x=150, y=-80, emission_rate=3e6, height=60.0))  # elevated, per X8/X4
    met = MetConditions(wind_speed=3.0, wind_direction=225, stability_class=stability,
                         mixing_height=mixing_height)

    xs = np.linspace(-500, 2000, 11)
    ys = np.linspace(-800, 800, 9)
    X, Y = np.meshgrid(xs, ys)
    Z = 2.0

    grid_result = simulate_concentration_field_grid(sources, met, X, Y, Z)
    scalar_result = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            scalar_result[i, j] = sum(
                plume_concentration(X[i, j], Y[i, j], Z, source, met) for source in sources
            )

    assert grid_result.shape == X.shape
    np.testing.assert_allclose(grid_result, scalar_result, rtol=1e-9, atol=1e-12)


def test_stability_class_lookup():
    assert get_stability_class(1.0, solar_index=0) == "A"   # calm, strong sun -> very unstable
    assert get_stability_class(1.0, solar_index=3) == "F"   # calm, overcast night -> very stable
    assert get_stability_class(8.0, solar_index=0) == "D"   # strong wind -> neutral regardless of sun


# ── plume_concentration_lowwind / simulate_concentration_field_grid_lowwind ────
# Venkatram et al. 2013 (Atmospheric Environment 77, 846-855) coherent/random
# meander blend, see simulators/gaussian_plume.py's module note for the full
# derivation and citations. These check the new functions actually deliver
# what they're for (bounded near-calm and near-source behavior) without
# perturbing the original, already-validated functions or their behavior at
# ordinary wind speeds and distances.

def test_meander_weight_bounds():
    """fr in Eq. (6) must be exactly 1.0 at wind_speed=0 (fully random/meander)
    and fall toward 0 as wind speed grows (fully coherent); Ue must never drop
    below sqrt(2)*SIGMA_V_MS, the real floor Eq. (5) guarantees."""
    Ue0, fr0 = _effective_wind_and_meander_weight(0.0)
    assert fr0 == pytest.approx(1.0)
    assert Ue0 == pytest.approx(np.sqrt(2) * SIGMA_V_MS)
    for u in [0.5, 1.0, 3.0, 8.0, 15.0]:
        Ue, fr = _effective_wind_and_meander_weight(u)
        assert 0.0 < fr < 1.0
        assert Ue >= np.sqrt(2) * SIGMA_V_MS
    fr_values = [_effective_wind_and_meander_weight(u)[1] for u in [0.3, 1.0, 3.0, 8.0, 15.0]]
    assert all(a > b for a, b in zip(fr_values, fr_values[1:])), "fr must decrease monotonically with wind speed"


@pytest.mark.parametrize("wind_speed", [2.0, 3.0, 5.0, 8.0, 15.0])
def test_lowwind_converges_to_original_at_moderate_wind(wind_speed):
    """At moderate/high wind and a realistic downwind distance, fr is small
    (see test_meander_weight_bounds), so the meander-blended formula must
    stay close to the original, already-validated formula -- this is the
    regression check that the new physics doesn't perturb ordinary conditions
    (which is what every other model/benchmark in this project still uses the
    original functions for)."""
    source = Source(x=0, y=0, emission_rate=1e7, height=5.0)
    met = MetConditions(wind_speed=wind_speed, wind_direction=270, stability_class="D", mixing_height=800.0)
    old_c = plume_concentration(500, 0, 2, source, met)
    new_c = plume_concentration_lowwind(500, 0, 2, source, met)
    assert new_c == pytest.approx(old_c, rel=0.10)


def test_lowwind_bounds_near_calm_blowup():
    """The exact worst-case combination that produced multi-billion ug/m3
    with the original formula (near-calm wind, tiny receptor distance, high
    emission, stable atmosphere) must come out dramatically smaller -- not
    just numerically different, actually bounded to a physically-plausible
    order of magnitude."""
    source = Source(x=0, y=0, emission_rate=9e8, height=2.0)  # 900 g/s, the top of the sampled range
    met = MetConditions(wind_speed=WIND_FLOOR_MS, wind_direction=270, stability_class="F", mixing_height=200.0)
    old_c = plume_concentration(10, 0, 2, source, met)
    new_c = plume_concentration_lowwind(10, 0, 2, source, met)
    assert old_c > 1e9  # confirms this really is the known pathological case
    assert new_c < old_c * 0.05  # at least a 20x reduction
    assert new_c < 1e8  # and bounded to a sane absolute ceiling, not just "smaller"


def test_lowwind_bounds_near_source_blowup_at_any_wind():
    """The near-source (not near-calm) half of the problem: the same tiny
    receptor distance at an ORDINARY wind speed must also come out bounded,
    since this failure mode was checked directly to have nothing to do with
    wind speed (see simulators/gaussian_plume.py's module note)."""
    source = Source(x=0, y=0, emission_rate=9e8, height=2.0)
    met = MetConditions(wind_speed=8.0, wind_direction=270, stability_class="F", mixing_height=200.0)
    old_c = plume_concentration(10, 0, 2, source, met)
    new_c = plume_concentration_lowwind(10, 0, 2, source, met)
    assert old_c > 1e8  # confirms this is a real blowup independent of wind speed
    assert new_c < old_c * 0.10


def test_lowwind_min_distance_floor_applied():
    """A receptor closer than MIN_DISPERSION_DISTANCE_KM must be treated as
    if it were exactly at that floor, both for the coherent (downwind) and
    random (radial) terms -- two receptors inside the floor distance should
    give identical results to being exactly at the floor."""
    source = Source(x=0, y=0, emission_rate=1e7, height=2.0)
    met = MetConditions(wind_speed=3.0, wind_direction=270, stability_class="D", mixing_height=800.0)
    at_floor = plume_concentration_lowwind(MIN_DISPERSION_DISTANCE_KM * 1000, 0, 2, source, met)
    inside_floor = plume_concentration_lowwind(5.0, 0, 2, source, met)  # 5m, well inside the 50m floor
    assert inside_floor == pytest.approx(at_floor, rel=1e-9)


def test_lowwind_allows_small_upwind_concentration_only_when_calm():
    """The random/meander term is defined for all directions (Eq. 4's "plume
    spread covers 360 degrees"), so upwind concentration should be small
    relative to a typical downwind reading at ordinary wind (fr negligible,
    close to but not exactly the original formula's hard zero), and much
    larger -- a real, physically-intended effect, not a bug -- at very calm
    wind, when fr is close to 1."""
    source = Source(x=0, y=0, emission_rate=1e7, height=2.0)
    met_windy = MetConditions(wind_speed=8.0, wind_direction=270, stability_class="D", mixing_height=800.0)
    met_calm = MetConditions(wind_speed=0.3, wind_direction=270, stability_class="D", mixing_height=800.0)
    upwind_windy = plume_concentration_lowwind(-200, 0, 2, source, met_windy)
    upwind_calm = plume_concentration_lowwind(-200, 0, 2, source, met_calm)
    downwind_windy = plume_concentration_lowwind(200, 0, 2, source, met_windy)
    assert 0.0 < upwind_windy < downwind_windy * 0.01, "upwind should be small vs. downwind at ordinary wind"
    assert upwind_calm > upwind_windy * 10, "upwind should grow substantially as wind calms and fr -> 1"


@pytest.mark.parametrize("stability", ["A", "D", "F"])
@pytest.mark.parametrize("wind_speed", [0.3, 3.0])
def test_vectorized_lowwind_matches_scalar_pointwise(stability, wind_speed):
    """Same pointwise-equivalence discipline as
    test_vectorized_grid_matches_scalar_pointwise above, for the new lowwind
    pair -- covers both a calm (meander-dominated) and an ordinary
    (coherent-dominated) wind speed."""
    sources = [Source(x=0, y=0, emission_rate=1e7, height=2.0),
               Source(x=150, y=-80, emission_rate=3e6, height=60.0)]
    met = MetConditions(wind_speed=wind_speed, wind_direction=225, stability_class=stability, mixing_height=800.0)

    xs = np.linspace(-500, 2000, 11)
    ys = np.linspace(-800, 800, 9)
    X, Y = np.meshgrid(xs, ys)
    Z = 2.0

    grid_result = simulate_concentration_field_grid_lowwind(sources, met, X, Y, Z)
    scalar_result = np.zeros_like(X)
    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            scalar_result[i, j] = sum(
                plume_concentration_lowwind(X[i, j], Y[i, j], Z, source, met) for source in sources
            )

    assert grid_result.shape == X.shape
    np.testing.assert_allclose(grid_result, scalar_result, rtol=1e-9, atol=1e-12)


def test_lowwind_finite_and_nonnegative_everywhere():
    """A broad parameter sweep (not just the two known worst cases above) --
    every combination must produce a finite, non-negative field, the basic
    contract before this feeds a training-data generator."""
    for stability in PG_PARAMS:
        for wind_speed in [0.0, 0.3, 1.0, 3.0, 8.0, 15.0]:
            for height in [1.0, 2.0, 100.0, 200.0]:
                source = Source(x=0, y=0, emission_rate=9e8, height=height)
                met = MetConditions(wind_speed=wind_speed, wind_direction=270,
                                     stability_class=stability, mixing_height=200.0)
                xs = np.linspace(-200, 200, 5)
                ys = np.linspace(-200, 200, 5)
                X, Y = np.meshgrid(xs, ys)
                field = simulate_concentration_field_grid_lowwind([source], met, X, Y, Z=2.0)
                assert np.isfinite(field).all()
                assert (field >= 0.0).all()
