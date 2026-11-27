"""
Gaussian Plume Atmospheric Dispersion Model
============================================
Implements the standard Gaussian plume equation for dust/pollutant dispersion.
Used to generate synthetic training data for the Dust Dispersion sub-engine.

Governing equation:
  C(x,y,z) = Q/(2π·σy·σz·u) · exp(-y²/2σy²)
            · [exp(-(z-H)²/2σz²) + exp(-(z+H)²/2σz²)]

where:
  C  = concentration [g/m³ or μg/m³]
  Q  = emission rate [g/s]
  σy = lateral dispersion coefficient [m]  (Pasquill-Gifford)
  σz = vertical dispersion coefficient [m] (Pasquill-Gifford)
  u  = mean wind speed at stack height [m/s]
  H  = effective emission height [m] (physical + plume rise)
  x  = downwind distance [m]
  y  = crosswind distance [m]
  z  = height above ground [m]
"""

import numpy as np
from dataclasses import dataclass


# ── Pasquill-Gifford stability class parameters ───────────────────────────────
# σy = a · x^b  (x in km, σy in m)
# σz = c · x^d + f  (x in km, σz in m)
# Source: Seinfeld & Pandis, Atmospheric Chemistry and Physics, 2016

# Real, grounded low-wind floor for the u-in-denominator term below, replacing
# an arbitrary 0.1 m/s "avoid division by zero" placeholder. 0.2828 m/s is
# AERMOD's own real, hardcoded internal minimum profiled wind speed (found via
# this project's own Fortran instrumentation of AERMOD's source, see
# docs/reports/2026-08-27-hunter-aermod-vs-fast-simulator.md), the EPA
# reference model's own real answer to this exact problem. Adopted directly
# here rather than re-deriving a new number; disclosed as an adopted analogue,
# not a precise physical match (AERMOD's US is a log-wind-profile value at
# release height, this module's met.wind_speed is the raw 10m input), same
# honesty standard as this project's other cross-model borrowings. Real,
# measured before/after effect against known ground truth: see
# benchmark/README.md and benchmark/dust_magnitude_benchmark.py.
WIND_FLOOR_MS = 0.2828

PG_PARAMS = {
    #  class: (a,     b,     c,     d,      f)
    'A': (0.22,  0.894, 0.20,  0.894, -0.49),
    'B': (0.16,  0.894, 0.12,  0.894, -0.49),
    'C': (0.11,  0.894, 0.08,  0.894, -0.49),
    'D': (0.08,  0.894, 0.06,  0.894, -0.49),
    'E': (0.06,  0.894, 0.03,  0.894, -0.49),
    'F': (0.04,  0.894, 0.016, 0.894, -0.49),
}

# Stability class lookup from wind speed and solar radiation
# Key: (wind_speed_category, solar_radiation_category) → stability class
# wind_speed_categories: 0=<2, 1=2-3, 2=3-4, 3=4-6, 4=>6 m/s
# solar_radiation: 0=strong, 1=moderate, 2=slight, 3=night/overcast
STABILITY_TABLE = {
    (0, 0): 'A', (0, 1): 'A', (0, 2): 'B', (0, 3): 'F',
    (1, 0): 'A', (1, 1): 'B', (1, 2): 'C', (1, 3): 'F',
    (2, 0): 'B', (2, 1): 'B', (2, 2): 'C', (2, 3): 'E',
    (3, 0): 'C', (3, 1): 'C', (3, 2): 'D', (3, 3): 'D',
    (4, 0): 'D', (4, 1): 'D', (4, 2): 'D', (4, 3): 'D',
}


@dataclass
class Source:
    """A dust/pollutant emission source."""
    x: float          # Easting [m], origin at reference point
    y: float          # Northing [m]
    emission_rate: float  # Q [μg/s]  (typical: 1e6 μg/s = 1 g/s for a haul road)
    height: float = 2.0   # Physical stack/source height [m]
    source_type: str = 'haul_road'  # 'haul_road', 'blast', 'crusher', 'stockpile'


@dataclass
class MetConditions:
    """Meteorological conditions at a given timestep."""
    wind_speed: float       # u [m/s] at 10m
    wind_direction: float   # degrees from North (0=N, 90=E, 180=S, 270=W)
    stability_class: str    # Pasquill-Gifford A-F
    mixing_height: float = 800.0  # Boundary layer height [m]
    temperature: float = 20.0    # [°C]
    humidity: float = 50.0       # [%]


def get_stability_class(wind_speed: float, solar_index: int = 1) -> str:
    """Determine Pasquill-Gifford stability class from wind speed and solar radiation."""
    if wind_speed < 2:    ws_cat = 0
    elif wind_speed < 3:  ws_cat = 1
    elif wind_speed < 4:  ws_cat = 2
    elif wind_speed < 6:  ws_cat = 3
    else:                 ws_cat = 4
    return STABILITY_TABLE.get((ws_cat, solar_index), 'D')


def sigma_y_z(x_km: float, stability: str) -> tuple[float, float]:
    """Compute lateral (σy) and vertical (σz) dispersion coefficients [m]."""
    a, b, c, d, f = PG_PARAMS[stability]
    x_km = max(x_km, 0.01)  # Avoid division by zero
    sigma_y = a * (x_km ** b) * 1000  # Convert from km-based to meters
    sigma_z = max(c * (x_km ** d) * 1000 + f, 0.1)
    return sigma_y, sigma_z


def plume_concentration(
    receptor_x: float, receptor_y: float, receptor_z: float,
    source: Source, met: MetConditions,
) -> float:
    """
    Calculate concentration [μg/m³] at a receptor point (x,y,z).
    Coordinates are in the wind-aligned reference frame:
      x_wind = downwind distance from source
      y_wind = crosswind distance from source
      z = height above ground
    """
    # Rotate to wind-aligned coordinates
    wind_rad = np.radians((270 - met.wind_direction) % 360)  # Met to math convention
    dx = receptor_x - source.x
    dy = receptor_y - source.y
    x_wind = dx * np.cos(wind_rad) + dy * np.sin(wind_rad)
    y_wind = -dx * np.sin(wind_rad) + dy * np.cos(wind_rad)

    # Only calculate downwind (x_wind > 0)
    if x_wind <= 0:
        return 0.0

    x_km = x_wind / 1000.0
    sy, sz = sigma_y_z(x_km, met.stability_class)

    H = source.height  # Effective stack height (simplified, no plume rise)

    # Gaussian plume with ground reflection
    u = max(met.wind_speed, WIND_FLOOR_MS)  # real AERMOD-derived low-wind floor, see module docstring above
    term_cross = np.exp(-0.5 * (y_wind / sy) ** 2)
    term_vert = (
        np.exp(-0.5 * ((receptor_z - H) / sz) ** 2) +
        np.exp(-0.5 * ((receptor_z + H) / sz) ** 2)
    )

    # Apply mixing height lid (reflecting from top of boundary layer)
    if met.mixing_height > 0 and sz > 0.47 * met.mixing_height:
        # Well-mixed vertically — simplify to 2D uniform vertical distribution
        C = source.emission_rate / (np.sqrt(2 * np.pi) * sy * u * met.mixing_height) * term_cross
    else:
        C = source.emission_rate / (2 * np.pi * sy * sz * u) * term_cross * term_vert

    return max(C, 0.0)


def simulate_concentration_field(
    sources: list[Source],
    met: MetConditions,
    receptor_grid: np.ndarray,  # Shape (N, 3): [[x, y, z], ...]
) -> np.ndarray:
    """
    Compute total concentration [μg/m³] at all receptor locations.
    Superposition principle: sum contributions from all sources.

    Args:
        sources: List of Source objects
        met: Meteorological conditions
        receptor_grid: (N, 3) array of [x, y, z] receptor coordinates [m]
    Returns:
        concentrations: (N,) array of μg/m³ values
    """
    concentrations = np.zeros(len(receptor_grid))
    for source in sources:
        for i, (rx, ry, rz) in enumerate(receptor_grid):
            concentrations[i] += plume_concentration(rx, ry, rz, source, met)
    return concentrations


def simulate_concentration_field_grid(
    sources: list[Source],
    met: MetConditions,
    X: np.ndarray,  # Easting of each grid cell [m], shape (H, W)
    Y: np.ndarray,  # Northing of each grid cell [m], shape (H, W)
    Z: float = 2.0,  # receptor height, same for the whole grid [m]
) -> np.ndarray:
    """
    Vectorized equivalent of simulate_concentration_field(), for the case
    where the receptors are a dense (H, W) grid rather than a handful of
    fixed sensor points. plume_concentration()'s per-point Python loop is
    fine for the existing benchmark scripts (single sensors, or Kincaid's
    per-hour single-receptor calls); it is far too slow for the
    Stage E1 neural-operator dataset, which evaluates a full 64x64 field
    per training sample (see docs/guides/physics-ml-advancement-guide.md
    Stage E1). This function computes the exact same physics as
    plume_concentration()/simulate_concentration_field() (same formulas, same
    branches), just with numpy broadcasting over the grid instead of a
    Python loop; test_gaussian_plume.py checks the two agree exactly at a
    set of sample points. Added, not a modification of the existing
    scalar-receptor functions above, which stay untouched.
    """
    total = np.zeros_like(X, dtype=np.float64)
    wind_rad = np.radians((270 - met.wind_direction) % 360)
    cos_w, sin_w = np.cos(wind_rad), np.sin(wind_rad)
    u = max(met.wind_speed, WIND_FLOOR_MS)

    for source in sources:
        dx = X - source.x
        dy = Y - source.y
        x_wind = dx * cos_w + dy * sin_w
        y_wind = -dx * sin_w + dy * cos_w
        downwind = x_wind > 0

        x_km = np.maximum(x_wind / 1000.0, 0.01)  # same floor as sigma_y_z(), safe even upwind
        a, b, c, d, f = PG_PARAMS[met.stability_class]
        sigma_y = a * (x_km ** b) * 1000
        sigma_z = np.maximum(c * (x_km ** d) * 1000 + f, 0.1)

        H = source.height
        term_cross = np.exp(-0.5 * (y_wind / sigma_y) ** 2)
        term_vert = (
            np.exp(-0.5 * ((Z - H) / sigma_z) ** 2) +
            np.exp(-0.5 * ((Z + H) / sigma_z) ** 2)
        )

        C_normal = source.emission_rate / (2 * np.pi * sigma_y * sigma_z * u) * term_cross * term_vert
        if met.mixing_height > 0:
            C_wellmixed = source.emission_rate / (np.sqrt(2 * np.pi) * sigma_y * u * met.mixing_height) * term_cross
            well_mixed = sigma_z > 0.47 * met.mixing_height
            C = np.where(well_mixed, C_wellmixed, C_normal)
        else:
            C = C_normal

        total += np.where(downwind, C, 0.0)

    return np.maximum(total, 0.0)


# ── Low-wind meander correction (Venkatram et al. 2013) ───────────────────────
# Real, disclosed fix for the near-calm-wind blowup this project has documented
# since 2026-08 (docs/reports/2026-08-09-known-data-artifacts-before-model-
# training.md): the standard Gaussian plume equation above divides directly by
# wind speed, so as u -> WIND_FLOOR_MS the concentration right next to a source
# can reach into the millions of ug/m3 -- a real breakdown of the steady-state
# "coherent plume" assumption at low wind, not a bug in the arithmetic.
#
# AERMOD (Cimorelli et al. 2005) and its line-source relative RLINE handle this
# with a documented "meander" correction: blend the standard downwind
# ("coherent") plume with a "random" plume that spreads uniformly in all
# directions, weighted by how much of the wind's total horizontal energy is
# turbulent rather than a persistent mean flow. Implemented here exactly per
# Venkatram, A., Snyder, M.G., Heist, D.K., Perry, S.G., Petersen, W.B.,
# Isakov, V. (2013), "Re-formulation of plume spread for near-surface
# dispersion," Atmospheric Environment 77, 846-855, Eq. (1), (4), (5), (6) --
# validated in that paper against real Prairie Grass and Idaho Falls tracer
# data (fac2 0.62-1.0 across stability classes, their Figs. 1/7/8).
#
#   H(x,y) = fr * [1/(2*pi*r)] + (1-fr) * [1/(sqrt(2*pi)*sigma_y) * exp(-y^2/2*sigma_y^2)]
#   Ue = sqrt(2*sigma_v^2 + U^2)          (Eq. 5, effective transport speed)
#   fr = 2*sigma_v^2 / Ue^2               (Eq. 6, random/meander weight)
#
# where r is the radial (not just downwind) source-to-receptor distance, so
# fr -> 1 and H -> 1/(2*pi*r) as wind speed -> 0, for every receptor however
# close to the source -- the mechanism that actually bounds the blowup,
# regardless of how small sigma_y/sigma_z get right next to the source.
#
# sigma_v (lateral turbulence intensity) is the one input this simplified
# simulator has no direct measurement of; 0.3 m/s is not invented for this
# project -- it is EPA's own real, documented LOWWIND2/LOWWIND3 beta-option
# floor for sigma_v (EPA, "Issues Related to Plume Meander in the AERMOD
# System"), adopted directly as a disclosed constant rather than building a
# full stability-dependent turbulence closure this simulator has no other
# inputs to support. The same source also states the vertical spread's
# distance argument switches from downwind to radial distance for the random
# state, which is followed here.
#
# UPDATE (same change): the meander correction alone turned out to fix only
# part of the real problem. Checked directly against the actual Stage E1
# operator dataset: of the 2,643/20,000 samples whose peak exceeded 20,000
# ug/m3, only 56.6% had wind speed < 1 m/s -- the rest occurred up to the
# maximum sampled wind speed (14.99 m/s), with a weak wind-speed/peak
# correlation (-0.16) among them. Root cause, checked directly (not guessed):
# even at an ordinary 8 m/s, a receptor landing very close to a high-emission
# source under a stable atmosphere still produces an implausible spike (e.g.
# 274.7 million ug/m3 in one checked case) -- nothing to do with wind meander.
# This module's 0.01 km (10m) minimum evaluation distance (below, and in
# sigma_y_z()'s own floor) is the real cause: the Pasquill-Gifford curves it
# evaluates were fit to the Prairie Grass field study (Barad, 1958), whose
# CLOSEST real sampling arc was 50m -- see Venkatram et al. 2013 (the same
# paper cited above), Section 2.1: "the concentration was sampled along five
# semi-circular arcs at distances of 50, 100, 200, 400, and 800 m." Evaluating
# these empirical curves at 10m extrapolates well outside their validated
# range. MIN_DISPERSION_DISTANCE_KM below raises the floor used by the two
# _lowwind functions specifically to match that real minimum, addressing the
# other ~43% of extreme cases the meander fix alone doesn't reach. Not applied
# to sigma_y_z()/plume_concentration()/simulate_concentration_field_grid()
# above -- same "additive, not modifying validated code" discipline as the
# meander fix itself.
#
# Added as NEW functions (plume_concentration_lowwind /
# simulate_concentration_field_grid_lowwind), not a modification of
# plume_concentration / simulate_concentration_field_grid above -- every other
# model in this project (Prairie Grass/Kincaid validation, Hunter forecasts,
# etc.) keeps using the original, already-validated functions unchanged.
# tests/test_gaussian_plume.py checks this new formula converges back to the
# original at moderate/high wind (fr -> 0, where the meander term is
# negligible) and stays bounded at the previous worst-case near-calm AND
# near-source parameters, where the original formula reached into the
# millions (near-calm) to hundreds of millions (near-source, any wind) ug/m3.
SIGMA_V_MS = 0.3  # EPA LOWWIND2/LOWWIND3 beta-option floor, see module note above
MIN_DISPERSION_DISTANCE_KM = 0.05  # Prairie Grass's own real closest sampling arc, see note above


def _effective_wind_and_meander_weight(wind_speed: float):
    """Venkatram et al. 2013, Eq. (5)-(6): the effective transport speed Ue
    (bounded below by sqrt(2)*SIGMA_V_MS even at wind_speed=0) and the
    random-plume ("meander") weight fr = 2*sigma_v^2/Ue^2, which equals 1.0
    exactly at wind_speed=0 and falls toward 0 within a few m/s."""
    Ue = np.sqrt(2 * SIGMA_V_MS ** 2 + wind_speed ** 2)
    fr = 2 * SIGMA_V_MS ** 2 / Ue ** 2
    return Ue, fr


def _concentration_component(Q, Ue, sigma_z, horiz_value, z, height, mixing_height):
    """One term (coherent or random) of Eq. (1): (Q/Ue) * horiz_value *
    normalized_vertical_factor, with the same well-mixed-lid branch as
    plume_concentration()/simulate_concentration_field_grid() above, applied
    to this term's own sigma_z. horiz_value is already-normalized (either the
    coherent 1/(sqrt(2pi)sigma_y)*exp(...) or the random 1/(2*pi*r))."""
    vert = (np.exp(-0.5 * ((z - height) / sigma_z) ** 2)
            + np.exp(-0.5 * ((z + height) / sigma_z) ** 2))
    c_normal = Q / Ue * horiz_value * vert / (np.sqrt(2 * np.pi) * sigma_z)
    if mixing_height > 0:
        c_wellmixed = Q / Ue * horiz_value / mixing_height
        well_mixed = sigma_z > 0.47 * mixing_height
        return np.where(well_mixed, c_wellmixed, c_normal)
    return c_normal


def plume_concentration_lowwind(
    receptor_x: float, receptor_y: float, receptor_z: float,
    source: Source, met: MetConditions,
) -> float:
    """Same physical scenario as plume_concentration() above, with the
    Venkatram et al. 2013 coherent/random meander blend (see module note
    above) instead of a pure coherent Gaussian plume. Unlike the coherent-only
    version, this can return a small nonzero concentration upwind of the
    source (x_wind <= 0) when the wind is calm enough for fr to matter -- a
    real, physically-intended feature of the random-plume term ("the plume
    spread covers 360 degrees" at low wind, Eq. 4's derivation), not a bug."""
    wind_rad = np.radians((270 - met.wind_direction) % 360)
    dx = receptor_x - source.x
    dy = receptor_y - source.y
    x_wind = dx * np.cos(wind_rad) + dy * np.sin(wind_rad)
    y_wind = -dx * np.sin(wind_rad) + dy * np.cos(wind_rad)

    Ue, fr = _effective_wind_and_meander_weight(met.wind_speed)
    height = source.height

    c_coh = 0.0
    if x_wind > 0:
        x_km = max(x_wind / 1000.0, MIN_DISPERSION_DISTANCE_KM)
        sigma_y, sigma_z_coh = sigma_y_z(x_km, met.stability_class)
        h_coh = np.exp(-0.5 * (y_wind / sigma_y) ** 2) / (np.sqrt(2 * np.pi) * sigma_y)
        c_coh = _concentration_component(source.emission_rate, Ue, sigma_z_coh, h_coh,
                                          receptor_z, height, met.mixing_height)

    r = np.sqrt(x_wind ** 2 + y_wind ** 2)
    r_floored = max(r, MIN_DISPERSION_DISTANCE_KM * 1000)  # match the km floor, in metres
    r_km = max(r / 1000.0, MIN_DISPERSION_DISTANCE_KM)
    _, sigma_z_rand = sigma_y_z(r_km, met.stability_class)
    h_rand = 1.0 / (2 * np.pi * r_floored)
    c_rand = _concentration_component(source.emission_rate, Ue, sigma_z_rand, h_rand,
                                       receptor_z, height, met.mixing_height)

    C = (1 - fr) * c_coh + fr * c_rand
    return float(max(C, 0.0))


def simulate_concentration_field_grid_lowwind(
    sources: list[Source],
    met: MetConditions,
    X: np.ndarray,
    Y: np.ndarray,
    Z: float = 2.0,
) -> np.ndarray:
    """Vectorized equivalent of plume_concentration_lowwind(), same
    relationship simulate_concentration_field_grid() has to
    plume_concentration() above -- same formula, numpy broadcasting instead of
    a Python loop. Tested against the scalar version pointwise in
    tests/test_gaussian_plume.py."""
    total = np.zeros_like(X, dtype=np.float64)
    wind_rad = np.radians((270 - met.wind_direction) % 360)
    cos_w, sin_w = np.cos(wind_rad), np.sin(wind_rad)
    Ue, fr = _effective_wind_and_meander_weight(met.wind_speed)

    for source in sources:
        dx = X - source.x
        dy = Y - source.y
        x_wind = dx * cos_w + dy * sin_w
        y_wind = -dx * sin_w + dy * cos_w
        downwind = x_wind > 0
        height = source.height

        x_km = np.maximum(x_wind / 1000.0, MIN_DISPERSION_DISTANCE_KM)
        a, b, c, d, f = PG_PARAMS[met.stability_class]
        sigma_y = a * (x_km ** b) * 1000
        sigma_z_coh = np.maximum(c * (x_km ** d) * 1000 + f, 0.1)
        h_coh = np.exp(-0.5 * (y_wind / sigma_y) ** 2) / (np.sqrt(2 * np.pi) * sigma_y)
        c_coh = _concentration_component(source.emission_rate, Ue, sigma_z_coh, h_coh,
                                          Z, height, met.mixing_height)
        c_coh = np.where(downwind, c_coh, 0.0)

        r = np.sqrt(x_wind ** 2 + y_wind ** 2)
        r_floored = np.maximum(r, MIN_DISPERSION_DISTANCE_KM * 1000)
        r_km = np.maximum(r / 1000.0, MIN_DISPERSION_DISTANCE_KM)
        sigma_z_rand = np.maximum(c * (r_km ** d) * 1000 + f, 0.1)
        h_rand = 1.0 / (2 * np.pi * r_floored)
        c_rand = _concentration_component(source.emission_rate, Ue, sigma_z_rand, h_rand,
                                           Z, height, met.mixing_height)

        total += (1 - fr) * c_coh + fr * c_rand

    return np.maximum(total, 0.0)


def generate_training_samples(
    n_samples: int,
    mine_config: dict,
    receptor_positions: np.ndarray,  # Fixed Gecko sensor positions (N, 3)
    seed: int = 42,
) -> dict[str, np.ndarray]:
    """
    Generate synthetic training dataset by sampling parameter space.

    mine_config example:
    {
        'sources': [
            {'x': 0, 'y': 0, 'emission_range': (1e5, 5e7), 'height': 2.0, 'type': 'haul_road'},
            {'x': 500, 'y': 200, 'emission_range': (1e7, 5e8), 'height': 5.0, 'type': 'blast'},
        ],
        'wind_speed_range': (0.5, 12.0),    # [m/s]
        'wind_dir_range': (0, 360),          # degrees
        'stability_classes': ['A', 'B', 'C', 'D', 'E', 'F'],
        'mixing_height_range': (200, 2000),  # [m]
    }

    Returns dict with keys:
        'met_features': (n_samples, 4) — wind_speed, wind_dir_sin, wind_dir_cos, stability_idx
        'concentrations': (n_samples, N_receptors) — PM10 μg/m³ at each sensor
        'emission_rates': (n_samples, N_sources)
    """
    rng = np.random.default_rng(seed)
    stability_classes = mine_config['stability_classes']

    met_features = []
    concentrations = []
    emission_rates_list = []

    for _ in range(n_samples):
        # Sample meteorological conditions
        ws = rng.uniform(*mine_config['wind_speed_range'])
        wd = rng.uniform(*mine_config['wind_dir_range'])
        sc = rng.choice(stability_classes)
        mh = rng.uniform(*mine_config['mixing_height_range'])

        met = MetConditions(
            wind_speed=ws,
            wind_direction=wd,
            stability_class=sc,
            mixing_height=mh,
        )

        # Sample source emission rates
        sources = []
        rates = []
        for src_cfg in mine_config['sources']:
            rate = rng.uniform(*src_cfg['emission_range'])
            # Randomly activate/deactivate sources (simulates operational schedule)
            if rng.random() > 0.3:  # 70% chance source is active
                sources.append(Source(
                    x=src_cfg['x'], y=src_cfg['y'],
                    emission_rate=rate,
                    height=src_cfg['height'],
                    source_type=src_cfg['type'],
                ))
                rates.append(rate)
            else:
                rates.append(0.0)

        # Compute concentration at each receptor (Gecko sensor position)
        conc = simulate_concentration_field(sources, met, receptor_positions)

        # Encode features
        met_feat = [
            ws,
            np.sin(np.radians(wd)),  # Encode direction as sin/cos to avoid discontinuity
            np.cos(np.radians(wd)),
            stability_classes.index(sc),
        ]

        met_features.append(met_feat)
        concentrations.append(conc)
        emission_rates_list.append(rates)

    return {
        'met_features': np.array(met_features, dtype=np.float32),
        'concentrations': np.array(concentrations, dtype=np.float32),
        'emission_rates': np.array(emission_rates_list, dtype=np.float32),
    }


# ── Quick test ────────────────────────────────────────────────────────────────
if __name__ == '__main__':
    # Example: 8 Gecko sensors around a small open-cut pit
    sensor_positions = np.array([
        [100,    0, 2],   # Node 0: north side
        [200,  100, 2],   # Node 1: NE
        [200, -100, 2],   # Node 2: NW
        [-100,   0, 2],   # Node 3: south (upwind reference)
        [300,  200, 2],   # Node 4: far NE (boundary)
        [300, -200, 2],   # Node 5: far NW
        [400,    0, 2],   # Node 6: far downwind
        [500,    0, 2],   # Node 7: boundary detector
    ])

    mine_cfg = {
        'sources': [
            {'x': 0, 'y': 0, 'emission_range': (5e5, 2e7), 'height': 2.0, 'type': 'haul_road'},
            {'x': 150, 'y': 50, 'emission_range': (1e6, 1e8), 'height': 5.0, 'type': 'crusher'},
        ],
        'wind_speed_range': (0.5, 10.0),
        'wind_dir_range': (0, 360),
        'stability_classes': ['A', 'B', 'C', 'D', 'E', 'F'],
        'mixing_height_range': (200, 1500),
    }

    print("Generating 1000 synthetic dust dispersion samples...")
    dataset = generate_training_samples(
        n_samples=1000,
        mine_config=mine_cfg,
        receptor_positions=sensor_positions,
        seed=42,
    )

    print(f"met_features shape:   {dataset['met_features'].shape}")    # (1000, 4)
    print(f"concentrations shape: {dataset['concentrations'].shape}")   # (1000, 8)
    print(f"Sample PM10 at node 6: {dataset['concentrations'][:5, 6]} μg/m³")
    print("NEPM exceedances (>90 μg/m³):", (dataset['concentrations'] > 90).sum())
