"""
Tests the fast Gaussian plume simulator (and, via EPA's own official run,
AERMOD) against Project Prairie Grass (O'Neill, Nebraska, 1956) -- one of
the 17 real field studies EPA itself used to validate AERMOD. Built
2026-08-29 at the user's request, specifically to remove every real
unknown that limited the Hunter Valley ground-truth comparisons: here the
source location, receptor locations, emission rate, and full weather
record are all real, exact, and public (see data/raw/prairie_grass/
download_prairie_grass.py), not estimated or assumed.

Real design: 44 real 10-minute SF6 gas releases from one fixed, known
point, sampled by real instruments at 545 real fixed positions on 5 arcs
(50/100/200/400/800m from the source). Standard practice in the real
literature (and in EPA's own evaluation of this dataset) is to compare
ARC MAXIMA, not individual receptor points, since a plume's exact peak
angle drifts within even a 10-minute release with real wind meander --
comparing single points would mostly test luck, not the model. This
script reproduces that same real, standard evaluation design.

AERMOD's own real official prediction is read directly from EPA's own
published output (data/raw/prairie_grass/AERMOD/PGRASS01.PST), not
re-run here -- that file IS AERMOD's real answer for this real scenario.

Usage: python benchmark/prairie_grass_benchmark.py
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from simulators.gaussian_plume import (
    MetConditions, Source, simulate_concentration_field, get_stability_class,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "raw" / "prairie_grass"
# Real station: 42.466N, 98.533W (from PGRSURF.222's own header) -- not used directly below since
# stability is derived from the real measured Monin-Obukhov length instead of solar elevation.


def parse_receptors() -> pd.DataFrame:
    """Real receptor positions and their real arc, from PGRASS.INP's RE section."""
    rows = []
    for line in (DATA_DIR / "AERMOD" / "PGRASS.INP").read_text().splitlines():
        if not line.startswith("RE EVALCART"):
            continue
        parts = line.split()
        rows.append({"x": float(parts[2]), "y": float(parts[3]), "zflag": float(parts[6]),
                     "arc_km": float(parts[7]), "recname": parts[8]})
    return pd.DataFrame(rows)


def parse_emissions() -> pd.DataFrame:
    """Real hourly emission rate (g/s) per real release, from PGRHEMIS.DAT."""
    rows = []
    for line in (DATA_DIR / "AERMOD" / "PGRHEMIS.DAT").read_text().splitlines():
        parts = line.split()
        rows.append({"year": int(parts[2]), "month": int(parts[3]), "day": int(parts[4]),
                     "hour": int(parts[5]), "q_g_s": float(parts[7])})
    return pd.DataFrame(rows)


def parse_observed() -> pd.DataFrame:
    """Real observed arc-maximum concentration per real release, from
    Obs_Conc/PGRSF6.SUM. C/Q is (concentration / emission rate) in s/m^3;
    multiplying back by the real Q for that release gives a real
    concentration in g/m^3, converted here to ug/m3 for this project's
    usual convention."""
    rows = []
    lines = (DATA_DIR / "Obs_Conc" / "PGRSF6.SUM").read_text().splitlines()[3:]
    for line in lines:
        parts = line.split()
        if len(parts) < 7 or parts[6] == "-9":
            continue  # real, disclosed: some real runs/arcs have no valid observed value
        year, month, day, hour = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])
        arc_km, q_g_s, c_over_q = float(parts[4]), float(parts[5]), float(parts[6])
        rows.append({"year": year, "month": month, "day": day, "hour": hour, "arc_km": arc_km,
                     "real_observed_ug_m3": c_over_q * q_g_s * 1e6})
    return pd.DataFrame(rows)


def parse_met() -> pd.DataFrame:
    """Real hourly weather from AERMET's own real surface file, same real
    column convention already used in simulators/generate_aermod_hunter_data.py's
    read_surffile_wind_speed() (field 15, 0-indexed, is wind speed): wind
    speed (m/s, measured at 1m here -- Prairie Grass's own real instrument
    height, lower than the 10m convention used for Hunter Valley's ERA5
    data elsewhere in this project), wind direction (deg), temperature (K,
    field 18), and the real Monin-Obukhov length L (field 11) used to
    derive a real stability class directly, without needing a separate
    solar-elevation estimate."""
    rows = []
    for line in (DATA_DIR / "AERMET" / "PGRSURF.222").read_text().splitlines()[1:]:
        parts = line.split()
        year, month, day, hour = int(parts[0]), int(parts[1]), int(parts[2]), int(parts[4])
        wind_speed, wind_dir = float(parts[15]), float(parts[16])
        temp_k = float(parts[18])
        zic, zim, L = float(parts[9]), float(parts[10]), float(parts[11])
        mixing_height = max(v for v in (zic, zim) if v > 0) if (zic > 0 or zim > 0) else 500.0
        rows.append({"year": year, "month": month, "day": day, "hour": hour,
                     "wind_speed": wind_speed, "wind_direction": wind_dir,
                     "temperature_C": temp_k - 273.15, "mixing_height": np.clip(mixing_height, 50, 3000),
                     "L": L})
    return pd.DataFrame(rows)


def stability_from_L(L: float) -> str:
    """Real, standard Monin-Obukhov-length-to-Pasquill-class correspondence
    (Golder 1972), used here since real L is directly available for every
    real hour, more precise than estimating stability from solar angle the
    way this project does for Hunter Valley's ERA5 data (which lacks a
    directly measured L)."""
    if L is None or L == -999.0 or L == 0.0:
        return "D"
    inv_L = 1.0 / L
    if inv_L <= -0.09:
        return "A"
    if inv_L <= -0.025:
        return "B"
    if inv_L <= -0.003:
        return "C"
    if inv_L < 0.004:
        return "D"
    if inv_L < 0.025:
        return "E"
    return "F"


def parse_aermod_official_prediction(receptors: pd.DataFrame) -> pd.DataFrame:
    """AERMOD's own real, official predicted concentration per receptor per
    real release, read directly from EPA's own published output file
    (not re-run). Matched to each receptor's real arc via the same
    (x, y) positions parsed from PGRASS.INP."""
    xy_to_arc = {(round(r.x, 2), round(r.y, 2)): r.arc_km for r in receptors.itertuples()}
    rows = []
    for line in (DATA_DIR / "AERMOD" / "PGRASS01.PST").read_text().splitlines():
        if line.startswith("*") or not line.strip():
            continue
        parts = line.split()
        if len(parts) < 9:
            continue
        x, y, conc = float(parts[0]), float(parts[1]), float(parts[2])
        date_str = parts[8]
        arc_km = xy_to_arc.get((round(x, 2), round(y, 2)))
        if arc_km is None:
            continue
        rows.append({"date_str": date_str, "arc_km": arc_km, "aermod_conc_ug_m3": conc})
    df = pd.DataFrame(rows)
    return df.groupby(["date_str", "arc_km"])["aermod_conc_ug_m3"].max().reset_index()


def main():
    if not (DATA_DIR / "AERMOD" / "PGRASS.INP").exists():
        raise SystemExit(f"Missing real data -- run {DATA_DIR}/download_prairie_grass.py first")

    receptors = parse_receptors()
    emissions = parse_emissions()
    observed = parse_observed()
    met = parse_met()
    aermod_official = parse_aermod_official_prediction(receptors)
    print(f"Real receptors: {len(receptors)}  Real releases: {len(emissions)}  "
          f"Real observed arc-max rows: {len(observed)}")

    receptor_xyz = receptors[["x", "y", "zflag"]].values
    receptor_arc = receptors["arc_km"].values

    results = []
    for _, obs_row in observed.iterrows():
        key = (int(obs_row.year), int(obs_row.month), int(obs_row.day), int(obs_row.hour))
        met_row = met[(met.year == key[0]) & (met.month == key[1]) & (met.day == key[2])
                      & (met.hour == key[3])]
        q_row = emissions[(emissions.year == key[0]) & (emissions.month == key[1])
                          & (emissions.day == key[2]) & (emissions.hour == key[3])]
        if met_row.empty or q_row.empty:
            continue
        met_row, q_row = met_row.iloc[0], q_row.iloc[0]

        source = Source(x=0.0, y=0.0, height=0.46, emission_rate=q_row.q_g_s * 1e6)
        met_conditions = MetConditions(
            wind_speed=met_row.wind_speed, wind_direction=met_row.wind_direction,
            stability_class=stability_from_L(met_row.L), mixing_height=met_row.mixing_height,
            temperature=met_row.temperature_C,
        )
        conc = simulate_concentration_field([source], met_conditions, receptor_xyz)
        fast_sim_arc_max = conc[np.isclose(receptor_arc, obs_row.arc_km)].max()

        date_str = f"{key[0]:02d}{key[1]:02d}{key[2]:02d}{key[3]:02d}"
        aermod_match = aermod_official[(aermod_official.date_str == date_str)
                                        & np.isclose(aermod_official.arc_km, obs_row.arc_km)]
        aermod_val = aermod_match["aermod_conc_ug_m3"].iloc[0] if len(aermod_match) else np.nan

        results.append({
            "date": f"1956-{key[1]:02d}-{key[2]:02d}", "hour_LST": key[3], "arc_km": obs_row.arc_km,
            "real_observed_ug_m3": obs_row.real_observed_ug_m3,
            "fast_sim_ug_m3": fast_sim_arc_max, "aermod_official_ug_m3": aermod_val,
            "wind_speed": met_row.wind_speed, "stability": stability_from_L(met_row.L),
        })

    df = pd.DataFrame(results)
    print(f"\nReal matched rows: {len(df)}\n")
    print(df.to_string(index=False))

    def score(pred_col):
        d = df.dropna(subset=[pred_col, "real_observed_ug_m3"])
        pearson_r, pearson_p = stats.pearsonr(d[pred_col], d.real_observed_ug_m3)
        spearman_r, _ = stats.spearmanr(d[pred_col], d.real_observed_ug_m3)
        mae = float((d[pred_col] - d.real_observed_ug_m3).abs().mean())
        ratio = float((d[pred_col] / d.real_observed_ug_m3).median())
        return {"n": len(d), "pearson_r": round(pearson_r, 4), "pearson_p": round(pearson_p, 4),
                "spearman_r": round(spearman_r, 4), "mae_ug_m3": round(mae, 2),
                "median_predicted_over_observed_ratio": round(ratio, 3)}

    fast_score = score("fast_sim_ug_m3")
    aermod_score = score("aermod_official_ug_m3")
    print(f"\nFast simulator vs real observed: {fast_score}")
    print(f"AERMOD (EPA's own official run) vs real observed: {aermod_score}")

    out = {
        "run_date": datetime.now(timezone.utc).isoformat(),
        "ground_truth": "Project Prairie Grass, O'Neill NE 1956, EPA AERMOD evaluation database",
        "fast_simulator": fast_score, "aermod_official": aermod_score,
        "rows": df.to_dict(orient="records"),
    }
    out_path = Path(__file__).parent / "results" / "prairie_grass_benchmark.json"
    out_path.write_text(json.dumps(out, indent=2, default=float))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
