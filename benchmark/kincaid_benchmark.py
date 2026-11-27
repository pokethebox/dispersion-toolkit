"""
Experiment 1 of 3 (2026-08-30 conversation): repeats the Prairie Grass-style validation at Kincaid
Power Station, Illinois -- a real, continuous 6,024-hour SO2 record (April-August 1980) from a single,
exactly-known stack, EPA/EPRI's own AERMOD evaluation database (same public archive as Prairie Grass).

Real, disclosed difference from Prairie Grass this script has to handle: Kincaid's source is an
ELEVATED, hot, high-velocity stack (187m tall, 422K/30m/s design exit conditions, real hourly-varying
exit temperature/velocity from the plant's own real hourly operation, per KINHEMIS.SO2's 2nd/3rd
numeric fields -- inferred from the file's own structure and cross-checked for physical plausibility,
not read from a format spec, since none was available). Our simulator's `Source.height` has always
meant a literal, non-buoyant physical height until now (haul roads, Prairie Grass's near-ground
release) -- fine for those, wrong here: a hand check confirms Kincaid's real buoyancy flux is large
(F~1900 m^4/s^3), implying several hundred metres of REAL plume rise above the physical stack top, an
effect large enough that ignoring it would test "did we forget plume rise", not "does the dispersion
physics work". So this script adds a standard, disclosed simplification: Briggs (1975) final buoyant
plume rise (the neutral/unstable-conditions form, the one usually cited in textbooks when a full
stability-resolved treatment isn't available), computed per real hour from the real stack/met data, then
handed to the SAME already-validated `plume_concentration()` as an effective source height. This is a
new, locally-scoped addition to THIS script, not a change to simulators/gaussian_plume.py itself (no
existing region -- Hunter, Latrobe, Bowen, Prairie Grass -- uses an elevated buoyant stack, so nothing
else needs this).

Real, disclosed limitation: the buoyant-rise formula used applies to neutral/unstable conditions; stable
hours (classes E/F) get the same formula rather than the separate, lower-rise stable-case formula (which
needs a vertical potential-temperature gradient this dataset's surface file doesn't directly give), so
stable-hour rise here is likely somewhat overestimated.

Usage: python benchmark/kincaid_benchmark.py
"""
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from prairie_grass_benchmark import stability_from_L
from simulators.gaussian_plume import MetConditions, Source, simulate_concentration_field

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "data" / "raw" / "kincaid" / "kinso2"
STACK_X, STACK_Y = 85665.0, 385100.0
STACK_HEIGHT_M = 187.0
STACK_DIAM_M = 9.0
G = 9.80616
WIND_FLOOR_MS = 0.2828  # same real AERMOD-derived floor already adopted project-wide


def parse_receptors() -> pd.DataFrame:
    rows = []
    for line in (DATA_DIR / "AERMOD" / "KINSO2.INP").read_text().splitlines():
        if not line.startswith("RE EVALCART"):
            continue
        parts = line.split()
        rows.append({"id": parts[-1], "x": float(parts[2]), "y": float(parts[3]), "z": float(parts[4])})
    return pd.DataFrame(rows)


def parse_hourly_emissions() -> pd.DataFrame:
    """Real hourly Q (g/s) plus real hourly stack exit temperature (K) and velocity (m/s) -- the 2nd
    and 3rd numeric fields on each HOUREMIS line, inferred from field position and cross-checked for
    physical plausibility (values cluster near the SRCPARAM defaults of 422K/30m/s but vary hour to
    hour, consistent with a real power plant's varying load), not confirmed against a format spec."""
    rows = []
    for line in (DATA_DIR / "AERMOD" / "KINHEMIS.SO2").read_text().splitlines():
        p = line.split()
        rows.append({"year": int(p[2]), "month": int(p[3]), "day": int(p[4]), "hour": int(p[5]),
                     "q_g_s": float(p[7]), "ts_k": float(p[8]), "vs_ms": float(p[9])})
    return pd.DataFrame(rows)


def parse_met() -> pd.DataFrame:
    """Same real AERMET SFC field convention already used for Prairie Grass (field 15 = wind speed,
    16 = wind direction, 18 = temperature K, 9/10/11 = zic/zim/L)."""
    rows = []
    for line in (DATA_DIR / "AERMET" / "KS2AERMT.SFC").read_text().splitlines()[1:]:
        p = line.split()
        if len(p) < 22:
            continue
        year, month, day, hour = int(p[0]), int(p[1]), int(p[2]), int(p[4])
        wind_speed, wind_dir = float(p[15]), float(p[16])
        temp_k = float(p[18])
        zic, zim, L = float(p[9]), float(p[10]), float(p[11])
        mixing_height = max(v for v in (zic, zim) if v > 0) if (zic > 0 or zim > 0) else 500.0
        rows.append({"year": year, "month": month, "day": day, "hour": hour,
                     "wind_speed": wind_speed, "wind_direction": wind_dir,
                     "temperature_C": temp_k - 273.15, "mixing_height": np.clip(mixing_height, 50, 3000), "L": L})
    return pd.DataFrame(rows)


def parse_observed(receptors: pd.DataFrame) -> pd.DataFrame:
    """Real hourly observed SO2 at all 28 real receptors, long format; -999 (real, disclosed missing
    sentinel, same convention as Prairie Grass) dropped, not invented."""
    ids = receptors["id"].tolist()
    rows = []
    for line in (DATA_DIR / "Obs_Conc" / "KINSO201.OBS").read_text().splitlines():
        p = line.split()
        if len(p) < 4 + len(ids):
            continue
        year, month, day, hour = int(p[0]), int(p[1]), int(p[2]), int(p[3])
        for rid, val in zip(ids, p[4:4 + len(ids)]):
            v = float(val)
            if v <= -999.0:
                continue
            rows.append({"year": year, "month": month, "day": day, "hour": hour,
                         "receptor_id": rid, "observed_ug_m3": v})
    return pd.DataFrame(rows)


def parse_aermod_official() -> pd.DataFrame:
    """EPA's own real official AERMOD 1-hr prediction, read directly (not re-run), matched by real
    (x, y, date, hour)."""
    rows = []
    for line in (DATA_DIR / "AERMOD" / "KS2AER01.PST").read_text().splitlines():
        p = line.split()
        if len(p) < 8:
            continue
        x, y, conc, date_str = float(p[0]), float(p[1]), float(p[2]), p[8]
        yy, mm, dd, hh = int(date_str[0:2]), int(date_str[2:4]), int(date_str[4:6]), int(date_str[6:8])
        rows.append({"x": x, "y": y, "year": yy, "month": mm, "day": dd, "hour": hh, "aermod_official_ug_m3": conc})
    return pd.DataFrame(rows)


def briggs_final_rise_m(q_g_s: float, ts_k: float, vs_ms: float, ta_k: float, wind_speed: float) -> float:
    """Briggs (1975) final buoyant plume rise, neutral/unstable form -- the standard, commonly-cited
    textbook version (e.g. Turner's Workbook, Beychok's "Fundamentals of Stack Gas Dispersion"), not the
    full stability-resolved scheme AERMOD itself runs internally (see module docstring)."""
    if ts_k <= ta_k or ts_k <= 0 or vs_ms <= 0:  # e.g. a real shutdown hour (q_g_s and ts_k both 0)
        return 0.0
    u = max(wind_speed, WIND_FLOOR_MS)
    F = G * vs_ms * (STACK_DIAM_M ** 2) * (ts_k - ta_k) / (4.0 * ts_k)
    if F <= 0:
        return 0.0
    if F < 55:
        return 21.425 * (F ** 0.75) / u
    return 38.71 * (F ** 0.6) / u


def main():
    if not (DATA_DIR / "AERMOD" / "KINSO2.INP").exists():
        raise SystemExit(f"Missing real data -- run data/raw/kincaid/download_kincaid.py first")

    receptors = parse_receptors()
    emissions = parse_hourly_emissions()
    met = parse_met()
    observed = parse_observed(receptors)
    aermod_official = parse_aermod_official()
    print(f"Real receptors: {len(receptors)}  Real hours with emissions data: {len(emissions)}  "
          f"Real observed (hour, receptor) rows: {len(observed)}")

    key_cols = ["year", "month", "day", "hour"]
    merged = observed.merge(emissions, on=key_cols, how="left").merge(met, on=key_cols, how="left")
    merged = merged.merge(receptors.rename(columns={"id": "receptor_id"}), on="receptor_id", how="left")
    merged = merged.dropna(subset=["q_g_s", "wind_speed"])
    print(f"Real matched rows (real Q + real met + real observed all present): {len(merged)}")

    fast_sim_ug_m3 = np.empty(len(merged))
    for i, row in enumerate(merged.itertuples()):
        rise = briggs_final_rise_m(row.q_g_s, row.ts_k, row.vs_ms, row.temperature_C + 273.15, row.wind_speed)
        effective_height = STACK_HEIGHT_M + rise
        source = Source(x=STACK_X, y=STACK_Y, height=effective_height, emission_rate=row.q_g_s * 1e6)
        met_c = MetConditions(wind_speed=row.wind_speed, wind_direction=row.wind_direction,
                               stability_class=stability_from_L(row.L), mixing_height=row.mixing_height,
                               temperature=row.temperature_C)
        receptor_xyz = np.array([[row.x, row.y, row.z]])
        fast_sim_ug_m3[i] = simulate_concentration_field([source], met_c, receptor_xyz)[0]
        if i % 20000 == 0:
            print(f"  {i}/{len(merged)}")
    merged["fast_sim_ug_m3"] = fast_sim_ug_m3

    merged = merged.merge(aermod_official, on=["x", "y"] + key_cols, how="left")

    def score(pred_col, df):
        d = df.dropna(subset=[pred_col, "observed_ug_m3"])
        d = d[d.observed_ug_m3 > 0]  # log-scale correlation needs positive real values
        pearson_r, pearson_p = stats.pearsonr(d[pred_col], d.observed_ug_m3)
        spearman_r, _ = stats.spearmanr(d[pred_col], d.observed_ug_m3)
        mae = float((d[pred_col] - d.observed_ug_m3).abs().mean())
        ratio = float((d[pred_col] / d.observed_ug_m3).median())
        # Chang & Hanna (2004) acceptance metrics -- this project's own pre-registered V8 standard,
        # and the real, literature-standard way to score a continuous point-source dataset like this one,
        # since real turbulent plume meander makes plain hour-by-hour correlation a genuinely weak,
        # noisy metric here (a different, real reason than Prairie Grass's arc-max convention existing,
        # but the same underlying idea: don't require the model to hit the exact right spot at the exact
        # right minute, score the overall bias/error distribution instead).
        obs, pred = d.observed_ug_m3.to_numpy(), d[pred_col].to_numpy()
        mo, mp = obs.mean(), pred.mean()
        fb = float(2 * (mo - mp) / (mo + mp))
        nmse = float(np.mean((obs - pred) ** 2) / (mo * mp))
        r = pred / obs
        fac2 = float(np.mean((r >= 0.5) & (r <= 2.0)))
        return {"n": len(d), "pearson_r": round(pearson_r, 4), "pearson_p": float(pearson_p),
                "spearman_r": round(spearman_r, 4), "mae_ug_m3": round(mae, 4),
                "median_predicted_over_observed_ratio": round(ratio, 3),
                "mean_observed_ug_m3": round(float(mo), 3), "mean_predicted_ug_m3": round(float(mp), 3),
                "FB": round(fb, 4), "NMSE": round(nmse, 4), "FAC2": round(fac2, 4)}

    fast_score = score("fast_sim_ug_m3", merged)
    aermod_score = score("aermod_official_ug_m3", merged)
    print(f"\nFast simulator (with Briggs plume rise) vs real observed: {fast_score}")
    print(f"AERMOD (EPA's own official run) vs real observed: {aermod_score}")

    # sanity check: what if we HAD ignored plume rise (physical stack height only)?
    fast_sim_norise = np.empty(len(merged))
    for i, row in enumerate(merged.itertuples()):
        source = Source(x=STACK_X, y=STACK_Y, height=STACK_HEIGHT_M, emission_rate=row.q_g_s * 1e6)
        met_c = MetConditions(wind_speed=row.wind_speed, wind_direction=row.wind_direction,
                               stability_class=stability_from_L(row.L), mixing_height=row.mixing_height,
                               temperature=row.temperature_C)
        receptor_xyz = np.array([[row.x, row.y, row.z]])
        fast_sim_norise[i] = simulate_concentration_field([source], met_c, receptor_xyz)[0]
    merged["fast_sim_norise_ug_m3"] = fast_sim_norise
    norise_score = score("fast_sim_norise_ug_m3", merged)
    print(f"Fast simulator WITHOUT plume rise (physical stack height only, for comparison): {norise_score}")

    out = {
        "run_date": datetime.now(timezone.utc).isoformat(),
        "ground_truth": "Kincaid Power Station SO2, EPA/EPRI AERMOD evaluation database, April-August 1980",
        "fast_simulator_with_briggs_rise": fast_score, "fast_simulator_no_rise": norise_score,
        "aermod_official": aermod_score,
    }
    out_path = Path(__file__).parent / "results" / "kincaid_benchmark.json"
    out_path.write_text(json.dumps(out, indent=2, default=float))
    print(f"\nWrote {out_path}")


if __name__ == "__main__":
    main()
