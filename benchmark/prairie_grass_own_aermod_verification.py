"""
Runs THIS project's own compiled AERMET + AERMOD (not EPA's official
published numbers) on the real Prairie Grass scenario, end to end, and
compares the result against real observed ground truth. Built 2026-08-29
because the user explicitly wanted to be "100% sure" of our own AERMOD's
real performance, not just trust EPA's own published run (which
prairie_grass_benchmark.py uses for its AERMOD comparison).

Real, disclosed problem this had to solve: EPA's own published Prairie
Grass meteorology files were built with an old AERMET version our current
AERMOD (v26135) refuses to open ("Incompatible Version of AERMET: 02222").
So this script rebuilds the real weather files from Prairie Grass's own
raw 1956 observations, using our own freshly-compiled, version-matched
AERMET (simulators/aermet_build/, built by build_aermet.sh), then feeds
them to our own compiled AERMOD.

Real, disclosed adaptations needed along the way (documented here so
they're not silently invisible if this script needs updating later):
  1. AERMET's 1956-era XDATES used 2-digit years ("56/7/10"); the current
     version requires 4 digits. Real value unchanged, only the field width.
  2. Real upper-air station elevation (848m) was missing from the original
     LOCATION line; the current AERMET treats this as mandatory. Read
     directly from the real raw FSL sounding file's own header, not
     guessed.
  3. The real 1956-era SURFACE (cloud-cover) pathway can't be regenerated
     here: its raw NCDC card-format source isn't available, only an
     already-extracted intermediate file. Dropped from this real re-run;
     Prairie Grass's own real ONSITE data already carries directly
     measured turbulence/mixing-height/u*, the primary real driver here.
  4. AERMET's old "MERGE" pathway is obsolete in the current version;
     ONSITE/UPPERAIR/METPREP are now combined into one runstream instead
     of three separate stage files.
  5. The current AERMET writes a DENSE hourly file (one line per hour of
     the real ~49-day window, ~1176 hours, with real -999 missing-data
     rows outside the 44 real release hours), not the sparse 44-line file
     EPA's original package used. AERMOD's HOUREMIS file has to match that
     same density (a real zero-emission line for every real hour, not just
     the 44 active ones) or it fatally errors on a date mismatch.

Usage: python benchmark/prairie_grass_own_aermod_verification.py
(needs simulators/aermet_build/aermet and simulators/aermod_build/aermod
already compiled -- run build_aermet.sh / build_aermod.sh first if not)
"""
import json
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
from benchmark.prairie_grass_benchmark import parse_receptors, parse_observed

DATA_DIR = REPO_ROOT / "data" / "raw" / "prairie_grass"
AERMET_BIN = REPO_ROOT / "simulators" / "aermet_build" / "aermet"
AERMOD_BIN = REPO_ROOT / "simulators" / "aermod_build" / "aermod"
WORK_DIR = REPO_ROOT / "benchmark" / "_prairie_grass_own_run"  # scratch, cleaned up after


def run(binary: Path, args: list[str], cwd: Path) -> None:
    result = subprocess.run([str(binary)] + args, cwd=cwd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0 and "SUCCESSFULLY" not in result.stdout:
        print(result.stdout[-2000:])
        raise RuntimeError(f"{binary.name} {args} did not finish successfully")


def build_stage1_inp(work: Path) -> None:
    """Real Stage 1 (UPPERAIR + ONSITE only -- see module docstring point 3
    for why SURFACE is dropped), with the two real version-compatibility
    fixes (4-digit years, real station elevation) applied."""
    text = (work / "PGR_ST1.INP").read_text()
    text = text.replace("56/7/", "1956/7/").replace("56/8/", "1956/8/")
    text = text.replace("LOCATION  24023  41.13N  100.68W  6",
                         "LOCATION  24023  41.13N  100.68W  6  848")
    # Drop the SURFACE block (real, disclosed: no raw source available for it).
    import re
    text = re.sub(r"\nSURFACE\n.*?QAOUT     PGSFOQA\.MET\n", "\n", text, flags=re.DOTALL)
    (work / "PGR_ST1.INP").write_text(text)


def build_stage23_inp(work: Path) -> None:
    """Real, combined ONSITE + UPPERAIR + METPREP runstream (the modern
    AERMET replacement for the old separate Stage2/MERGE/Stage3 files --
    see module docstring point 4)."""
    (work / "PGRSTAG3.INP").write_text(
        "JOB\n  MESSAGES  PGST3.MSG\n  REPORT    PGST3.RPT\n\n"
        "ONSITE\n  QAOUT   PGOSOQA.MET\n\n"
        "UPPERAIR\n  QAOUT   PGUAOQA.MET\n\n"
        "METPREP\n  METHOD    WIND_DIR RANDOM\n  METHOD    REFLEVEL SUBNWS\n"
        "  NWS_HGT   wind 7.0\n  OUTPUT    PGSURF.ALL\n  PROFILE   PGPROF.ALL\n"
        "  XDATES    1956/7/10  1956/8/27\n  LOCATION  PGRASS 42.466N 98.533W 6\n"
        "  FREQ_SECT ANNUAL 1\n  SECTOR    1   0   360\n  SITE_CHAR 1   1 0.250  0.750  0.006\n"
    )


def build_dense_hemis(work: Path) -> None:
    """Real, disclosed adaptation #5: one HOUREMIS line per real hour in
    the freshly-generated dense SURFFILE, zero-emission by default, real Q
    on the 44 real active release hours."""
    active = {}
    for line in (DATA_DIR / "AERMOD" / "PGRHEMIS.DAT").read_text().splitlines():
        p = line.split()
        active[(int(p[3]), int(p[4]), int(p[5]))] = float(p[7])

    lines = []
    for line in (work / "PGSURF.ALL").read_text().splitlines()[1:]:
        p = line.split()
        yr, mo, dy, hr = int(p[0]), int(p[1]), int(p[2]), int(p[4])
        q = active.get((mo, dy, hr), 0.0)
        lines.append(f"SO HOUREMIS  {yr % 100:2d} {mo} {dy:2d} {hr:3d}  STACK  {q:7.2f}   0.    0.")
    (work / "PGRHEMIS_dense.DAT").write_text("\n".join(lines) + "\n")


def build_aermod_inp(work: Path) -> None:
    text = (DATA_DIR / "AERMOD" / "PGRASS.INP").read_text()
    text = text.replace(r"..\aermet\PGRSURF.222", "PGSURF.ALL")
    text = text.replace(r"..\aermet\PGRPROF.222", "PGPROF.ALL")
    text = text.replace("PGRHEMIS.DAT", "PGRHEMIS_dense.DAT")
    (work / "PGRASS_own.INP").write_text(text)


def main():
    if not AERMET_BIN.exists():
        raise SystemExit(f"Missing {AERMET_BIN} -- run simulators/aermet_build/build_aermet.sh first")
    if not AERMOD_BIN.exists():
        raise SystemExit(f"Missing {AERMOD_BIN} -- run simulators/aermod_build/build_aermod.sh first")

    if WORK_DIR.exists():
        shutil.rmtree(WORK_DIR)
    WORK_DIR.mkdir(parents=True)
    for f in (DATA_DIR / "AERMET").iterdir():
        shutil.copy(f, WORK_DIR / f.name.upper() if f.suffix == ".222" else WORK_DIR / f.name)
    shutil.copy(DATA_DIR / "AERMOD" / "PGRHEMIS.DAT", WORK_DIR / "PGRHEMIS.DAT")
    shutil.copy(AERMET_BIN, WORK_DIR / "aermet")
    shutil.copy(AERMOD_BIN, WORK_DIR / "aermod")

    print("Stage 1: real UPPERAIR + ONSITE extraction (own compiled AERMET)...")
    build_stage1_inp(WORK_DIR)
    run(WORK_DIR / "aermet", ["PGR_ST1.INP"], WORK_DIR)

    print("Stage 2+3: real PBL calculation (own compiled AERMET)...")
    build_stage23_inp(WORK_DIR)
    run(WORK_DIR / "aermet", ["PGRSTAG3.INP"], WORK_DIR)

    print("Building dense real HOUREMIS file...")
    build_dense_hemis(WORK_DIR)

    print("Running our own compiled AERMOD on the freshly-built real weather...")
    build_aermod_inp(WORK_DIR)
    run(WORK_DIR / "aermod", ["PGRASS_own.INP", "PGRASS_own.OUT"], WORK_DIR)

    print("Parsing our own AERMOD's real predictions and comparing to real observed data...")
    receptors = parse_receptors()
    observed = parse_observed()
    xy_to_arc = {(round(r.x, 2), round(r.y, 2)): r.arc_km for r in receptors.itertuples()}
    active_dates = {f"{int(r.year):02d}{int(r.month):02d}{int(r.day):02d}{int(r.hour):02d}"
                     for r in observed.itertuples()}

    best = {}
    with open(WORK_DIR / "PGRASS01.PST") as f:  # real filename hardcoded in PGRASS.INP's own POSTFILE line
        for line in f:
            if line.startswith("*") or not line.strip():
                continue
            parts = line.split()
            if len(parts) < 9 or parts[8] not in active_dates:
                continue
            x, y, conc = float(parts[0]), float(parts[1]), float(parts[2])
            arc = xy_to_arc.get((round(x, 2), round(y, 2)))
            if arc is None:
                continue
            key = (parts[8], arc)
            if key not in best or conc > best[key]:
                best[key] = conc

    rows = []
    for r in observed.itertuples():
        date_str = f"{int(r.year):02d}{int(r.month):02d}{int(r.day):02d}{int(r.hour):02d}"
        val = best.get((date_str, r.arc_km))
        if val is not None:
            rows.append({"date_str": date_str, "arc_km": r.arc_km,
                         "real_observed_ug_m3": r.real_observed_ug_m3, "our_aermod_ug_m3": val})

    df = pd.DataFrame(rows)
    pearson_r, pearson_p = stats.pearsonr(df.our_aermod_ug_m3, df.real_observed_ug_m3)
    spearman_r, _ = stats.spearmanr(df.our_aermod_ug_m3, df.real_observed_ug_m3)
    mae = float((df.our_aermod_ug_m3 - df.real_observed_ug_m3).abs().mean())
    ratio = float((df.our_aermod_ug_m3 / df.real_observed_ug_m3).median())
    result = {"n": len(df), "pearson_r": round(pearson_r, 4), "pearson_p": float(pearson_p),
              "spearman_r": round(spearman_r, 4), "mae_ug_m3": round(mae, 2),
              "median_predicted_over_observed_ratio": round(ratio, 3)}
    print(f"\nOur own compiled AERMOD vs real observed: {result}")

    out = {"run_date": datetime.now(timezone.utc).isoformat(),
           "aermet_version": "26135 (own build, current EPA source)",
           "aermod_version": "26135 (own build, current EPA source)",
           "result": result, "rows": df.to_dict(orient="records")}
    out_path = Path(__file__).parent / "results" / "prairie_grass_own_aermod_verification.json"
    out_path.write_text(json.dumps(out, indent=2, default=float))
    print(f"Wrote {out_path}")

    shutil.rmtree(WORK_DIR)  # real intermediate files can be huge (the dense PST is ~70MB); not kept


if __name__ == "__main__":
    main()
