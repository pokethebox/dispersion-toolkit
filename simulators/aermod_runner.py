"""
AERMOD subprocess runner.
Generates .inp files, runs the AERMOD executable, parses .out files.
Use this for higher-fidelity training data generation alongside Gaussian plume.

Unlike the pure-Python Gaussian plume model (gaussian_plume.py), AERMOD is not
called with a single arbitrary weather snapshot. It processes a sequential
hourly meteorological dataset (a SURFFILE/PROFFILE pair, produced by AERMET
from real weather station data) and reports concentrations for every hour in
that record. There is no way to ask it for "one instantaneous scenario" the
way generate_training_samples() does for the Gaussian plume model; each run
covers whatever period the meteorological files span.
"""
import subprocess
import numpy as np
from pathlib import Path

AERMOD_EXECUTABLE = "aermod"  # native Linux binary, built from EPA source (see STAGE_6-2.md)


def write_aermod_input(
    inp_path: Path,
    source_x: float, source_y: float, emission_g_s: float,
    surffile: Path, proffile: Path,
    surf_station: str, uair_station: str, met_year: str, profbase: float,
    receptor_grid: np.ndarray,  # (N, 2) array of [x, y] positions [m]
    receptor_height: float = 2.0,
    stack_height: float = 5.0,
) -> Path:
    """Generate an AERMOD input file (.inp) for a single scenario."""
    lines = [
        "CO STARTING",
        "CO TITLEONE  Dispersion Toolkit test run",
        "CO MODELOPT  DFAULT CONC",
        "CO AVERTIME  1",
        "CO POLLUTID  PM10",
        f"CO FLAGPOLE  {receptor_height:.1f}",
        "CO RUNORNOT  RUN",
        "CO FINISHED",
        "",
        "SO STARTING",
        "SO ELEVUNIT METERS",
        f"SO LOCATION SRC001 POINT {source_x:.1f} {source_y:.1f} 0.0",
        # SRCPARAM field order is Q, height, exit temp, exit velocity, stack diameter
        # (velocity before diameter -- easy to get backwards, see STAGE_6-2.md)
        f"SO SRCPARAM SRC001 {emission_g_s:.4f} {stack_height:.1f} 0.0 0.0 0.5",
        "SO SRCGROUP ALL",
        "SO FINISHED",
        "",
        "RE STARTING",
    ]
    for rx, ry in receptor_grid:
        lines.append(f"RE DISCCART {rx:.1f} {ry:.1f}")
    lines += [
        "RE FINISHED",
        "",
        "ME STARTING",
        f"ME SURFFILE  {surffile}   FREE",
        f"ME PROFFILE  {proffile}   FREE",
        f"ME SURFDATA  {surf_station}  {met_year}",
        f"ME UAIRDATA  {uair_station}  {met_year}",
        f"ME PROFBASE  {profbase:.1f}",
        "ME FINISHED",
        "",
        "OU STARTING",
        "OU RECTABLE ALLAVE FIRST",
        "OU FINISHED",
    ]

    inp_path.write_text("\n".join(lines))
    return inp_path


def run_aermod(inp_path: Path, out_path: Path) -> subprocess.CompletedProcess:
    """Run the AERMOD executable on an .inp file, writing to out_path.

    AERMOD resolves relative paths (SURFFILE, PROFFILE, INCLUDED) against its
    own current working directory, so it must be run from inp_path's directory.
    """
    return subprocess.run(
        [AERMOD_EXECUTABLE, inp_path.name, out_path.name],
        cwd=inp_path.parent,
        capture_output=True, text=True,
    )


def parse_aermod_output(out_path: Path, receptor_grid: np.ndarray, tol: float = 0.5) -> np.ndarray:
    """Parse the '1ST HIGHEST 1-HR AVERAGE CONCENTRATION' discrete-receptor
    table from an AERMOD .out file -> concentration array [ug/m3], ordered to
    match receptor_grid. AERMOD's DISCCART receptors carry no ID, only X/Y
    coordinates, so matching is done by nearest coordinate.
    """
    concentrations = np.full(len(receptor_grid), np.nan)
    if not out_path.exists():
        return concentrations

    lines = out_path.read_text(errors="ignore").splitlines()
    after_header = False
    in_data_rows = False
    found = {}
    for line in lines:
        if "1ST HIGHEST  1-HR AVERAGE CONCENTRATION" in line:
            after_header = True
            continue
        if not after_header:
            continue
        if line.startswith(" - - -"):
            # divider line right before the data rows start
            in_data_rows = True
            continue
        if not in_data_rows:
            continue
        parts = line.split()
        # data rows look like: X Y CONC (YYMMDDHH) [X Y CONC (YYMMDDHH)]
        if len(parts) >= 4 and _is_float(parts[0]) and _is_float(parts[1]) and _is_float(parts[2]):
            found[(float(parts[0]), float(parts[1]))] = float(parts[2])
            if len(parts) >= 8 and _is_float(parts[4]) and _is_float(parts[5]) and _is_float(parts[6]):
                found[(float(parts[4]), float(parts[5]))] = float(parts[6])
        else:
            break  # first non-data-row line after the divider ends the table

    for i, (rx, ry) in enumerate(receptor_grid):
        for (fx, fy), conc in found.items():
            if abs(fx - rx) < tol and abs(fy - ry) < tol:
                concentrations[i] = conc
                break

    return concentrations


def _is_float(s: str) -> bool:
    try:
        float(s)
        return True
    except ValueError:
        return False



# F13.5 (the POSTFILE's own real CONC format, see parse_postfile's docstring) can represent at most
# 9,999,999.99999 -- AERMOD (real Fortran) fills the field with asterisks instead of the number when
# a real concentration exceeds this, rather than silently truncating it. Found for real, 2026-09-12,
# generating Stage E1 phase B's Hunter Valley data: 4 receptor-hours out of ~983,040 in one chunk (a
# receptor ~23m from a small VOLUME source, during real calm/stable hours) overflowed this field.
# Treated as a real, disclosed sentinel (this exact value, not the true one, which is unknown beyond
# "greater than 9,999,999.99999") rather than crashing the whole chunk or silently writing 0, which
# would falsely tell the model nothing happened at the exact cell/hour with the largest real
# concentration. Matches this project's own established practice (see generate_operator_data.py's
# MAX_PLAUSIBLE_PM10_UG_M3 history) of bounding known-extreme near-source/calm-condition values
# rather than trusting or discarding them outright.
POSTFILE_OVERFLOW_SENTINEL_UG_M3 = 1.0e7


def parse_postfile(pst_path: Path):
    """Parse an AERMOD POSTFILE (PLOT format, one row per receptor per hour)
    into a list of dicts: {x, y, conc, date (YYMMDDHH string)}.

    Format confirmed empirically against a real run (see the FORMAT line
    AERMOD itself writes into the file header):
        (3(1X,F13.5),3(1X,F8.2),2X,A6,2X,A8,2X,I8.8,2X,A8)
    i.e. X, Y, CONC, ZELEV, ZHILL, ZFLAG, AVE, GRP, DATE, NETID -- whitespace
    separated, so a plain split() is sufficient.
    """
    rows = []
    n_overflow = 0
    for line in pst_path.read_text(errors="ignore").splitlines():
        if not line.strip() or line.startswith("*"):
            continue
        parts = line.split()
        if len(parts) < 9:
            continue
        if _is_float(parts[2]):
            conc = float(parts[2])
        else:
            conc = POSTFILE_OVERFLOW_SENTINEL_UG_M3  # real F13.5 overflow, see constant's comment above
            n_overflow += 1
        rows.append({"x": float(parts[0]), "y": float(parts[1]), "conc": conc, "date": parts[8]})
    if n_overflow:
        print(f"  [parse_postfile] {n_overflow} receptor-hour(s) overflowed AERMOD's own F13.5 "
              f"CONC field (real concentration > 9,999,999.99999 ug/m3) in {pst_path} -- "
              f"set to the disclosed sentinel {POSTFILE_OVERFLOW_SENTINEL_UG_M3:,.0f} ug/m3")
    return rows


def write_hourly_emissions_file(emi_path: Path, source_ids: list[str], hourly_dates: list[tuple], hourly_q: dict,
                                  volume_source_ids: set = frozenset()) -> Path:
    """Write a HOUREMIS file: one SO HOUREMIS line per (hour, source).

    hourly_dates: list of (yy, mm, dd, hh) tuples, must exactly match the
    SURFFILE's own hourly records (AERMOD requires HOUREMIS and meteorology
    to be time-aligned).
    hourly_q: {source_id: array of emission rates [g/s], same length/order as hourly_dates}

    The Ts (exit temperature) field is written as exactly 0.0, not a small
    nonzero placeholder: confirmed directly in AERMOD's own source
    (aermod.f's HRQEXT) that 0.0 is a real, special sentinel meaning
    "ambient release, no thermal buoyancy" (internally converted to a tiny
    negative value). A small nonzero value like 0.1 bypasses that and gets
    treated as a literal, physically absurd exit temperature in Kelvin,
    which the same source comments describe as indicating "incorrect
    units," and produces real, wrong plume-rise/buoyancy behavior, found
    2026-08-27 while diagnosing implausible Hunter Valley concentrations
    (see docs/reports/2026-08-27-hunter-aermod-vs-fast-simulator.md); this
    was a real, pre-existing bug, not new to that stage.

    volume_source_ids: source ids that are VOLUME type (see
    write_multi_source_hourly_input). Confirmed directly against AERMOD's
    own source (aermod.f's HRQREAD field-count check): a VOLUME source's
    HOUREMIS line, without hourly-varying size, accepts ONLY Q after the
    source id, no trailing Ts/Vs fields at all, that's a POINT-source-only
    convention. Sending the POINT-style 3-trailing-field line to a VOLUME
    source is a real "Too many fields for HOUREMIS file" fatal error, found
    2026-08-27 switching Hunter's sources to VOLUME.
    """
    lines = []
    for i, (yy, mm, dd, hh) in enumerate(hourly_dates):
        for sid in source_ids:
            q = hourly_q[sid][i]
            if sid in volume_source_ids:
                lines.append(f"SO HOUREMIS {yy:2d} {mm:2d} {dd:2d} {hh:2d} {sid:<8s} {q:12.6f}")
            else:
                lines.append(f"SO HOUREMIS {yy:2d} {mm:2d} {dd:2d} {hh:2d} {sid:<8s} {q:12.6f}       0.0      0.10")
    emi_path.write_text("\n".join(lines) + "\n")
    return emi_path


def write_multi_source_hourly_input(
    inp_path: Path,
    sources: list[dict],  # [{'id','x','y','height'}, ...], or add
                          # 'source_type': 'VOLUME' + 'sigma_y0'/'sigma_z0'
                          # (m) for a fugitive source with a real initial
                          # footprint instead of a literal zero-size point
    emi_path: Path,
    surffile: Path, proffile: Path,
    surf_station: str, uair_station: str, met_year: str, profbase: float,
    receptor_grid: np.ndarray,
    receptor_height: float = 2.0,
) -> Path:
    """Like write_aermod_input, but for multiple sources whose emission rate
    varies hour to hour via a HOUREMIS file (emi_path), with hourly
    concentration output (POSTFILE) rather than just a highest-value table.
    SRCPARAM's own Q is set to 0.0 for every source since HOUREMIS overrides
    it (this is the same convention EPA's own sample case uses, see
    docs/reports/STAGE_6-2.md).

    VOLUME source support added 2026-08-27: every source defaulted to a
    literal POINT release (0.5m diameter) until then, confirmed (see
    docs/reports/2026-08-27-hunter-aermod-vs-fast-simulator.md) to produce
    unphysical near-source concentrations at close-range receptors, since a
    real haul road, crusher, or stockpile has real physical extent, not
    zero. A source with 'source_type': 'VOLUME' gets AERMOD's real VOLUME
    SRCPARAM format (Q, height, initial sigma-y, initial sigma-z; confirmed
    directly against soset.f's VPARM, a 4-field format, different from
    POINT's 5), any source without that key keeps the original POINT
    behavior unchanged (so existing scenarios, e.g. Latrobe, are
    unaffected unless explicitly opted in).
    """
    lines = [
        "CO STARTING",
        "CO TITLEONE  Dispersion Toolkit run",
        "CO MODELOPT  DFAULT CONC",
        "CO AVERTIME  1",
        "CO POLLUTID  PM10",
        f"CO FLAGPOLE  {receptor_height:.1f}",
        "CO RUNORNOT  RUN",
        "CO FINISHED",
        "",
        "SO STARTING",
        "SO ELEVUNIT METERS",
    ]
    for src in sources:
        stype = src.get("source_type", "POINT")
        lines.append(f"SO LOCATION {src['id']:<8s} {stype} {src['x']:.1f} {src['y']:.1f} 0.0")
    for src in sources:
        if src.get("source_type") == "VOLUME":
            # VOLUME SRCPARAM order: Q height sigma_y0 sigma_z0 (Q overridden by HOUREMIS below)
            lines.append(f"SO SRCPARAM {src['id']:<8s} 0.0 {src['height']:.1f} "
                          f"{src['sigma_y0']:.2f} {src['sigma_z0']:.2f}")
        else:
            # POINT SRCPARAM order: Q height temp velocity diameter (Q overridden by HOUREMIS below)
            lines.append(f"SO SRCPARAM {src['id']:<8s} 0.0 {src['height']:.1f} 0.0 0.0 0.5")
    src_ids = " ".join(f"{s['id']:<8s}" for s in sources)
    lines.append(f"SO HOUREMIS {emi_path.name} {src_ids}")
    lines += [
        "SO SRCGROUP ALL",
        "SO FINISHED",
        "",
        "RE STARTING",
    ]
    for rx, ry in receptor_grid:
        lines.append(f"RE DISCCART {rx:.1f} {ry:.1f}")
    lines += [
        "RE FINISHED",
        "",
        "ME STARTING",
        f"ME SURFFILE  {surffile}   FREE",
        f"ME PROFFILE  {proffile}   FREE",
        f"ME SURFDATA  {surf_station}  {met_year}",
        f"ME UAIRDATA  {uair_station}  {met_year}",
        f"ME PROFBASE  {profbase:.1f}",
        "ME FINISHED",
        "",
        "OU STARTING",
        "OU RECTABLE ALLAVE FIRST",
        "OU POSTFILE 1 ALL PLOT hourly_conc.pst",
        "OU FINISHED",
    ]
    inp_path.write_text("\n".join(lines))
    return inp_path
