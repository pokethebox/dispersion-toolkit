"""
Tests for simulators/aermod_runner.py.

Two tiers:
  - Pure Python tests of write_aermod_input()/parse_aermod_output() that run
    anywhere, no AERMOD binary needed.
  - An integration test that actually runs the compiled AERMOD binary, gated
    behind its availability on PATH (build it with simulators/aermod_build/
    build_aermod.sh; see docs/reports/STAGE_6-2.md for why the binary itself
    isn't committed to the repo).
"""
import shutil
from pathlib import Path

import numpy as np
import pytest

from simulators.aermod_runner import (
    parse_aermod_output,
    parse_postfile,
    run_aermod,
    write_aermod_input,
    write_hourly_emissions_file,
    write_multi_source_hourly_input,
)

HAS_AERMOD = shutil.which("aermod") is not None


def test_write_aermod_input_closes_every_pathway_with_finished(tmp_path):
    """Every AERMOD pathway block (CO/SO/RE/ME/OU) must close with FINISHED,
    not ENDING -- the implementation guide's own skeleton got this wrong for
    all five blocks (verified against the real EPA parser, see STAGE_6-2.md).
    """
    receptors = np.array([[100.0, 0.0], [200.0, 100.0]])
    inp = write_aermod_input(
        inp_path=tmp_path / "test.inp",
        source_x=0, source_y=0, emission_g_s=10.0,
        surffile=Path("aermet.sfc"), proffile=Path("aermet.pfl"),
        surf_station="14737", uair_station="14735", met_year="1992", profbase=73.2,
        receptor_grid=receptors,
    )
    text = inp.read_text()
    for pathway in ["CO", "SO", "RE", "ME", "OU"]:
        assert f"{pathway} STARTING" in text
        assert f"{pathway} FINISHED" in text
    assert "ENDING" not in text


def test_write_aermod_input_srcparam_field_order_and_count(tmp_path):
    """SRCPARAM for a POINT source must carry exactly 5 numeric fields, in
    the order Q, height, exit temp, exit velocity, diameter (velocity before
    diameter -- easy to swap by accident, see STAGE_6-2.md)."""
    receptors = np.array([[100.0, 0.0]])
    inp = write_aermod_input(
        inp_path=tmp_path / "test.inp",
        source_x=0, source_y=0, emission_g_s=42.5,
        surffile=Path("aermet.sfc"), proffile=Path("aermet.pfl"),
        surf_station="14737", uair_station="14735", met_year="1992", profbase=73.2,
        receptor_grid=receptors, stack_height=7.0,
    )
    line = [l for l in inp.read_text().splitlines() if l.startswith("SO SRCPARAM")][0]
    fields = line.split()
    assert fields[:3] == ["SO", "SRCPARAM", "SRC001"]
    nums = [float(x) for x in fields[3:]]
    assert len(nums) == 5
    assert nums[0] == pytest.approx(42.5)   # Q
    assert nums[1] == pytest.approx(7.0)    # height


def test_write_aermod_input_disccart_has_no_id_field(tmp_path):
    """RE DISCCART takes only X and Y (AERMOD assigns no receptor ID field);
    the guide's skeleton wrongly prefixed each line with a receptor ID
    string, which the real parser rejects as an illegal numeric field."""
    receptors = np.array([[123.0, 456.0], [-50.0, 10.0]])
    inp = write_aermod_input(
        inp_path=tmp_path / "test.inp",
        source_x=0, source_y=0, emission_g_s=1.0,
        surffile=Path("a.sfc"), proffile=Path("a.pfl"),
        surf_station="1", uair_station="1", met_year="2020", profbase=0.0,
        receptor_grid=receptors,
    )
    disc_lines = [l for l in inp.read_text().splitlines() if l.startswith("RE DISCCART")]
    assert len(disc_lines) == 2
    for line, (x, y) in zip(disc_lines, receptors):
        fields = line.split()
        assert fields == ["RE", "DISCCART", f"{x:.1f}", f"{y:.1f}"]


def test_write_aermod_input_sets_flagpole_receptor_height(tmp_path):
    inp = write_aermod_input(
        inp_path=tmp_path / "test.inp",
        source_x=0, source_y=0, emission_g_s=1.0,
        surffile=Path("a.sfc"), proffile=Path("a.pfl"),
        surf_station="1", uair_station="1", met_year="2020", profbase=0.0,
        receptor_grid=np.array([[0.0, 0.0]]), receptor_height=2.0,
    )
    assert "CO FLAGPOLE  2.0" in inp.read_text()


# A real excerpt of AERMOD's discrete-receptor high-value table, captured
# from an actual run against EPA's official Martin's Creek sample dataset
# (see docs/reports/STAGE_6-2.md). Used to test the parser without needing
# the AERMOD binary itself.
REAL_TABLE_EXCERPT = """
                              *** THE   1ST HIGHEST  1-HR AVERAGE CONCENTRATION   VALUES FOR SOURCE GROUP:  ALL      ***
                                  INCLUDING SOURCE(S):     SRC001      ,

                                             *** DISCRETE CARTESIAN RECEPTOR POINTS ***

                                        ** CONC OF PM10     IN MICROGRAMS/M**3                          **

      X-COORD (M)  Y-COORD (M)        CONC     (YYMMDDHH)              X-COORD (M)  Y-COORD (M)        CONC     (YYMMDDHH)
 - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - - -
           100.00         0.00   205438.95004  (93031604)                   200.00       100.00    57018.79521  (92060205)
           200.00      -100.00    84904.77047  (92122422)                  -100.00         0.00   187595.44456  (92091503)
 *** AERMOD - VERSION 26135  ***   ***  test                                                                ***        08/07/26
"""


def test_parse_aermod_output_reads_real_table_format(tmp_path):
    out_path = tmp_path / "test.out"
    out_path.write_text(REAL_TABLE_EXCERPT)
    receptors = np.array([[100.0, 0.0], [200.0, 100.0], [200.0, -100.0], [-100.0, 0.0]])
    conc = parse_aermod_output(out_path, receptors)
    assert conc == pytest.approx([205438.95004, 57018.79521, 84904.77047, 187595.44456])


def test_parse_aermod_output_missing_receptor_is_nan(tmp_path):
    out_path = tmp_path / "test.out"
    out_path.write_text(REAL_TABLE_EXCERPT)
    receptors = np.array([[100.0, 0.0], [9999.0, 9999.0]])
    conc = parse_aermod_output(out_path, receptors)
    assert conc[0] == pytest.approx(205438.95004)
    assert np.isnan(conc[1])


def test_parse_aermod_output_missing_file_returns_nans():
    conc = parse_aermod_output(Path("/nonexistent/file.out"), np.array([[0.0, 0.0]]))
    assert np.isnan(conc).all()


@pytest.mark.skipif(not HAS_AERMOD, reason="aermod binary not on PATH; build with simulators/aermod_build/build_aermod.sh")
def test_full_run_against_compiled_binary(tmp_path):
    """End-to-end: write a real .inp, run the real compiled AERMOD binary,
    parse real output. Needs real SURFFILE/PROFFILE meteorological data,
    which this repo does not vendor (see STAGE_6-2.md) -- skipped unless a
    aermet.sfc/aermet.pfl pair is placed next to this test manually."""
    sfc = Path(__file__).parent / "aermet.sfc"
    pfl = Path(__file__).parent / "aermet.pfl"
    if not (sfc.exists() and pfl.exists()):
        pytest.skip("no local aermet.sfc/aermet.pfl meteorological data available")

    receptors = np.array([[100.0, 0.0], [200.0, 100.0]])
    inp = write_aermod_input(
        inp_path=tmp_path / "run.inp",
        source_x=0, source_y=0, emission_g_s=50.0,
        surffile=sfc, proffile=pfl,
        surf_station="14737", uair_station="14735", met_year="1992", profbase=73.2,
        receptor_grid=receptors,
    )
    result = run_aermod(inp, tmp_path / "run.out")
    assert result.returncode == 0
    conc = parse_aermod_output(tmp_path / "run.out", receptors)
    assert not np.isnan(conc).any()
    assert (conc > 0).all()


def test_write_hourly_emissions_file_format(tmp_path):
    """Format must match the real EPA sample's HOUREMIS convention:
    SO HOUREMIS YY MM DD HH SRCID Q [Ts Vs] (confirmed against a real
    working example, see docs/reports/STAGE_6-2_updated.md)."""
    hourly_dates = [(92, 5, 1, 1), (92, 5, 1, 2)]
    hourly_q = {"SRC1": np.array([1.5, 2.5]), "SRC2": np.array([0.0, 3.0])}
    emi = write_hourly_emissions_file(tmp_path / "e.emi", ["SRC1", "SRC2"], hourly_dates, hourly_q)
    lines = emi.read_text().splitlines()
    assert len(lines) == 4  # 2 hours x 2 sources
    assert lines[0].split()[:6] == ["SO", "HOUREMIS", "92", "5", "1", "1"]
    assert lines[0].split()[6] == "SRC1"
    assert float(lines[0].split()[7]) == pytest.approx(1.5)


def test_write_multi_source_hourly_input_references_emissions_file(tmp_path):
    sources = [{"id": "HAULRD", "x": 0.0, "y": 0.0, "height": 2.0},
               {"id": "CRUSHER", "x": 100.0, "y": 50.0, "height": 5.0}]
    receptors = np.array([[10.0, 10.0]])
    inp = write_multi_source_hourly_input(
        inp_path=tmp_path / "test.inp", sources=sources, emi_path=Path("emissions.emi"),
        surffile=Path("a.sfc"), proffile=Path("a.pfl"),
        surf_station="1", uair_station="1", met_year="2020", profbase=0.0,
        receptor_grid=receptors,
    )
    text = inp.read_text()
    assert "SO HOUREMIS emissions.emi HAULRD   CRUSHER " in text
    assert "SO LOCATION HAULRD   POINT 0.0 0.0 0.0" in text
    assert "SO LOCATION CRUSHER  POINT 100.0 50.0 0.0" in text
    # SRCPARAM's own Q must be 0.0 since HOUREMIS overrides it
    for line in text.splitlines():
        if line.startswith("SO SRCPARAM"):
            assert line.split()[3] == "0.0"
    assert "OU POSTFILE 1 ALL PLOT hourly_conc.pst" in text
    for pathway in ["CO", "SO", "RE", "ME", "OU"]:
        assert f"{pathway} FINISHED" in text


REAL_POSTFILE_EXCERPT = """* AERMOD (26135 ):  test
* AERMET ( 26135):
* MODELING OPTIONS USED:   RegDFAULT  CONC  ELEV  FLGPOL  RURAL
*         POST/PLOT FILE OF CONCURRENT  1-HR VALUES FOR SOURCE GROUP: ALL
*         FOR A TOTAL OF     2 RECEPTORS.
*         FORMAT: (3(1X,F13.5),3(1X,F8.2),2X,A6,2X,A8,2X,I8.8,2X,A8)
*        X             Y      AVERAGE CONC    ZELEV    ZHILL    ZFLAG    AVE     GRP       DATE     NET ID
* ____________  ____________  ____________   ______   ______   ______  ______  ________  ________  ________
    -884.20000     430.90000     663.96355     0.00     0.00     2.00    1-HR  ALL       92050101
    -534.90000     -13.90000    1109.49152     0.00     0.00     2.00    1-HR  ALL       92050101
"""


def test_parse_postfile_reads_real_format(tmp_path):
    pst = tmp_path / "test.pst"
    pst.write_text(REAL_POSTFILE_EXCERPT)
    rows = parse_postfile(pst)
    assert len(rows) == 2
    assert rows[0] == {"x": -884.2, "y": 430.9, "conc": 663.96355, "date": "92050101"}
