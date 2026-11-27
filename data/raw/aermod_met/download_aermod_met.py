"""
Downloads EPA's official AERMOD sample-run archive and extracts just the
real, AERMET-preprocessed meteorological files (SURFFILE/PROFFILE) from it.

These are real hourly weather station data for Allentown, PA (surface) and
Albany, NY (upper air), 1992-05-01 through 1993-05-19, used as the only
genuinely real, AERMOD-ready meteorology available to this project (building
a proper AERMET preprocessing pipeline for the project's own ERA5 data is
future work, see docs/reports/STAGE_6-2.md).

Usage: python download_aermod_met.py
Result: aermet.sfc, aermet.pfl in this directory (gitignored, not committed).
"""
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = "https://gaftp.epa.gov/Air/aqmg/SCRAM/models/preferred/aermod/AERMOD_Sample_Run.zip"
HERE = Path(__file__).parent


def main():
    zip_path = HERE / "AERMOD_Sample_Run.zip"
    if not zip_path.exists():
        print(f"Downloading {URL} (~91MB)...")
        urllib.request.urlretrieve(URL, zip_path)

    with zipfile.ZipFile(zip_path) as zf:
        for member in ["SampleRun/AERMET/aermet_ORG.sfc", "SampleRun/AERMET/aermet_ORG.pfl"]:
            with zf.open(member) as src:
                out_name = "aermet.sfc" if member.endswith(".sfc") else "aermet.pfl"
                with open(HERE / out_name, "wb") as dst:
                    shutil.copyfileobj(src, dst)
            print(f"Extracted {out_name}")

    zip_path.unlink()  # the rest of the archive (AERMAP terrain, full year AERMET inputs) isn't needed
    print("Done.")


if __name__ == "__main__":
    main()
