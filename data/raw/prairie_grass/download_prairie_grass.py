"""
Downloads the real EPA AERMOD evaluation database for Project Prairie Grass
(O'Neill, Nebraska, 1956) -- one of the original 17 field studies EPA used
to validate AERMOD itself. Chosen deliberately, 2026-08-29, as a test case
where none of Hunter Valley's real, disclosed unknowns apply: the source
location, receptor locations, emission rate, and full weather record are
all real, exact, and public, unlike the Hunter Valley comparisons elsewhere
in this project.

Real source: https://gaftp.epa.gov/AIR/aqmg/SCRAM/models/preferred/aermod/
eval_databases/ (EPA's own public SCRAM archive, no login/API key needed).

Usage: python data/raw/prairie_grass/download_prairie_grass.py
"""
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

URL = "https://gaftp.epa.gov/AIR/aqmg/SCRAM/models/preferred/aermod/eval_databases/pgrass.zip"
OUT_DIR = Path(__file__).parent
ZIP_PATH = OUT_DIR / "pgrass.zip"


def main():
    if not ZIP_PATH.exists():
        print(f"Downloading real EPA data from {URL} ...")
        urlretrieve(URL, ZIP_PATH)
    else:
        print(f"{ZIP_PATH} already present, skipping download.")

    with zipfile.ZipFile(ZIP_PATH) as zf:
        zf.extractall(OUT_DIR)
    print(f"Extracted to {OUT_DIR}")


if __name__ == "__main__":
    main()
