"""
Downloads the real EPA/EPRI Kincaid Power Station evaluation databases (2026-08-30 conversation): a
continuous 6,024-real-hour SO2 record (April-August 1980, 28 real receptors) and a 348-real-hour SF6
tracer campaign (~200 real samplers, 3 field campaigns), from the same public EPA SCRAM archive
Project Prairie Grass came from. Real, known-exactly source: a single stack at (85665, 385100),
height 187m, with a real hour-by-hour emission rate (KINHEMIS.SO2 -- and real hour-by-hour stack exit
temperature/velocity too, not just a fixed rate).

Usage: python data/raw/kincaid/download_kincaid.py
"""
import zipfile
from pathlib import Path
from urllib.request import urlretrieve

BASE_URL = "https://gaftp.epa.gov/AIR/aqmg/SCRAM/models/preferred/aermod/eval_databases/"
OUT_DIR = Path(__file__).parent
FILES = ["kinso2.zip", "kinsf6.zip"]


def main():
    for fname in FILES:
        zip_path = OUT_DIR / fname
        if not zip_path.exists():
            print(f"Downloading {fname} ...")
            urlretrieve(BASE_URL + fname, zip_path)
        extract_dir = OUT_DIR / fname.replace(".zip", "")
        if not extract_dir.exists():
            print(f"Extracting {fname} -> {extract_dir}")
            with zipfile.ZipFile(zip_path) as z:
                z.extractall(extract_dir)
    print("Done.")


if __name__ == "__main__":
    main()
