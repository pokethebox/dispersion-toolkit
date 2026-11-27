"""
Downloads EPA Victoria's real, public AirWatch hourly air quality dataset
for the Latrobe Valley (Traralgon, Morwell East, Morwell South stations) and
extracts them to CSV.

Source: EPA Air Watch All Sites Air Quality Hourly Averages - Yearly
https://discover.data.vic.gov.au/dataset/epa-air-watch-all-sites-air-quality-hourly-averages-yearly
Free, no API key, CC-BY 4.0. The full yearly file covers all Victorian
monitoring stations (~65MB); this script keeps only the three Latrobe Valley
sites relevant to this project.

Usage: python download_epa_vic_air_quality.py [year]  (default: 2023, to
match the ERA5 weather year already downloaded for Latrobe Valley)
Result: traralgon_<year>.csv, morwell_east_<year>.csv, morwell_south_<year>.csv
in this directory (gitignored, not committed).
"""
import sys
import urllib.request
from pathlib import Path

import openpyxl

HERE = Path(__file__).parent
STATIONS = {
    "Traralgon_10011": "traralgon",
    "Morwell East_10017": "morwell_east",
    "Morwell South_10217": "morwell_south",
}


def main():
    year = sys.argv[1] if len(sys.argv) > 1 else "2023"
    url = (
        f"https://apps.epa.vic.gov.au/datavic/Data_Vic/AirWatch/"
        f"{year}_All_sites_air_quality_hourly_avg_AIR-I-F-V-VH-O-S1-DB-M2-4-0.xlsx"
    )
    xlsx_path = HERE / f"epa_vic_{year}.xlsx"
    if not xlsx_path.exists():
        print(f"Downloading {url} (~65MB)...")
        urllib.request.urlretrieve(url, xlsx_path)

    wb = openpyxl.load_workbook(xlsx_path, read_only=True)
    for sheet_name, out_name in STATIONS.items():
        if sheet_name not in wb.sheetnames:
            print(f"WARNING: sheet {sheet_name} not found in {year} file, skipping")
            continue
        ws = wb[sheet_name]
        rows = ws.iter_rows(values_only=True)
        header = next(rows)
        out_path = HERE / f"{out_name}_{year}.csv"
        with open(out_path, "w") as f:
            f.write(",".join(str(h) for h in header) + "\n")
            for row in rows:
                f.write(",".join("" if v is None else str(v) for v in row) + "\n")
        print(f"Wrote {out_path}")

    xlsx_path.unlink()  # only the 3 station CSVs are needed, not the full ~65MB workbook
    print("Done.")


if __name__ == "__main__":
    main()
