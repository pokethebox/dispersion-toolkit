"""
Downloads real, public hourly air quality and meteorology data from the
Queensland Department of Environment and Science's Air Quality API for the
Moranbah (Utah Dr) monitoring station, ~17km from the real Caval Ridge Mine
(Bowen Basin QLD, BHP Mitsubishi Alliance).

API: https://airquality.des.qld.gov.au/v1 (free, no key; OpenAPI spec at
/api-docs has no securityDefinitions). Docs: https://airquality.des.qld.gov.au/docs/
Station "mor" reports PM10, PM2.5, wind speed, wind direction, and
temperature, hourly, back to 2011.

Usage: python download_qld_air_quality.py [year]  (default: 2023, to match
the ERA5 weather year used for this region)
Result: moranbah_<year>.csv in this directory (gitignored, not committed).
"""
import sys
from pathlib import Path

import requests

HERE = Path(__file__).parent
API_URL = "https://airquality.des.qld.gov.au/v1/stations/mor/parameters/{parameter_id}/measurements"
# Site's own parameter IDs, confirmed via /v1/stations/mor/parameters
PARAMETERS = {18: "PM10", 31: "PM2.5", 1: "WD", 2: "WS", 10: "TEMP"}


def fetch_month(parameter_id: int, year: str, month: int) -> list[dict]:
    start = f"{year}-{month:02d}-01T00:00:00Z"
    end_month, end_year = (month + 1, year) if month < 12 else (1, str(int(year) + 1))
    end = f"{end_year}-{end_month:02d}-01T00:00:00Z"
    resp = requests.get(
        API_URL.format(parameter_id=parameter_id),
        params={"start_date": start, "end_date": end},
        headers={"User-Agent": "Mozilla/5.0"}, timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


def main():
    year = sys.argv[1] if len(sys.argv) > 1 else "2023"

    rows = []
    for parameter_id, name in PARAMETERS.items():
        print(f"Downloading {name} (parameter {parameter_id}) for {year}...")
        for month in range(1, 13):
            for rec in fetch_month(parameter_id, year, month):
                rows.append({
                    "date_measured": rec["date_measured"], "parameter": name,
                    "mvalue": rec["mvalue"], "mvalue_units": rec["mvalue_units"],
                })

    out_path = HERE / f"moranbah_{year}.csv"
    with open(out_path, "w") as f:
        f.write("date_measured,parameter,mvalue,mvalue_units\n")
        for r in rows:
            f.write(f"{r['date_measured']},{r['parameter']},{r['mvalue']},{r['mvalue_units']}\n")
    print(f"Wrote {len(rows)} rows to {out_path}")
    print("Done.")


if __name__ == "__main__":
    main()
