"""
Downloads real, public hourly air quality and meteorology data from the NSW
Department of Planning, Housing and Infrastructure's Air Quality API for the
two Muswellbrook monitoring stations, a few km from the real Mt Arthur Coal
Mine (Hunter Valley NSW).

API: https://data.airquality.nsw.gov.au/api/Data (free, no key, CC BY 4.0;
the marketing site at www.airquality.nsw.gov.au is Cloudflare-protected and
not fetchable programmatically, but this data subdomain is not).
Docs: https://www.airquality.nsw.gov.au/air-quality-data-services/air-quality-api

Station 333 (MUSWELLBROOK) and 1333 (MUSWELLBROOK NW) both report PM10,
temperature, and real local wind speed/direction, hourly, back well before
2023.

Usage: python download_nsw_air_quality.py [year]  (default: 2023, to match
the ERA5 weather year used for this region)
Result: muswellbrook_<year>.csv, muswellbrook_nw_<year>.csv in this
directory (gitignored, not committed).
"""
import sys
from pathlib import Path

import requests

HERE = Path(__file__).parent
API_URL = "https://data.airquality.nsw.gov.au/api/Data/get_Observations"
STATIONS = {333: "muswellbrook", 1333: "muswellbrook_nw"}
PARAMETERS = ["PM10", "WDR", "WSP", "TEMP"]


def fetch_month(site_id: int, year: str, month: int) -> list[dict]:
    start = f"{year}-{month:02d}-01T00:00:00"
    end_month, end_year = (month + 1, year) if month < 12 else (1, str(int(year) + 1))
    end = f"{end_year}-{end_month:02d}-01T00:00:00"
    resp = requests.post(
        API_URL,
        json={
            "Parameters": PARAMETERS, "Sites": [site_id],
            "StartDate": start, "EndDate": end,
            "Categories": ["Averages"], "Frequency": ["Hourly average"],
        },
        headers={"User-Agent": "Mozilla/5.0"}, timeout=60,
    )
    resp.raise_for_status()
    return resp.json()


def main():
    year = sys.argv[1] if len(sys.argv) > 1 else "2023"

    for site_id, out_name in STATIONS.items():
        print(f"Downloading site {site_id} ({out_name}) for {year}...")
        rows = []
        for month in range(1, 13):
            for rec in fetch_month(site_id, year, month):
                rows.append({
                    "date": rec["Date"], "hour": rec["Hour"],
                    "parameter": rec["Parameter"]["ParameterCode"],
                    "value": rec["Value"], "units": rec["Parameter"]["Units"],
                })
        out_path = HERE / f"{out_name}_{year}.csv"
        with open(out_path, "w") as f:
            f.write("date,hour,parameter,value,units\n")
            for r in rows:
                f.write(f"{r['date']},{r['hour']},{r['parameter']},{r['value']},{r['units']}\n")
        print(f"Wrote {len(rows)} rows to {out_path}")

    print("Done.")


if __name__ == "__main__":
    main()
