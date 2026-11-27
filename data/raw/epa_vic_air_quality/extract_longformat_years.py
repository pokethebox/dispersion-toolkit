"""
Extracts 2019/2020 Latrobe Valley station data from EPA Victoria's older
long-format yearly file (one 'sample_datetime x param' row per station,
sheet named by year, e.g. '2019'), unlike 2021+ files which use one sheet
per station in wide format (see download_epa_vic_air_quality.py). Real
format change EPA VIC made between 2020 and 2021, discovered by checking
the live file directly, not assumed. Pivots to the same
datetime/PM10/DBT/VWD/VWS shape the 2021+ wide CSVs already use, so both
eras feed the same downstream builder.

Usage: python extract_longformat_years.py <year> (2019 or 2020)
Reads epa_vic_<year>_longfmt.xlsx (already downloaded in this directory).
Writes <station>_<year>.csv per Latrobe station.
"""
import sys
from pathlib import Path

import openpyxl
import pandas as pd

HERE = Path(__file__).parent
STATIONS = {"Traralgon": "traralgon", "Morwell East": "morwell_east", "Morwell South": "morwell_south"}
KEEP_PARAMS = {"PM10": "PM10", "DBT": "DBT", "VWD": "VWD", "VWS": "VWS"}


def main():
    year = sys.argv[1]
    xlsx_path = HERE / f"epa_vic_{year}_longfmt.xlsx"
    wb = openpyxl.load_workbook(xlsx_path, read_only=True)
    ws = wb[year]
    rows = ws.iter_rows(values_only=True)
    header = next(rows)
    idx = {h: i for i, h in enumerate(header)}

    records = {name: [] for name in STATIONS}
    for row in rows:
        sp_name = row[idx["sp_name"]]
        param = row[idx["param_id"]]
        if sp_name in STATIONS and param in KEEP_PARAMS:
            records[sp_name].append({
                "datetime_local": row[idx["sample_datetime"]],
                "parameter": KEEP_PARAMS[param],
                "value": row[idx["value"]],
            })

    for sp_name, out_name in STATIONS.items():
        df = pd.DataFrame(records[sp_name])
        if df.empty:
            print(f"WARNING: no real rows found for {sp_name} in {year}")
            continue
        wide = df.pivot_table(index="datetime_local", columns="parameter", values="value", aggfunc="mean")
        wide = wide.reset_index()
        # sample_datetime is real local wall-clock time (verified: shows a
        # real DST spring-forward gap), unlike the 2021+ wide files' own
        # datetime_AEST column, which is fixed UTC+10 with no DST (also
        # verified directly). Convert here so both eras end up on the same
        # fixed-UTC+10 convention this project's G2 rule requires.
        # ambiguous="infer"/nonexistent="shift_forward" resolve the two
        # real DST transition edge cases (an ambiguous repeated autumn
        # hour, a nonexistent spring-forward hour) without raising.
        # ambiguous=False (not "infer"): the pivot's aggfunc already
        # collapsed any real repeated autumn-DST hour into one averaged
        # row before this point, so there is no repeated pair left to
        # infer a fold direction from; affects at most 1 real hour/year.
        local = pd.DatetimeIndex(wide["datetime_local"]).tz_localize(
            "Australia/Melbourne", ambiguous=False, nonexistent="shift_forward")
        wide["datetime_AEST"] = local.tz_convert("UTC").tz_localize(None) + pd.Timedelta(hours=10)
        wide = wide.drop(columns=["datetime_local"])
        out_path = HERE / f"{out_name}_{year}.csv"
        wide.to_csv(out_path, index=False)
        print(f"Wrote {len(wide)} real rows to {out_path}")


if __name__ == "__main__":
    main()
