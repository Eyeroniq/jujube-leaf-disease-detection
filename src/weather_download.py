"""Download NASA POWER daily + hourly point data for MPKV Rahuri (REAL weather).

Site: 19.38 N, 74.64 E - ICAR AICRP (Maize) centre at MPKV Rahuri
(aicrpmaize.icar.gov.in); Rahuri town centre is 19.393 N, 74.649 E. Both fall in
the same POWER grid cell (~0.5 deg), so the choice does not change the data.

POWER is a satellite/reanalysis product on a ~0.5 deg grid, NOT station data.
Raw JSON responses are saved untouched under data/weather/raw/.

Run:  .venv\\Scripts\\python.exe -I src/weather_download.py
"""
from __future__ import annotations

import datetime as dt
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
import requests

from common import WEATHER

SITES = {
    # site: (lat, lon, note, output dir)
    "rahuri": (19.38, 74.64, "ICAR AICRP Maize centre, MPKV Rahuri (19.38 N, 74.64 E); same POWER cell as Rahuri town", WEATHER),
    "diu": (23.88, 90.32, "Daffodil International University Agriculture Field Lab, Daffodil Smart City, Ashulia/Birulia, "
            "Savar, Dhaka (approx. 23.877 N, 90.321 E; image collection site per dataset method text)", WEATHER / "diu"),
}
START, END = 2015, 2025
DAILY_PARAMS = "T2M_MAX,T2M_MIN,T2M,RH2M,PRECTOTCORR,WS2M,ALLSKY_SFC_SW_DWN,ALLSKY_KT"
HOURLY_PARAMS = "RH2M,T2M"
BASE = "https://power.larc.nasa.gov/api/temporal"
HEADERS = {"User-Agent": "jujube-demo-research-client"}


def get(url: str, params: dict) -> dict:
    for attempt in range(5):
        try:
            r = requests.get(url, params=params, headers=HEADERS, timeout=300)
            if r.status_code == 200:
                return r.json()
            print(f"HTTP {r.status_code}: {r.text[:300]}", flush=True)
        except requests.RequestException as e:
            print(f"request error: {e}", flush=True)
        time.sleep(10 * (attempt + 1))
    raise SystemExit(f"failed: {url} {params}")


def to_frame(js: dict, hourly: bool) -> pd.DataFrame:
    p = js["properties"]["parameter"]
    df = pd.DataFrame(p)
    fill = js.get("header", {}).get("fill_value", -999)
    df = df.replace(fill, float("nan"))
    fmt = "%Y%m%d%H" if hourly else "%Y%m%d"
    df.index = pd.to_datetime(df.index, format=fmt)
    df.index.name = "datetime" if hourly else "date"
    return df.sort_index()


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", default="rahuri", choices=list(SITES))
    site = ap.parse_args().site
    LAT, LON, NOTE, OUTDIR = SITES[site]
    RAW = OUTDIR / "raw"
    RAW.mkdir(parents=True, exist_ok=True)
    accessed = dt.date.today().isoformat()
    common = {"community": "AG", "latitude": LAT, "longitude": LON, "format": "JSON"}

    f = RAW / f"power_daily_{START}_{END}.json"
    if not f.exists():
        js = get(f"{BASE}/daily/point", {**common, "parameters": DAILY_PARAMS,
                                          "start": f"{START}0101", "end": f"{END}1231"})
        f.write_text(json.dumps(js), encoding="utf-8")
    daily = to_frame(json.loads(f.read_text(encoding="utf-8")), hourly=False)
    daily.to_csv(OUTDIR / "power_daily.csv")
    print("daily", daily.shape, daily.index.min().date(), daily.index.max().date(),
          "missing:", int(daily.isna().sum().sum()), flush=True)

    frames = []
    for y in range(START, END + 1):  # one request per year (hourly API size limits)
        f = RAW / f"power_hourly_{y}.json"
        if not f.exists():
            js = get(f"{BASE}/hourly/point", {**common, "parameters": HOURLY_PARAMS,
                                               "start": f"{y}0101", "end": f"{y}1231",
                                               "time-standard": "LST"})
            f.write_text(json.dumps(js), encoding="utf-8")
            print("hourly", y, "downloaded", flush=True)
        frames.append(to_frame(json.loads(f.read_text(encoding="utf-8")), hourly=True))
    hourly = pd.concat(frames)
    hourly.to_csv(OUTDIR / "power_hourly_lst.csv")
    print("hourly", hourly.shape, "missing:", int(hourly.isna().sum().sum()), flush=True)

    meta = {"latitude": LAT, "longitude": LON,
            "site": site, "site_note": NOTE,
            "daily_params": DAILY_PARAMS, "hourly_params": HOURLY_PARAMS, "community": "AG",
            "hourly_time_standard": "LST", "period": f"{START}-01-01..{END}-12-31",
            "accessed": accessed,
            "acknowledgement": ("The data was obtained from the National Aeronautics and Space Administration "
                                "(NASA) Langley Research Center (LaRC) Prediction of Worldwide Energy Resource "
                                "(POWER) Project funded through the NASA Earth Science Division."),
            "citation_daily": f"POWER Daily API, accessed {accessed}",
            "citation_hourly": f"POWER Hourly API, accessed {accessed}"}
    (OUTDIR / "power_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
