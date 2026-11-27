"""Weather utilities shared by Parts 2 and 3 (REAL NASA POWER data).

Daily table (one row per day, LST):
  tmax, tmin, tmean        T2M_MAX, T2M_MIN, T2M (deg C)
  rh_mean                  RH2M daily mean (%)
  rh_morning               hourly RH2M at 07:00 LST (%)
  rh_evening               hourly RH2M at 14:00 LST (%)
  hours_rh90               hours with hourly RH2M >= 90 %
  rain                     PRECTOTCORR (mm/day)
  wind                     WS2M (m/s)
  kt                       ALLSKY_KT clearness index (sunshine proxy; POWER has no sunshine hours)
  srad                     ALLSKY_SFC_SW_DWN (MJ/m2/day)

Indian standard meteorological weeks (SMW): week 1 = 1-7 Jan; week 9 has
8 days in leap years (includes 29 Feb); week 52 has 8 days (24/25-31 Dec).
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd

from common import WEATHER

# Published pooled correlations, More et al. (2022), disease intensity vs weather of
# the two preceding weeks. Used as weights for S_pm (our choice: no coefficients published).
PM_WEIGHTS = {"tmin": 0.79, "rh_morning": 0.74, "wind": 0.74, "kt": -0.71, "rh_evening": 0.57}
PUBLISHED_R = {"tmin": 0.79, "rh_morning": 0.74, "wind": 0.74, "kt": -0.71, "rh_evening": 0.57,
               "tmax": -0.41, "rain": -0.12, "rainy_days": -0.02}
# Salotti et al. (2022): C. gloeosporioides clade, conidial germination & infection.
AN_CARDINAL = (9.0, 26.7, 38.0)


SITE_DIRS = {"rahuri": WEATHER, "diu": WEATHER / "diu"}
SITE_NAMES = {"rahuri": "MPKV Rahuri, Maharashtra (19.38 N, 74.64 E)",
              "diu": "DIU Agriculture Field Lab, Dhaka, Bangladesh (23.88 N, 90.32 E)"}


def load_daily(site: str = "rahuri") -> pd.DataFrame:
    base = SITE_DIRS[site]
    d = pd.read_csv(base / "power_daily.csv", parse_dates=["date"], index_col="date")
    h = pd.read_csv(base / "power_hourly_lst.csv", parse_dates=["datetime"], index_col="datetime")
    h["date"] = h.index.normalize()
    h["hour"] = h.index.hour
    morning = h[h.hour == 7].set_index("date")["RH2M"]
    evening = h[h.hour == 14].set_index("date")["RH2M"]
    h90 = (h["RH2M"] >= 90).groupby(h["date"]).sum()
    out = pd.DataFrame({
        "tmax": d["T2M_MAX"], "tmin": d["T2M_MIN"], "tmean": d["T2M"], "rh_mean": d["RH2M"],
        "rh_morning": morning, "rh_evening": evening, "hours_rh90": h90,
        "rain": d["PRECTOTCORR"], "wind": d["WS2M"], "kt": d["ALLSKY_KT"], "srad": d["ALLSKY_SFC_SW_DWN"],
    })
    assert out.notna().all().all(), "missing weather values"
    return out


def smw(dates: pd.DatetimeIndex) -> pd.DataFrame:
    """Return year and SMW (1-52) for each date."""
    dates = pd.DatetimeIndex(dates)
    doy = dates.dayofyear.to_numpy().copy()
    leap = dates.is_leap_year
    # In leap years, 29 Feb (doy 60) belongs to week 9; later days shift back one.
    after = leap & (doy >= 61)
    doy_nl = np.where(after, doy - 1, doy)
    doy_nl = np.where(leap & (doy == 60), 59, doy_nl)  # 29 Feb -> same week as 28 Feb (week 9)
    week = np.minimum((doy_nl - 1) // 7 + 1, 52)
    return pd.DataFrame({"year": dates.year, "smw": week}, index=dates)


def features(days: pd.DataFrame) -> dict:
    """Window features over an arbitrary set of days (Part 2 and Part 3 use the same function)."""
    kumar = ((days.tmax < 30) & (days.tmin > 10) & (days.rh_morning > 32) & (days.rh_evening > 32))
    wet = (days.rain >= 1.0) | (days.hours_rh90 >= 6)
    return {
        "tmax": days.tmax.mean(), "tmin": days.tmin.mean(), "tmean": days.tmean.mean(),
        "rh_morning": days.rh_morning.mean(), "rh_evening": days.rh_evening.mean(),
        "wind": days.wind.mean(), "kt": days.kt.mean(),
        "rain": days.rain.sum(), "rainy_days": int((days.rain >= 2.5).sum()),
        "hours_rh90": days.hours_rh90.mean(),
        "kumar_fav_days": int(kumar.sum()), "kumar_fav_frac": float(kumar.mean()),
        "wet_frac": float(wet.mean()),
        "an_temp": float(np.mean([yan_hunt(t) for t in days.tmean])),
        "n_days": len(days),
    }


def yan_hunt(t: float, card=AN_CARDINAL) -> float:
    """Yan & Hunt (1999) temperature response, 0..1, peak 1 at Topt."""
    tmin, topt, tmax = card
    if t <= tmin or t >= tmax:
        return 0.0
    return ((tmax - t) / (tmax - topt)) * ((t - tmin) / (topt - tmin)) ** ((topt - tmin) / (tmax - topt))


def season_of(month: int) -> str:
    if month in (6, 7, 8, 9):
        return "monsoon"
    if month in (10, 11):
        return "post-monsoon"
    if month in (12, 1, 2):
        return "winter"
    return "summer"


def build_windows(daily: pd.DataFrame, length: int = 14, step: int = 7) -> pd.DataFrame:
    """All `length`-day windows, stepping `step` days, fully inside the data period."""
    rows = []
    idx = daily.index
    for s in range(0, len(idx) - length + 1, step):
        days = daily.iloc[s:s + length]
        end = days.index[-1]
        rows.append({"start": days.index[0], "end": end, "season": season_of(end.month),
                     "year": end.year, **features(days)})
    return pd.DataFrame(rows)


def zstats(windows: pd.DataFrame, cols) -> dict:
    return {c: (windows[c].mean(), windows[c].std(ddof=0)) for c in cols}


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def s_pm(feat: pd.DataFrame, stats: dict) -> np.ndarray:
    """Powdery-mildew score: sigma(sum r_i * z_i), r_i = published correlations."""
    lin = sum(w * (feat[c] - stats[c][0]) / stats[c][1] for c, w in PM_WEIGHTS.items())
    return sigmoid(np.asarray(lin, dtype=float))


def s_an(feat: pd.DataFrame) -> np.ndarray:
    """Anthracnose score: mean daily Yan-Hunt f_T(Tmean) x wet fraction."""
    return np.asarray(feat["an_temp"] * feat["wet_frac"], dtype=float)
