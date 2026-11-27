"""Weather context for one photo: date + place -> real NASA POWER weather of the 14 days before -> text note
and literature risk scores. Also reads the date and GPS from a photo's EXIF and maps GPS to a weather site.
Shared by the app and src/part8_weather_fusion.py.
"""
from __future__ import annotations

import json
import math
import sys
from datetime import datetime
from functools import lru_cache
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
from PIL import Image

from common import RESULTS

SITE_LATLON = {"diu": (23.88, 90.32), "rahuri": (19.38, 74.64)}
MAX_SITE_KM = 50  # POWER cells are ~50 km; farther than this, the site's weather is not the photo's weather


@lru_cache(maxsize=2)
def daily(site: str) -> pd.DataFrame:
    from weather import load_daily
    return load_daily(site)


def env_for(site: str, d: pd.Timestamp):
    """(features, field note, CLIP note, risk [Anthracnose, Healthy, Powdery Mildew], (S_pm, S_an)) or None."""
    from part2_env import clip_note, field_note
    from weather import features, s_an, s_pm, season_of
    d = pd.Timestamp(d).normalize()
    days = daily(site).loc[d - pd.Timedelta(days=14): d - pd.Timedelta(days=1)]
    if len(days) < 14:
        return None
    f = {"season": season_of(d.month), **features(days)}
    zs = {k: tuple(v) for k, v in json.loads((RESULTS / "part2" / "env" / f"{site}_zstats.json").read_text()).items()}
    fd = pd.DataFrame([f])
    spm, san = float(s_pm(fd, zs)[0]), float(s_an(fd)[0])
    risk = [san, 1 - max(spm, san), spm]
    return f, field_note(f), clip_note(f), risk, (spm, san)


def km(a, b) -> float:
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 6371 * 2 * math.asin(math.sqrt(h))


def site_from_gps(lat, lon):
    """Nearest weather site within MAX_SITE_KM, else None. Returns (site, distance_km)."""
    if lat is None or lon is None:
        return None, None
    s, d = min(((s, km((lat, lon), ll)) for s, ll in SITE_LATLON.items()), key=lambda t: t[1])
    return (s if d <= MAX_SITE_KM else None), d


def exif_date_gps(img: Image.Image):
    """(datetime or None, lat or None, lon or None) from EXIF (call on the image before converting it)."""
    try:
        ex = img.getexif()
    except Exception:
        return None, None, None
    s = ex.get_ifd(0x8769).get(36867) or ex.get(306)
    try:
        dt = datetime.strptime(str(s).strip(), "%Y:%m:%d %H:%M:%S")
    except Exception:
        dt = None
    lat = lon = None
    g = ex.get_ifd(0x8825)
    try:
        if g and 2 in g and 4 in g:
            dms = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
            lat = dms(g[2]) * (-1 if g.get(1) == "S" else 1)
            lon = dms(g[4]) * (-1 if g.get(3) == "W" else 1)
            if abs(lat) < 1e-6 and abs(lon) < 1e-6:
                lat = lon = None
    except Exception:
        lat = lon = None
    return dt, lat, lon
