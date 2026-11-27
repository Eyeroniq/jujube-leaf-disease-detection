"""Part 2a - environmental windows, literature scores, field notes (REAL weather).

For each site (diu = Bangladesh image site, PRIMARY; rahuri = sensitivity):
  * all 14-day windows 2015-2025, step 7 days; pool = train/val (window ends 2015-2021)
    or test (ends 2022-2025) - no window is reused across pools;
  * features (src/weather.py), literature scores
        S_pm = sigmoid(sum r_i z_i) (More et al. 2022 correlations as weights; our choice)
        S_an = mean Yan-Hunt f_T(Tmean; 9/26.7/38 C, Salotti et al. 2022) x wet fraction
        S_h  = 1 - max(S_pm, S_an)
    z-scores use the site's own 2015-2025 window distribution;
  * a field note per window (weather words only) + automated leakage guard.
Condition E (SIMULATED dates): one 14-day window ending the day before each candidate
date 2025-10-01 .. 2025-12-08 (estimated collection window, low confidence).

Run:  .venv\\Scripts\\python.exe -I src/part2_env.py
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import RESULTS, seed_everything
from weather import (PM_WEIGHTS, SITE_NAMES, build_windows, features, load_daily, s_an, s_pm,
                     season_of, zstats)

OUT = RESULTS / "part2" / "env"
SITES = ("diu", "rahuri")
MM_CLASSES = ["Anthracnose", "Healthy", "Powdery Mildew"]  # multimodal classes (fixed order)
E_START, E_END = pd.Timestamp("2025-10-01"), pd.Timestamp("2025-12-08")

# Words that would leak the label into the text (class, pathogen, symptom vocabulary).
FORBIDDEN = [
    "anthracnose", "powdery", "mildew", "healthy", "health", "disease", "diseased", "infect", "infection",
    "pathogen", "fung", "colletotrichum", "oidium", "erysiphe", "isariopsis", "insect", "pest", "yellow",
    "yellowing", "chlorosis", "lesion", "spot", "sunken", "white", "powder", "mould", "mold", "sooty",
    "rot", "blight", "symptom", "necrosis", "necrotic", "miner", "damage", "leaf", "lesions", "spore",
]


def sky(kt: float) -> str:
    if kt < 0.40:
        return "mostly cloudy"
    if kt < 0.55:
        return "partly cloudy"
    return "mostly sunny"


def field_note(f: dict) -> str:
    rain = (f"rain on {f['rainy_days']} day{'' if f['rainy_days'] == 1 else 's'} ({f['rain']:.0f} mm)" if f["rainy_days"] > 0
            else f"no rain days ({f['rain']:.0f} mm)")
    return (f"Season: {f['season']}. Past 14 days: mean max temp {f['tmax']:.1f} °C, "
            f"mean min temp {f['tmin']:.1f} °C, morning humidity {f['rh_morning']:.0f} %, "
            f"afternoon humidity {f['rh_evening']:.0f} %, {rain}, "
            f"on average {f['hours_rh90']:.1f} hours per day above 90 % humidity, "
            f"mean wind {f['wind']:.1f} m/s, {sky(f['kt'])}. Cultivar: not recorded.")


def clip_note(f: dict) -> str:
    """Compact form of the same note for the CLIP text tower (full note exceeds its 77-token
    context and would be truncated). Same information, fewer tokens (50-57)."""
    s = {"mostly cloudy": "cloudy", "partly cloudy": "partly cloudy", "mostly sunny": "sunny"}[sky(f["kt"])]
    return (f"{f['season']}. max {f['tmax']:.0f} C, min {f['tmin']:.0f} C, morning humidity "
            f"{f['rh_morning']:.0f}%, afternoon humidity {f['rh_evening']:.0f}%, rain {f['rainy_days']} days "
            f"{f['rain']:.0f} mm, {f['hours_rh90']:.0f} h/day over 90% humidity, wind {f['wind']:.1f} m/s, {s}.")


def leakage_guard(notes) -> None:
    pat = re.compile("|".join(re.escape(w) for w in FORBIDDEN), re.IGNORECASE)
    bad = [n for n in notes if pat.search(n)]
    assert not bad, f"LEAKAGE GUARD: forbidden word in {len(bad)} notes, e.g. {bad[0]!r}"


def scores(df: pd.DataFrame, zs: dict) -> pd.DataFrame:
    df = df.copy()
    df["S_pm"] = s_pm(df, zs)
    df["S_an"] = s_an(df)
    df["S_h"] = 1.0 - np.maximum(df["S_pm"], df["S_an"])
    return df


def condition_e_windows(daily: pd.DataFrame, zs: dict) -> pd.DataFrame:
    rows = []
    for d in pd.date_range(E_START, E_END):
        days = daily.loc[d - pd.Timedelta(days=14): d - pd.Timedelta(days=1)]
        assert len(days) == 14
        rows.append({"sim_date": d, "start": days.index[0], "end": days.index[-1],
                     "season": season_of(d.month), "year": d.year, **features(days)})
    return scores(pd.DataFrame(rows), zs)


def main() -> None:
    seed_everything(0)
    OUT.mkdir(parents=True, exist_ok=True)
    summary = {}
    fig, axes = plt.subplots(len(SITES), 3, figsize=(13, 7), sharey="row")
    for si, site in enumerate(SITES):
        daily = load_daily(site)
        w = build_windows(daily)
        zs = zstats(w, PM_WEIGHTS)
        w = scores(w, zs)
        w["pool"] = np.where(w["end"].dt.year <= 2021, "trainval", "test")
        w["note"] = [field_note(r) for r in w.to_dict("records")]
        w["note_clip"] = [clip_note(r) for r in w.to_dict("records")]
        w.insert(0, "window_id", [f"{site}_{i:04d}" for i in range(len(w))])
        e = condition_e_windows(daily, zs)
        e["note"] = [field_note(r) for r in e.to_dict("records")]
        e["note_clip"] = [clip_note(r) for r in e.to_dict("records")]
        e.insert(0, "window_id", [f"{site}_E_{d:%Y%m%d}" for d in e["sim_date"]])
        leakage_guard(list(w["note"]) + list(e["note"]) + list(w["note_clip"]) + list(e["note_clip"]))
        w.to_csv(OUT / f"{site}_windows.csv", index=False)
        e.to_csv(OUT / f"{site}_conditionE_SIMULATED_dates_windows.csv", index=False)
        (OUT / f"{site}_zstats.json").write_text(json.dumps({k: list(v) for k, v in zs.items()}, indent=2))

        order = ["monsoon", "post-monsoon", "winter", "summer"]
        by = w.groupby("season")[["S_pm", "S_an", "S_h", "kumar_fav_frac"]].mean().loc[order]
        summary[site] = {"n_windows": len(w), "pool_sizes": w["pool"].value_counts().to_dict(),
                         "season_means": by.round(3).to_dict(),
                         "top_season_S_pm": by["S_pm"].idxmax(), "top_season_S_an": by["S_an"].idxmax()}
        for ai, sc in enumerate(["S_pm", "S_an", "S_h"]):
            ax = axes[si, ai]
            data = [w.loc[w.season == s, sc] for s in order]
            ax.boxplot(data, tick_labels=order, showfliers=False)
            ax.set_title(f"{sc} - {SITE_NAMES[site].split(' (')[0]}", fontsize=9)
            ax.tick_params(labelsize=8)
            ax.set_ylim(0, 1)
    fig.suptitle("Literature-rule scores of real 14-day NASA POWER windows (2015-2025) by season", fontsize=11)
    fig.tight_layout()
    fig.savefig(OUT / "scores_by_season.png", dpi=140)
    plt.close(fig)

    # Collection-window context panel (DIU): Oct 1 - Dec 8 2025 vs same calendar days 2015-2024.
    daily = load_daily("diu")
    zs = {k: tuple(v) for k, v in json.loads((OUT / "diu_zstats.json").read_text()).items()}
    e = pd.read_csv(OUT / "diu_conditionE_SIMULATED_dates_windows.csv", parse_dates=["sim_date"])
    clim = []
    for y in range(2015, 2025):
        for d in pd.date_range(f"{y}-10-01", f"{y}-12-08"):
            days = daily.loc[d - pd.Timedelta(days=14): d - pd.Timedelta(days=1)]
            f = features(days)
            clim.append({"year": y, "doy_key": d.strftime("%m-%d"), **f})
    clim = scores(pd.DataFrame(clim), zs)
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8))
    for ax, sc in zip(axes, ["S_pm", "S_an", "kumar_fav_frac"]):
        g = clim.groupby("doy_key")[sc]
        keys = [d.strftime("%m-%d") for d in e["sim_date"]]
        lo, med, hi = g.quantile(0.1).loc[keys], g.median().loc[keys], g.quantile(0.9).loc[keys]
        ax.fill_between(e["sim_date"], lo, hi, color="#c8d6ea", label="2015-2024 10-90 %")
        ax.plot(e["sim_date"], med, c="#7f8c8d", lw=1, label="2015-2024 median")
        ax.plot(e["sim_date"], e[sc], c="#c0392b", lw=2, label="2025 (real)")
        ax.set_ylim(0, 1)
        ax.set_title(sc, fontsize=10)
        ax.tick_params(axis="x", labelsize=7, rotation=30)
        ax.legend(fontsize=7)
    fig.suptitle("DIU Dhaka, real NASA POWER weather of the 14 days before each date in the ESTIMATED collection "
                 "window (1 Oct - 8 Dec 2025; low-confidence visual estimate) - descriptive context only", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "diu_collection_window_context.png", dpi=140)
    plt.close(fig)
    summary["diu_collection_window_2025"] = {
        "S_pm_mean": float(e["S_pm"].mean()), "S_an_mean": float(e["S_an"].mean()),
        "kumar_mean": float(e["kumar_fav_frac"].mean()),
        "S_pm_clim_median": float(clim["S_pm"].median()), "S_an_clim_median": float(clim["S_an"].median()),
        "by_month_2025": e.assign(m=e.sim_date.dt.month).groupby("m")[["S_pm", "S_an", "S_h"]].mean().round(3).to_dict(),
    }
    (OUT / "env_summary.json").write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")
    print(json.dumps(summary, indent=2, default=str))
    print("example note:", pd.read_csv(OUT / "diu_windows.csv")["note"].iloc[200])


if __name__ == "__main__":
    main()
