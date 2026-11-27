"""Part 3 - check the weather-disease rules against published Rahuri data (REAL).

Disease index (%) of ber powdery mildew by SMW, More et al. (2022) Fig. 1
(AICRP Arid Zone Fruits, MPKV Rahuri, cv. Chhuhara, scored on FRUIT).
  stated=True  -> value given in the paper's text
  stated=False -> read off the bar chart (+-~2 %), see data/weather/more2022_fig1_digitised.csv
For each observation week w, predictors = weather of the two preceding weeks
(SMW w-2 and w-1) from NASA POWER at 19.38 N 74.64 E.

Outputs in results/part3/.
Run:  .venv\\Scripts\\python.exe -I src/part3_simulator_check.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

from common import RESULTS, WEATHER, seed_everything
from weather import (PM_WEIGHTS, PUBLISHED_R, build_windows, features, load_daily, s_pm, smw,
                     zstats)

OUT = RESULTS / "part3"
DIG = WEATHER / "more2022_fig1_digitised.csv"

# Values from the project brief; '*' (stated) values are in the paper's text.
BRIEF = {
    2018: [(35, 25.0, True), (36, 32.5, False), (37, 27.5, False), (38, 35.5, False), (39, 38.0, True),
           (40, 31.0, False), (41, 25.0, False), (42, 24.5, False), (43, 14.0, False), (44, 10.0, True)],
    2019: [(35, 29.0, True), (36, 58.0, True), (37, 43.0, False), (38, 39.0, False), (39, 33.0, False),
           (40, 29.0, False), (41, 20.0, False), (42, 22.0, False), (43, 15.5, False), (44, 14.0, False),
           (45, 12.0, False), (46, 21.0, False), (47, 10.5, True)],
}
PRED = ["tmin", "rh_morning", "wind", "kt", "rh_evening", "tmax", "rain", "rainy_days"]
LABEL = {"tmin": "Tmin", "rh_morning": "Morning RH (07 LST)", "wind": "Wind speed",
         "kt": "Sunshine proxy (ALLSKY_KT)", "rh_evening": "Evening RH (14 LST)", "tmax": "Tmax",
         "rain": "Rainfall", "rainy_days": "Rainy days (>=2.5 mm)"}


def disease_table() -> pd.DataFrame:
    if not DIG.exists():
        rows = [{"season_year": y, "smw": w, "di_brief": v, "stated_in_text": s}
                for y, obs in BRIEF.items() for w, v, s in obs]
        pd.DataFrame(rows).assign(di_redigitised="").to_csv(DIG, index=False)
    t = pd.read_csv(DIG)
    t["di_redigitised"] = pd.to_numeric(t["di_redigitised"], errors="coerce")
    # Stated-in-text values are exact; otherwise our pixel re-digitisation, else brief read-off.
    t["di"] = np.where(t["stated_in_text"], t["di_brief"], t["di_redigitised"].fillna(t["di_brief"]))
    t["di_source"] = np.where(t["stated_in_text"], "stated in text",
                              np.where(t["di_redigitised"].notna(), "re-digitised (ours)", "brief read-off"))
    return t


def main() -> None:
    seed_everything(0)
    OUT.mkdir(parents=True, exist_ok=True)
    daily = load_daily()
    wk = smw(daily.index)
    daily = daily.join(wk)

    # Weekly SMW aggregates (reported table).
    weekly = daily.groupby(["year", "smw"]).apply(lambda d: pd.Series(features(d)), include_groups=False)
    weekly.to_csv(OUT / "power_weekly_smw.csv")

    # z-score reference = all 14-day windows 2015-2025 (same as Part 2).
    windows = build_windows(daily.drop(columns=["year", "smw"]))
    zs = zstats(windows, PM_WEIGHTS)

    dis = disease_table()
    rows = []
    for r in dis.itertuples():
        days = daily[(daily.year == r.season_year) & daily.smw.isin([r.smw - 2, r.smw - 1])]
        assert len(days) in (14, 15), (r, len(days))
        f = features(days.drop(columns=["year", "smw"]))
        rows.append({"season": f"{r.season_year}-{str(r.season_year + 1)[-2:]}", "season_year": r.season_year,
                     "smw": r.smw, "di": r.di, "di_source": r.di_source, **f})
    obs = pd.DataFrame(rows)
    obs["S_pm"] = s_pm(obs, zs)
    obs.to_csv(OUT / "observations_with_weather.csv", index=False)

    # 1. Correlations vs published.
    cor = []
    for c in PRED:
        r_all, p_all = stats.pearsonr(obs[c], obs["di"])
        per = {}
        for y in (2018, 2019):
            o = obs[obs.season_year == y]
            per[y] = stats.pearsonr(o[c], o["di"])[0]
        pub = PUBLISHED_R[c]
        cor.append({"variable": LABEL[c], "published_r_pooled": pub, "ours_r_pooled": r_all, "ours_p": p_all,
                    "ours_r_2018_19": per[2018], "ours_r_2019_20": per[2019],
                    "sign_agrees": np.sign(r_all) == np.sign(pub), "abs_diff": abs(r_all - pub)})
    for extra, lab in (("S_pm", "S_pm composite score"), ("kumar_fav_frac", "Kumar favourable-day fraction")):
        r_all, p_all = stats.pearsonr(obs[extra], obs["di"])
        cor.append({"variable": lab, "published_r_pooled": np.nan, "ours_r_pooled": r_all, "ours_p": p_all,
                    "ours_r_2018_19": stats.pearsonr(obs[obs.season_year == 2018][extra], obs[obs.season_year == 2018]["di"])[0],
                    "ours_r_2019_20": stats.pearsonr(obs[obs.season_year == 2019][extra], obs[obs.season_year == 2019]["di"])[0],
                    "sign_agrees": np.nan, "abs_diff": np.nan})
    cor = pd.DataFrame(cor)
    cor.to_csv(OUT / "correlations_published_vs_ours.csv", index=False)

    # 2. Leave-one-season-out linear models.
    def ols(train, test, cols):
        X = np.column_stack([np.ones(len(train))] + [train[c] for c in cols])
        beta, *_ = np.linalg.lstsq(X, train["di"].to_numpy(), rcond=None)
        Xt = np.column_stack([np.ones(len(test))] + [test[c] for c in cols])
        return Xt @ beta

    loso = []
    preds = {}
    for name, cols in (("mean of training season (baseline)", []),
                       ("S_pm only (1 predictor)", ["S_pm"]),
                       ("Tmin + morning RH (top-2 published)", ["tmin", "rh_morning"])):
        for tr_y, te_y in ((2018, 2019), (2019, 2018)):
            tr, te = obs[obs.season_year == tr_y], obs[obs.season_year == te_y]
            p = ols(tr, te, cols)
            preds[(name, te_y)] = p
            loso.append({"model": name, "train": f"{tr_y}-{str(tr_y + 1)[-2:]}", "test": f"{te_y}-{str(te_y + 1)[-2:]}",
                         "n_train": len(tr), "n_test": len(te),
                         "MAE": float(np.mean(np.abs(p - te["di"]))),
                         "r": float(stats.pearsonr(p, te["di"])[0]) if cols else np.nan})
    loso = pd.DataFrame(loso)
    loso.to_csv(OUT / "loso_linear.csv", index=False)

    # 3. Plots.
    fig, axes = plt.subplots(1, 2, figsize=(12, 4), sharey=False)
    for ax, y in zip(axes, (2018, 2019)):
        o = obs[obs.season_year == y]
        ax.bar(o.smw, o.di, color=["#2f5d9e" if s == "stated in text" else "#9db4d6" for s in o.di_source],
               label="disease index (%) - published")
        ax.set_xlabel("SMW (observation week)")
        ax.set_ylabel("disease index (%)")
        ax2 = ax.twinx()
        ax2.plot(o.smw, o.S_pm, "o-", c="#c0392b", label="S_pm (weeks w-2, w-1)")
        ax2.plot(o.smw, o.kumar_fav_frac, "s--", c="#e67e22", ms=4, label="Kumar favourable-day fraction")
        ax2.set_ylim(0, 1)
        ax2.set_ylabel("score (0-1)")
        r1 = stats.pearsonr(o.S_pm, o.di)[0]
        ax.set_title(f"{y}-{str(y + 1)[-2:]}  (r(S_pm, DI) = {r1:+.2f}, n = {len(o)})", fontsize=10)
        h1, l1 = ax.get_legend_handles_labels()
        h2, l2 = ax2.get_legend_handles_labels()
        ax.legend(h1 + h2, l1 + l2, fontsize=6, loc="lower left", framealpha=0.9)
    fig.suptitle("Ber powdery mildew at Rahuri (More et al. 2022, fruit) vs powdery-mildew score from NASA POWER "
                 "(dark bars = values stated in text, light = re-digitised from Fig. 1)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "pm_score_vs_published_curve.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4))
    c8 = cor.iloc[:len(PRED)]
    xs = np.arange(len(c8))
    ax.bar(xs - 0.2, c8.published_r_pooled, 0.4, label="published (More et al. 2022, pooled)", color="#7f8c8d")
    ax.bar(xs + 0.2, c8.ours_r_pooled, 0.4, label="ours (NASA POWER, pooled)", color="#2f5d9e")
    ax.axhline(0, c="k", lw=0.8)
    crit = stats.t.ppf(0.975, len(obs) - 2)
    rcrit = crit / np.sqrt(len(obs) - 2 + crit ** 2)
    for v in (rcrit, -rcrit):
        ax.axhline(v, ls=":", c="grey", lw=0.8)
    ax.text(len(c8) - 0.5, rcrit + 0.02, f"|r| = {rcrit:.2f} (p = 0.05, n = {len(obs)})", fontsize=7, ha="right")
    ax.set_xticks(xs, c8.variable, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Pearson r with disease index")
    ax.set_ylim(-1, 1)
    ax.legend(fontsize=8)
    ax.set_title("Weather of two preceding weeks vs PM disease index", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "correlations_published_vs_ours.png", dpi=140)
    plt.close(fig)

    summary = {"n_observations": len(obs), "r_critical_p05": rcrit,
               "di_sources": obs.di_source.value_counts().to_dict(),
               "sign_agreement": f"{int(cor.sign_agrees.iloc[:len(PRED)].astype(bool).sum())}/{len(PRED)}"}
    (OUT / "part3_summary.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    pd.set_option("display.width", 200)
    print(cor.round(3).to_string(index=False))
    print()
    print(loso.round(3).to_string(index=False))
    print(summary)


if __name__ == "__main__":
    main()
