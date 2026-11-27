"""Part 8 - image (v2) + weather fusion, measured on REAL photo dates.

The external Dhaka test photos (new 39, old 45) carry real EXIF capture dates and GPS (Savar, ~8 km from the
DIU weather point, same NASA POWER cell). For each photo: weather of the 14 days before its date -> note and
risk -> WeatherFusion (src/inference.py). Image probabilities = v2 logits (part7) / T, T fitted on that seed's VAL.
Nothing is tuned here; the fusion rules are fixed in advance.

Run:  .venv\\Scripts\\python.exe -I src/part8_weather_fusion.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import CLASSES, DATA, RESULTS
from inference import WeatherFusion
from part1_report import fit_temperature, softmax
from weather_context import env_for, site_from_gps

OUT = RESULTS / "part8"
L = RESULTS / "part7" / "logits"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    wf = WeatherFusion()
    ctx = {}
    for key, folder in (("new39", "test"), ("old45", "test_old45")):
        meta = pd.read_csv(DATA / folder / "metadata.csv")
        rows = []
        for _, r in meta.iterrows():
            site, dkm = site_from_gps(r.latitude, r.longitude)
            e = env_for(site, pd.Timestamp(r.date_taken))
            f, note, note_clip, risk, (spm, san) = e
            rows.append({"file": r.file, "site": site, "km_to_site": round(dkm, 1), "date": r.date_taken,
                         "note": note, "note_clip": note_clip, "risk_an": risk[0], "risk_h": risk[1],
                         "risk_pm": risk[2]})
        ctx[key] = pd.DataFrame(rows)
        ctx[key].to_csv(OUT / f"{key}_weather_context.csv", index=False)

    res, per = [], []
    for seed in (0, 1, 2):
        z = np.load(L / f"densenet121_seed{seed}_plusdhaka_v2.npz", allow_pickle=True)
        T = float(fit_temperature(z["val"], z["y_val"]))
        for key in ("new39", "old45"):
            y = z[f"y_{key}"]
            p5 = softmax(z[key] / T)
            c = ctx[key]
            assert list(c.file) == list(z[f"files_{key}"])
            preds = {}
            for i in range(len(y)):
                out = wf.fuse(p5[i], c.note_clip[i], [c.risk_an[i], c.risk_h[i], c.risk_pm[i]], c.site[i])
                for k, v in out.items():
                    if k.startswith("weather text alone"):
                        preds.setdefault(k, []).append([0, 1, 3][int(np.argmax(v))])  # -> 5-class index
                    else:
                        preds.setdefault(k, []).append(int(np.argmax(v)))
            present = sorted(set(y))
            for k, p in preds.items():
                p = np.array(p)
                f1 = f1_score(y, p, labels=range(len(CLASSES)), average=None, zero_division=0)
                res.append({"seed": seed, "test": key, "input": k, "acc": float((p == y).mean()),
                            "macro_f1": float(f1[present].mean()),
                            **{f"correct_{CLASSES[ci]}": f"{int(((p == y) & (y == ci)).sum())}/{int((y == ci).sum())}"
                               for ci in present}})
                if seed == 1:
                    per.extend({"test": key, "file": c.file[i], "input": k, "true": CLASSES[y[i]],
                                "pred": CLASSES[p[i]]} for i in range(len(y)))
    df = pd.DataFrame(res)
    df.to_csv(OUT / "fusion_results.csv", index=False)
    pd.DataFrame(per).to_csv(OUT / "fusion_predictions_seed1.csv", index=False)
    agg = df.groupby(["test", "input"], sort=False)[["acc", "macro_f1"]].agg(["mean", "std"]).round(3)
    agg.to_csv(OUT / "fusion_mean_std.csv")
    spread = {k: {c: [round(float(v[c].min()), 3), round(float(v[c].max()), 3)] for c in ("risk_an", "risk_h", "risk_pm")}
              for k, v in ctx.items()}
    (OUT / "weather_spread.json").write_text(json.dumps(spread, indent=2))
    pd.set_option("display.width", 250)
    print(df.round(3).to_string(index=False))
    print(agg.to_string())
    print("risk range over the photos:", json.dumps(spread))
    print(ctx["new39"].note.iloc[0])


if __name__ == "__main__":
    main()
