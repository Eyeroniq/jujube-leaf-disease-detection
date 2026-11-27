"""Part 6d - old model (densenet121 seed 0) vs model trained with extra Dhaka images, on
  (a) the original dataset's seed-0 TEST split (same images for both models),
  (b) the new independent 39-image Dhaka test set (leaf-cropped),
  (c) the retired 45-image Dhaka test set (leaf-cropped; 14 of its leaves are in the original data).
Run after part5_external_test.py for each variant. Writes results/part6/comparison.csv.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np, pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from common import CLASSES, RESULTS

P1, P5 = RESULTS / "part1" / "runs", RESULTS / "part5"
rows = []
MODELS_ = (("old", "densenet121_seed0", "base"), ("v1 +Dhaka", "densenet121_seed0_plusdhaka", "plusdhaka"),
           ("v2 +Dhaka, Dhaka val", "densenet121_seed0_plusdhaka_v2", "plusdhaka_v2"))
for name, tag, pref in MODELS_:
    if not (P1 / f"{tag}.npz").exists():
        continue
    r = np.load(P1 / f"{tag}.npz")
    yp, yt = r["test_logits"].argmax(1), r["y_test"]
    f1 = f1_score(yt, yp, average=None, labels=range(len(CLASSES)))
    rows.append({"model": name, "eval": "original test split (seed 0)", "n": len(yt),
                 "accuracy": accuracy_score(yt, yp), "macro_f1": f1_score(yt, yp, average="macro"),
                 **{f"f1_{c}": v for c, v in zip(CLASSES, f1)}})
    for ev, folder in (("new 39 Dhaka test (independent)", "leafcrop"), ("old 45 Dhaka test", "leafcrop_test_old45")):
        v = pref + "_" + folder
        d = pd.read_csv(P5 / v / "test_predictions.csv")
        f1 = f1_score(d.true, d.pred, average=None, labels=CLASSES, zero_division=0)
        rows.append({"model": name, "eval": ev, "n": len(d), "accuracy": float(d.correct.mean()),
                     "macro_f1": float(np.mean([x for c, x in zip(CLASSES, f1) if c in set(d.true)])),
                     **{f"f1_{c}": x for c, x in zip(CLASSES, f1) if c in set(d.true)},
                     **{f"recall_{c}": float(d[d.true == c].correct.mean()) for c in sorted(set(d.true))}})
out = pd.DataFrame(rows)
out.to_csv(RESULTS / "part6" / "comparison.csv", index=False)
pd.set_option("display.width", 250)
print(out.round(3).to_string(index=False))
