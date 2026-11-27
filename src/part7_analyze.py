"""Part 7b - old vs v2 over 3 seeds, and a validation-fitted class-bias correction for v2.

Class bias ("v2+bias"): a per-class offset added to the logits, fitted ONLY on that seed's validation data
(original VAL + Dhaka XVAL), by coordinate ascent maximising mean(macro-F1 VAL, macro-F1 XVAL)
(Healthy fixed at 0; grid -1.5..1.5 step 0.1; 3 passes; an offset is kept only if it improves the score by
> 0.002). Motivation: v2 confused some anthracnose with yellow leaf; the correction is generic (all 5 classes)
and never sees a test image. The external test sets are scored once for each variant.

Run after part7_logits.py for every (seed, model):  .venv\\Scripts\\python.exe -I src/part7_analyze.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

from common import CLASSES, RESULTS

L = RESULTS / "part7" / "logits"
OUT = RESULTS / "part7"
GRID = np.round(np.arange(-1.5, 1.51, 0.1), 2)
HEALTHY = CLASSES.index("Healthy")


def mf1(y, z):
    return f1_score(y, z.argmax(1), average="macro", labels=range(len(CLASSES)), zero_division=0)


def fit_bias(r) -> np.ndarray:
    b = np.zeros(len(CLASSES))
    score = lambda bb: (mf1(r["y_val"], r["val"] + bb) + mf1(r["y_xval"], r["xval"] + bb)) / 2
    best = score(b)
    for _ in range(3):
        for c in range(len(CLASSES)):
            if c == HEALTHY:
                continue
            for v in GRID:
                bb = b.copy()
                bb[c] = v
                s = score(bb)
                if s > best + 0.002:
                    best, b = s, bb
    return b


def ext_metrics(y, z, prefix):
    pred = z.argmax(1)
    present = sorted(set(y))
    f1 = f1_score(y, pred, labels=range(len(CLASSES)), average=None, zero_division=0)
    out = {f"{prefix}_acc": float((pred == y).mean()), f"{prefix}_macro_f1": float(np.mean(f1[present]))}
    for c in present:
        out[f"{prefix}_correct_{CLASSES[c]}"] = f"{int(((pred == y) & (y == c)).sum())}/{int((y == c).sum())}"
    out[f"{prefix}_anthracnose_as_yellow"] = int(((y == 0) & (pred == CLASSES.index("Yellow Leaf"))).sum())
    return out


def main() -> None:
    rows, biases = [], {}
    for seed in (0, 1, 2):
        for model, suffix in (("old", ""), ("v2", "_plusdhaka_v2")):
            f = L / f"densenet121_seed{seed}{suffix}.npz"
            if not f.exists():
                continue
            r = dict(np.load(f, allow_pickle=True))
            variants = [(model, np.zeros(len(CLASSES)))]
            if model == "v2":
                b = fit_bias(r)
                biases[f"seed{seed}"] = dict(zip(CLASSES, b.round(2).tolist()))
                variants.append(("v2+bias", b))
            for name, b in variants:
                row = {"model": name, "seed": seed,
                       "orig_test_acc": float(((r["test"] + b).argmax(1) == r["y_test"]).mean()),
                       "orig_test_macro_f1": mf1(r["y_test"], r["test"] + b),
                       "orig_test_leafcrop_acc": float(((r["test_crop"] + b).argmax(1) == r["y_test"]).mean()),
                       "val_macro_f1": mf1(r["y_val"], r["val"] + b)}
                if "xval" in r:
                    row["dhaka_val_macro_f1"] = mf1(r["y_xval"], r["xval"] + b)
                row |= ext_metrics(r["y_new39"], r["new39"] + b, "new39")
                row |= ext_metrics(r["y_old45"], r["old45"] + b, "old45")
                rows.append(row)
    df = pd.DataFrame(rows)
    OUT.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT / "seeds_comparison.csv", index=False)
    num = [c for c in df.select_dtypes("number").columns if c != "seed"]
    agg = df.groupby("model", sort=False)[num].agg(["mean", "std"])
    agg.to_csv(OUT / "seeds_mean_std.csv")
    (OUT / "class_bias.json").write_text(json.dumps(biases, indent=2))
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print(df.round(3).to_string(index=False))
    print(agg.round(3).T.to_string())
    print(json.dumps(biases, indent=2))


if __name__ == "__main__":
    main()
