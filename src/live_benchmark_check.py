"""LIVE proof of the Part 1 image-model benchmark, for showing in a terminal.

  1. Prints the saved benchmark (7 models x 3 seeds) from results/part1/benchmark.csv and selection.json.
  2. Lists the saved trained-model files (checkpoints) with size and date.
  3. Re-tests the 4 fine-tuned CNNs LIVE: loads each saved checkpoint, runs it on the real test images of that
     seed's split, prints accuracy and macro-F1, and compares with the number saved during training.
     ViT-B/16 and CLIP (frozen / zero-shot) are re-scored from their saved test predictions.
  4. --show-log prints DenseNet-121's epoch-by-epoch training log.

Run:  .venv\\Scripts\\python.exe -I src/live_benchmark_check.py [--seeds 0 1 2] [--show-log]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, f1_score

from common import CLASSES, RESULTS
from data import get_split, labels_of

P1 = RESULTS / "part1"
CNNS = ["densenet121", "resnet50", "efficientnet_b0", "mobilenetv3_large"]
FROZEN = ["vit_b16_frozen_lr", "clip_b32_linear", "clip_b32_zeroshot"]
NAMES = {"densenet121": "DenseNet-121", "resnet50": "ResNet-50", "efficientnet_b0": "EfficientNet-B0",
         "mobilenetv3_large": "MobileNetV3-Large", "vit_b16_frozen_lr": "ViT-B/16 (frozen + LR)",
         "clip_b32_linear": "CLIP ViT-B/32 (linear probe)", "clip_b32_zeroshot": "CLIP ViT-B/32 (zero-shot)"}


def line(t=""):
    print(t, flush=True)


def banner(t):
    line()
    line("=" * 96)
    line(t)
    line("=" * 96)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0], choices=(0, 1, 2))
    ap.add_argument("--show-log", action="store_true")
    a = ap.parse_args()
    for s in (sys.stdout,):
        try:
            s.reconfigure(encoding="utf-8")
        except Exception:
            pass
    torch.set_num_threads(8)
    per = pd.read_csv(P1 / "per_run_metrics.csv")

    banner("1) SAVED BENCHMARK - 7 image-only models x 3 seeds (results/part1/benchmark.csv)")
    b = pd.read_csv(P1 / "benchmark.csv")
    b["_v"] = b.val_macro_f1.str.split(" ").str[0].astype(float)
    b = b.sort_values("_v", ascending=False)
    t = b[["model", "val_macro_f1", "test_acc", "test_macro_f1", "test_macro_auc", "params_M"]].copy()
    t.columns = ["model", "VAL macro-F1", "TEST accuracy", "TEST macro-F1", "TEST AUC", "params (M)"]
    t.insert(0, "rank", range(1, len(t) + 1))
    pd.set_option("display.width", 200)
    line(t.to_string(index=False))
    sel = json.loads((P1 / "selection.json").read_text())
    line(f"\nSelected model: {NAMES[sel['selected_model']]}   rule: {sel['selection_rule']}")

    banner("2) SAVED TRAINED MODELS ON DISK (results/part1/checkpoints)")
    for f in sorted((P1 / "checkpoints").glob("*_seed[0-9].pt")):
        line(f"  {f.name:32s} {f.stat().st_size / 1e6:7.1f} MB   written "
             f"{datetime.fromtimestamp(f.stat().st_mtime):%Y-%m-%d %H:%M}")

    banner(f"3) LIVE RE-TEST on the real test images (seeds {', '.join(map(str, a.seeds))})")
    from part1_finetune import build, predict
    rows = []
    for seed in a.seeds:
        m = get_split(seed)
        te = m[m.split == "test"]
        paths, y = list(te.path), labels_of(te)
        line(f"\nseed {seed}: {len(paths)} test images "
             f"({', '.join(f'{c} {int((y == i).sum())}' for i, c in enumerate(CLASSES))})")
        for name in CNNS:
            t0 = time.time()
            model = build(name, pretrained=False)
            model.load_state_dict(torch.load(P1 / "checkpoints" / f"{name}_seed{seed}.pt", weights_only=True))
            with torch.no_grad():
                pred = predict(model, paths).argmax(1)
            acc, f1 = accuracy_score(y, pred), f1_score(y, pred, average="macro")
            saved = per[(per.model == name) & (per.seed == seed) & (per.split == "test")].iloc[0]
            ok = abs(acc - saved.acc) < 1e-6 and abs(f1 - saved.macro_f1) < 1e-6
            line(f"  {NAMES[name]:22s} live accuracy {acc:.3f}  macro-F1 {f1:.3f} | saved {saved.acc:.3f} / "
                 f"{saved.macro_f1:.3f}  {'MATCH' if ok else 'DIFFERENT'}   ({time.time() - t0:.0f}s)")
            rows.append({"seed": seed, "model": NAMES[name], "acc": acc, "macro_f1": f1, "match": ok})
        for name in FROZEN:
            r = np.load(P1 / "runs" / f"{name}_seed{seed}.npz")
            pred = r["test_logits"].argmax(1)
            acc, f1 = accuracy_score(r["y_test"], pred), f1_score(r["y_test"], pred, average="macro")
            line(f"  {NAMES[name]:22s} accuracy {acc:.3f}  macro-F1 {f1:.3f}   (re-scored from saved test predictions)")
            rows.append({"seed": seed, "model": NAMES[name], "acc": acc, "macro_f1": f1, "match": None})

    banner("RESULT")
    d = pd.DataFrame(rows).groupby("model", sort=False)[["acc", "macro_f1"]].mean().sort_values("macro_f1",
                                                                                                ascending=False)
    line(d.round(3).to_string())
    best = d.index[0]
    n_live = sum(r["match"] is not None for r in rows)
    n_ok = sum(bool(r["match"]) for r in rows)
    line(f"\nBest test macro-F1: {best}.  Live re-test matched the saved results for {n_ok}/{n_live} trained models.")

    if a.show_log:
        banner("4) TRAINING LOG - DenseNet-121 seed 0 (results/part1/logs/densenet121_seed0.log)")
        for l in (P1 / "logs" / "densenet121_seed0.log").read_text(encoding="utf-8", errors="ignore").splitlines():
            if l.startswith("[densenet121"):
                line("  " + l)
                time.sleep(0.15)


if __name__ == "__main__":
    main()
