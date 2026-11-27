"""Part 4 - the owner's farm photos (REAL, out-of-distribution).

"What happens when the disease is not in the training data": the orchard disease
(black/mouldy leaf spot or sooty mould, pathogen NOT confirmed) is not one of the five
training classes. For every photo in data/farm/:
  * Part 1 selected model (5 classes) - calibrated probabilities, Grad-CAM, unknown flag;
  * Part 2 image-only model (3 classes) - probabilities, unknown flag.
Thresholds are fixed beforehand from in-distribution validation / out-of-fold data
(95 % of in-distribution images kept); nothing is tuned on farm photos.

Run:  .venv\\Scripts\\python.exe -I src/part4_farm.py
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
from PIL import Image, ImageOps

from common import CLASSES, FARM, RESULTS, seed_everything
from inference import (ART, MM_CLASSES, FiveClass, build_app_artifacts, build_five_class_calibration,
                       load_three_class)

OUT = RESULTS / "part4"
EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def main() -> None:
    seed_everything(0)
    OUT.mkdir(parents=True, exist_ok=True)
    cal = build_five_class_calibration()
    if not (ART / "mm_heads_SIMULATED.pkl").exists():
        build_app_artifacts()
    print("5-class calibration:", cal, flush=True)
    files = sorted(p for p in FARM.rglob("*") if p.suffix.lower() in EXT)
    status = {"n_farm_photos": len(files), "five_class_calibration": cal}
    if not files:
        status["note"] = ("No farm photos found in data/farm/. Add photos (jpg/png) and rerun this script; "
                          "no other part depends on them.")
        (OUT / "part4_status.json").write_text(json.dumps(status, indent=2))
        print(status["note"])
        return
    five = FiveClass()
    three = load_three_class()
    rows, cams = [], []
    for f in files:
        img = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
        r5 = five.predict(img, cam=True)
        # 3-class image-only head (text is irrelevant for image-only; dummy inputs for the other heads).
        r3 = three(img, "summer. max 30 C, min 20 C, morning humidity 70%, afternoon humidity 40%, rain 0 days 0 mm, "
                        "0 h/day over 90% humidity, wind 2.0 m/s, sunny.", [1, 1, 1], "diu")
        p3 = r3["image-only"]
        rows.append({"file": f.name, **{f"p5_{c}": r5["probs"][c] for c in CLASSES}, "pred5": r5["pred"],
                     "max5": r5["max_prob"], "unknown5": r5["unknown"],
                     **{f"p3_{c}": float(v) for c, v in zip(MM_CLASSES, p3)}, "pred3": MM_CLASSES[int(np.argmax(p3))],
                     "max3": float(np.max(p3)), "unknown3": r3["image_unknown"]})
        cams.append((f.name, r5))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / "farm_predictions.csv", index=False)
    status.update({"rejected_5class": int(df.unknown5.sum()), "rejected_3class": int(df.unknown3.sum()),
                   "pred5_counts": df.pred5.value_counts().to_dict(), "pred3_counts": df.pred3.value_counts().to_dict()})
    (OUT / "part4_status.json").write_text(json.dumps(status, indent=2, default=str))

    from pytorch_grad_cam.utils.image import show_cam_on_image
    n = len(cams)
    fig, axes = plt.subplots(n, 3, figsize=(10, 3.1 * n))
    axes = np.atleast_2d(axes)
    for i, (name, r5) in enumerate(cams):
        axes[i, 0].imshow(r5["rgb224"])
        axes[i, 0].set_title(name[:30], fontsize=7)
        axes[i, 1].imshow(show_cam_on_image(r5["rgb224"], r5["cam"], use_rgb=True))
        flag = "UNKNOWN (below tau)" if r5["unknown"] else "accepted"
        axes[i, 1].set_title(f"5-class: {r5['pred']} {r5['max_prob']:.2f} - {flag}", fontsize=7,
                             color="#c0392b" if r5["unknown"] else "black")
        pr = sorted(r5["probs"].items(), key=lambda kv: -kv[1])
        axes[i, 2].barh([k for k, _ in pr][::-1], [v for _, v in pr][::-1], color="#2f5d9e")
        axes[i, 2].axvline(r5["tau"], color="#c0392b", ls="--", lw=1)
        axes[i, 2].set_xlim(0, 1)
        axes[i, 2].tick_params(labelsize=7)
        for a in axes[i, :2]:
            a.axis("off")
    fig.suptitle("Part 4 - farm photos (REAL, out-of-distribution; pathogen unconfirmed). Dashed line = unknown "
                 f"threshold tau = {cal['tau']:.2f} (from validation, not farm photos)", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT / "farm_predictions_gradcam.png", dpi=120)
    plt.close(fig)
    print(df[["file", "pred5", "max5", "unknown5", "pred3", "max3", "unknown3"]].to_string(index=False))


if __name__ == "__main__":
    main()
