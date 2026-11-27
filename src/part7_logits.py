"""Part 7a - dump raw logits of one checkpoint on every evaluation set (for the 3-seed comparison).

Sets (all saved to results/part7/logits/<tag>.npz):
  val, test     - the original dataset's VAL/TEST split for this seed (copied from the run's npz)
  xval          - the Dhaka validation leaf groups for this seed (v2 runs only; same split as training)
  test_crop     - the original TEST split, leaf-cropped (to check the app's leaf crop on dataset-style photos)
  new39, old45  - the external Dhaka test sets (data/test, data/test_old45), leaf-cropped
Nothing here is used for training.

Run:  .venv\\Scripts\\python.exe -I src/part7_logits.py --seed 1 --suffix _plusdhaka_v2
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from common import CLASSES, CLEAN, DATA, RESULTS, ROOT
from data import get_split, labels_of
from inference import FiveClass
from leafcrop import crop_leaf

OUT = RESULTS / "part7" / "logits"
LABEL_MAP = {"anthracnose": "Anthracnose", "powdery_mildew": "Powdery Mildew", "healthy": "Healthy"}


def logits_of(five: FiveClass, imgs) -> np.ndarray:
    out = []
    for im in imgs:
        with torch.no_grad():
            out.append(five.model(five.tensor(im))[0].numpy())
    return np.stack(out)


def load(p: Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(p)).convert("RGB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--suffix", default="")
    ap.add_argument("--xval-frac", type=float, default=0.15)
    a = ap.parse_args()
    torch.set_num_threads(4)
    five = FiveClass(a.suffix, seed=a.seed)
    tag = f"{five.name}_seed{a.seed}{a.suffix}"
    r = np.load(RESULTS / "part1" / "runs" / f"{tag}.npz")
    res = {"val": r["val_logits"], "y_val": r["y_val"], "test": r["test_logits"], "y_test": r["y_test"]}

    m = get_split(a.seed)
    te = m.iloc[r["test_idx"]]  # original rows come first in training (extra rows were appended)
    assert (labels_of(te) == r["y_test"]).all(), "test split mismatch"
    res["test_crop"] = logits_of(five, (crop_leaf(load(ROOT / p))[0] for p in te.path))

    if a.suffix.endswith("_v2"):
        from sklearn.model_selection import train_test_split
        ex = pd.read_csv(CLEAN / "extra_train_dhaka.csv")
        grp = ex.groupby("leaf_group")["class"].first()
        _, g_val = train_test_split(grp.index, test_size=a.xval_frac, stratify=grp.values, random_state=a.seed)
        xv = ex[ex.leaf_group.isin(set(g_val))]
        res["xval"] = logits_of(five, (load(ROOT / p) for p in xv.path))  # already 224 leaf crops
        res["y_xval"] = labels_of(xv)

    for key, folder in (("new39", "test"), ("old45", "test_old45")):
        meta = pd.read_csv(DATA / folder / "metadata.csv")
        res[key] = logits_of(five, (crop_leaf(load(DATA / folder / f))[0] for f in meta.file))
        res[f"y_{key}"] = np.array([CLASSES.index(LABEL_MAP[l]) for l in meta.label])
        res[f"files_{key}"] = meta.file.to_numpy()

    OUT.mkdir(parents=True, exist_ok=True)
    np.savez(OUT / f"{tag}.npz", **res)
    print(tag, {k: v.shape for k, v in res.items() if not k.startswith(("y_", "files_"))}, flush=True)


if __name__ == "__main__":
    main()
