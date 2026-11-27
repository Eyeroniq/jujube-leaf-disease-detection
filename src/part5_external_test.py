"""Part 5 - external labelled test set (REAL, independent download).

Images in data/test/<label>/ with data/test/metadata.csv (label, date_taken, latitude, longitude, source).
Source: Mendeley Data 58py9f3nsy v1 (CC BY 4.0), 15 Anthracnose / 15 Powdery Mildew / 15 Healthy,
every image with EXIF capture date and GPS. Nothing here is used for training or tuning.

Steps
  1. Overlap check: each test image vs every training-manifest image (pHash on the 224 crop and on a
     224x224 squash, plus cosine similarity of the selected model's pooled features). Pairs above the
     thresholds are listed in overlap_candidates.csv for human review; metrics are reported with and
     without them.
  2. Part 1 selected 5-class model (seed 0, temperature-scaled, unknown flag tau from VAL).
  3. Metrics on the 3 labelled classes: accuracy, per-class recall, confusion matrix (5 predicted classes).

Run:  .venv\\Scripts\\python.exe -I src/part5_external_test.py
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import imagehash
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageOps

from common import CLASSES, CLEAN, DATA, RESULTS, ROOT, seed_everything
from inference import FiveClass, build_five_class_calibration, to_224
from leafcrop import crop_leaf

TEST = DATA / "test"
OUT = RESULTS / "part5"
LABEL_MAP = {"anthracnose": "Anthracnose", "powdery_mildew": "Powdery Mildew", "healthy": "Healthy"}
PHASH_FLAG = 10      # hamming distance (64-bit) at or below this -> review
COS_FLAG = 0.95      # feature cosine at or above this -> review


def load(p: Path) -> Image.Image:
    return ImageOps.exif_transpose(Image.open(p)).convert("RGB")


def pooled(five: FiveClass, img: Image.Image) -> np.ndarray:
    x = five.tensor(img)
    with torch.no_grad():
        f = five.model.forward_head(five.model.forward_features(x), pre_logits=True)[0].numpy()
    return f / (np.linalg.norm(f) + 1e-12)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-suffix", default="")
    ap.add_argument("--leafcrop", action="store_true")
    ap.add_argument("--test-dir", default="test", help="folder under data/ with <label>/ images and metadata.csv")
    args = ap.parse_args()
    seed_everything(0)
    global TEST
    TEST = DATA / args.test_dir
    variant = (args.model_suffix.strip("_") or "base") + ("_leafcrop" if args.leafcrop else "") +         ("" if args.test_dir == "test" else f"_{args.test_dir}")
    out = OUT / variant
    out.mkdir(parents=True, exist_ok=True)
    meta = pd.read_csv(TEST / "metadata.csv")
    meta["true"] = meta["label"].map(LABEL_MAP)
    cal = build_five_class_calibration() if not args.model_suffix else None
    five = FiveClass(args.model_suffix)
    if cal is None:
        cal = {"temperature": five.T, "tau": five.tau, "rule": "from this run's seed-0 VAL logits"}
    print(f"model {five.name}  T={five.T:.3f}  tau={five.tau:.3f}  test images={len(meta)}", flush=True)

    # --- training-set features / hashes ------------------------------------------------------
    man = pd.read_csv(CLEAN / "manifest.csv")
    man = man[man["excluded"].astype(str) != "True"].reset_index(drop=True)
    tr_bits = np.array([imagehash.hex_to_hash(h).hash.flatten() for h in man["phash"]], dtype=np.uint8)
    tr_feat = np.stack([pooled(five, load(ROOT / p)) for p in man["path"]])

    rows, overlaps = [], []
    for _, r in meta.iterrows():
        img = load(TEST / r["file"])
        if args.leafcrop:
            img, _ = crop_leaf(img)
        res = five.predict(img, cam=False)
        f = pooled(five, img)
        cos = tr_feat @ f
        hs = []
        for v in (to_224(img), img.resize((224, 224), Image.BICUBIC)):
            b = imagehash.phash(v).hash.flatten().astype(np.uint8)
            hs.append((tr_bits != b).sum(1))
        ham = np.minimum(*hs)
        j_cos, j_ham = int(cos.argmax()), int(ham.argmin())
        flag = bool(cos[j_cos] >= COS_FLAG or ham[j_ham] <= PHASH_FLAG)
        if flag:
            overlaps.append({"test_file": r["file"], "nearest_train_by_feature": man.path[j_cos],
                             "cosine": float(cos[j_cos]), "nearest_train_by_phash": man.path[j_ham],
                             "hamming": int(ham[j_ham]), "train_class": man["class"][j_cos]})
        rows.append({"file": r["file"], "true": r["true"], "pred": res["pred"], "correct": res["pred"] == r["true"],
                     "max_prob": res["max_prob"], "unknown": res["unknown"],
                     **{f"p_{c}": res["probs"][c] for c in CLASSES},
                     "date_taken": r["date_taken"], "latitude": r["latitude"], "longitude": r["longitude"],
                     "nearest_train_cosine": float(cos[j_cos]), "nearest_train_hamming": int(ham[j_ham]),
                     "overlap_flag": flag})
    df = pd.DataFrame(rows)
    df.to_csv(out / "test_predictions.csv", index=False)
    pd.DataFrame(overlaps, columns=["test_file", "nearest_train_by_feature", "cosine", "nearest_train_by_phash",
                                    "hamming", "train_class"]).to_csv(out / "overlap_candidates.csv", index=False)

    def metrics(d: pd.DataFrame) -> dict:
        if d.empty:
            return {"n": 0}
        m = {"n": len(d), "accuracy": float(d.correct.mean()),
             "accepted_n": int((~d.unknown).sum()),
             "accuracy_on_accepted": float(d[~d.unknown].correct.mean()) if (~d.unknown).any() else None}
        for c in LABEL_MAP.values():
            s = d[d.true == c]
            m[f"recall_{c}"] = float(s.correct.mean()) if len(s) else None
        return m

    true_classes = list(LABEL_MAP.values())
    cm = pd.crosstab(pd.Categorical(df.true, true_classes), pd.Categorical(df.pred, CLASSES),
                     rownames=["true"], colnames=["pred"], dropna=False)
    cm.to_csv(out / "confusion_matrix.csv")
    summary = {"model": five.name + args.model_suffix, "variant": variant, "calibration": cal, "all": metrics(df),
               "without_overlap_flagged": metrics(df[~df.overlap_flag]),
               "n_overlap_flagged": int(df.overlap_flag.sum()),
               "overlap_rule": f"cosine >= {COS_FLAG} or pHash hamming <= {PHASH_FLAG} vs any training image",
               "source": "Mendeley Data 58py9f3nsy v1, CC BY 4.0"}
    (out / "test_summary.json").write_text(json.dumps(summary, indent=2, default=str))

    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    ax.imshow(cm.values, cmap="Blues")
    ax.set_xticks(range(len(CLASSES)), CLASSES, rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(len(true_classes)), true_classes, fontsize=8)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, int(cm.values[i, j]), ha="center", va="center", fontsize=9,
                    color="white" if cm.values[i, j] > cm.values.max() / 2 else "black")
    ax.set_xlabel("predicted")
    ax.set_ylabel("true")
    ax.set_title(f"{variant}: external test (n={len(df)}), acc {summary['all']['accuracy']:.2f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "confusion_matrix.png", dpi=130)
    plt.close(fig)

    print(cm.to_string())
    print(json.dumps({k: summary[k] for k in ("all", "without_overlap_flagged", "n_overlap_flagged")}, indent=2))


if __name__ == "__main__":
    main()
