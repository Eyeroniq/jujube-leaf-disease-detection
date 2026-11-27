"""Part 0b - near-duplicate CANDIDATE generation (two signals) for human review.

Why: 64-bit pHash <= 6 (the original spec) links visually different leaves on
this dataset (dark oval leaf on plain background -> low-entropy hash), and
pHash misses re-photographed copies of the same leaf (e.g. Anthracnose/120 vs
281, pHash-16 distance 68). So both signals are used only to PROPOSE pairs:

    candidate  <=>  cosine(EfficientNet-B0 ImageNet embedding) >= 0.90
                    OR  pHash-16 (256-bit) Hamming distance <= 40

Thresholds were fixed after inspecting the similarity distributions (label-free;
no model training or test data involved). A human then marks each candidate in
data/clean/duplicate_review.csv: same_leaf = yes / no. Only "yes" pairs form
groups (union-find) in part0_prepare.py.

Run:  .venv\\Scripts\\python.exe -I src/part0_dup_candidates.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import imagehash
import numpy as np
import pandas as pd
import timm
import torch
from PIL import Image, ImageDraw, ImageFont

from common import CLEAN, RESULTS, ROOT, seed_everything

COS_T = 0.90
PH16_T = 40
OUT = RESULTS / "part0"
REVIEW = CLEAN / "duplicate_review.csv"


def embeddings(paths: list[str]) -> np.ndarray:
    model = timm.create_model("efficientnet_b0.ra_in1k", pretrained=True, num_classes=0).eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    tf = timm.data.create_transform(**cfg)
    feats = []
    with torch.no_grad():
        for i in range(0, len(paths), 64):
            x = torch.stack([tf(Image.open(ROOT / p).convert("RGB")) for p in paths[i:i + 64]])
            feats.append(model(x))
    F = torch.cat(feats).numpy()
    return F / np.linalg.norm(F, axis=1, keepdims=True)


def main() -> None:
    seed_everything(0)
    torch.set_num_threads(8)
    m = pd.read_csv(CLEAN / "manifest.csv")
    paths = list(m["path"])
    F = embeddings(paths)
    np.save(OUT / "grouping_embeddings_effb0.npy", F)
    b16 = np.array([imagehash.phash(Image.open(ROOT / p).convert("RGB"), hash_size=16).hash.flatten()
                    for p in paths], dtype=np.uint8)
    iu = np.triu_indices(len(m), 1)
    cos = (F @ F.T)[iu]
    d16 = (b16[:, None] != b16[None]).sum(-1)[iu]
    sel = np.where((cos >= COS_T) | (d16 <= PH16_T))[0]
    sel = sel[np.argsort(-cos[sel])]
    cand = pd.DataFrame({
        "pair_id": range(1, len(sel) + 1),
        "a": [paths[iu[0][k]] for k in sel],
        "b": [paths[iu[1][k]] for k in sel],
        "class_a": [m["class"][iu[0][k]] for k in sel],
        "class_b": [m["class"][iu[1][k]] for k in sel],
        "cosine": cos[sel].round(4),
        "phash16": d16[sel],
    })
    # Preserve any existing human verdicts.
    if REVIEW.exists():
        old = pd.read_csv(REVIEW, dtype=str).fillna("")
        cand = cand.merge(old[["a", "b", "same_leaf", "note"]], on=["a", "b"], how="left")
    else:
        cand["same_leaf"] = ""
        cand["note"] = ""
    cand[["same_leaf", "note"]] = cand[["same_leaf", "note"]].fillna("")
    cand.to_csv(REVIEW, index=False)

    # Review sheets: 3 pairs per row, 8 rows per page.
    try:
        font = ImageFont.truetype("arial.ttf", 12)
    except OSError:
        font = ImageFont.load_default()
    t, cap, gap = 150, 32, 18
    per_row, rows = 3, 8
    pw = 2 * t + 4
    for pg, s in enumerate(range(0, len(cand), per_row * rows)):
        chunk = cand.iloc[s:s + per_row * rows]
        W = per_row * (pw + gap)
        H = rows * (t + cap)
        sheet = Image.new("RGB", (W, H), "white")
        d = ImageDraw.Draw(sheet)
        for k, r in enumerate(chunk.itertuples()):
            rr, cc = divmod(k, per_row)
            x, y = cc * (pw + gap), rr * (t + cap)
            for j, p in enumerate((r.a, r.b)):
                sheet.paste(Image.open(ROOT / p).convert("RGB").resize((t, t)), (x + j * (t + 4), y))
            short = lambda p: "/".join(p.split("/")[-2:])
            d.text((x, y + t + 1), f"#{r.pair_id} cos={r.cosine:.3f} ph16={r.phash16}", fill="black", font=font)
            d.text((x, y + t + 15), f"{short(r.a)} | {short(r.b)}"[:48], fill="black", font=font)
        sheet.save(OUT / f"dup_candidates_p{pg + 1:02d}.jpg", quality=90)
    print(f"{len(cand)} candidate pairs -> {REVIEW.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
