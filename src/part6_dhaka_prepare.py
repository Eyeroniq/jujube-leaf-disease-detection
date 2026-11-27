"""Part 6a - Dhaka dataset (Mendeley 58py9f3nsy v1, CC BY 4.0): leaf-level de-duplication, a new independent
external test set, and extra TRAINING data.

Finding that motivates this script: the training dataset (yxmf3cd865) shares physical leaves with the Dhaka
dataset (SIFT same-leaf check: different leaves give <= 4 RANSAC inliers, the same leaf gives 200-700). So
a Dhaka image is only independent of the training data if its LEAF is not in yxmf3cd865.

Steps
  1. Read every image in the zip; EXIF date + GPS; leaf-crop to 224x224 (src/leafcrop.py).
  2. Same-leaf vs ORIGINAL (all 1,260 images, every split): for each Dhaka crop, SIFT-verify its 10 most
     similar originals (model-feature cosine). >= SAME_LEAF_INLIERS inliers -> "in_original".
  3. Same-leaf groups WITHIN Dhaka (10 most similar Dhaka crops, SIFT-verified, union-find), so all photos of
     one leaf stay together.
  4. New external TEST set: groups with no image in_original, image has EXIF date AND GPS; one image per
     group; up to 15 per class (Anthracnose, Powdery Mildew, Healthy); chosen at random (seed 0) and then
     reviewed on a contact sheet (results/part6/test_candidates_*.jpg).
  5. Extra TRAIN: every remaining Dhaka image whose group has no in_original image and no test image.
     (Images of leaves already in the original data add nothing new; those matching original val/test
     would leak.) The original manifest, splits and val/test are unchanged.
Outputs: data/clean/dhaka_crops/<Class>/, data/clean/extra_train_dhaka.csv,
         results/part6/dhaka_all_images.csv, results/part6/test_selection.csv, summary JSON, contact sheets.

Run:  .venv\\Scripts\\python.exe -I src/part6_dhaka_prepare.py
"""
from __future__ import annotations

import io
import json
import sys
import zipfile
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from PIL import Image, ImageDraw

from common import CLASSES, CLEAN, DATA, RESULTS, ROOT, seed_everything
from leafcrop import crop_leaf
from sameleaf import SAME_LEAF_INLIERS, inliers, kp

ZIP = DATA / "raw" / "dhaka_58py9f3nsy" / "download" / "Jujube Leaf Disease Classification Dataset.zip"
CROPS = CLEAN / "dhaka_crops"
OUT = RESULTS / "part6"
TEST_CLASSES = ["Anthracnose", "Powdery Mildew", "Healthy"]
N_TEST, TOPK = 15, 10


def exif_info(img: Image.Image) -> tuple[str, float | None, float | None]:
    ex = img.getexif()
    s = ex.get_ifd(0x8769).get(36867) or ex.get(306)
    try:
        dt = datetime.strptime(str(s).strip(), "%Y:%m:%d %H:%M:%S").isoformat(" ")
    except Exception:
        dt = ""
    g = ex.get_ifd(0x8825)
    lat = lon = None
    if g and 2 in g and 4 in g:
        dms = lambda v: float(v[0]) + float(v[1]) / 60 + float(v[2]) / 3600
        lat = dms(g[2]) * (-1 if g.get(1) == "S" else 1)
        lon = dms(g[4]) * (-1 if g.get(3) == "W" else 1)
        if abs(lat) < 1e-6 and abs(lon) < 1e-6:
            lat = lon = None
    return dt, lat, lon


class UF:
    def __init__(self, n): self.p = list(range(n))
    def find(self, a):
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a
    def union(self, a, b): self.p[self.find(a)] = self.find(b)


def sheet(paths: list[Path], labels: list[str], out: Path, cols: int = 10, s: int = 170) -> None:
    rows = (len(paths) + cols - 1) // cols
    im = Image.new("RGB", (cols * s, max(1, rows) * (s + 14)), "white")
    d = ImageDraw.Draw(im)
    for i, (p, lab) in enumerate(zip(paths, labels)):
        x, y = (i % cols) * s, (i // cols) * (s + 14)
        im.paste(Image.open(p).convert("RGB").resize((s, s)), (x, y + 14))
        d.text((x + 2, y + 1), lab, fill="black")
    im.save(out, quality=88)


def main() -> None:
    seed_everything(0)
    OUT.mkdir(parents=True, exist_ok=True)
    from inference import FiveClass
    five = FiveClass()  # fixed feature extractor for candidate retrieval only

    def feat(img224: Image.Image) -> np.ndarray:
        x = five.tf(torch.from_numpy(np.asarray(img224, dtype=np.uint8).copy()).permute(2, 0, 1))[None]
        with torch.no_grad():
            f = five.model.forward_head(five.model.forward_features(x), pre_logits=True)[0].numpy()
        return f / (np.linalg.norm(f) + 1e-12)

    # Originals: features + keypoints.
    man = pd.read_csv(CLEAN / "manifest.csv")
    o_img = [Image.open(ROOT / p).convert("RGB") for p in man.path]
    o_feat = np.stack([feat(i) for i in o_img])
    o_kp = [kp(i) for i in o_img]
    print(f"originals: {len(man)}", flush=True)

    # 1. Dhaka: read, crop, features.
    z = zipfile.ZipFile(ZIP)
    infos = [i for i in z.infolist() if not i.is_dir() and i.filename.split("/")[-2] in CLASSES]
    rows, d_feat, d_kp = [], [], []
    for k, i in enumerate(infos):
        cls, name = i.filename.split("/")[-2], i.filename.split("/")[-1]
        row = {"zip_path": i.filename, "class": cls, "name": name, "crop_path": "", "ok": False}
        try:
            im = Image.open(io.BytesIO(z.read(i)))
            im.load()
            dt, lat, lon = exif_info(im)
            crop, info = crop_leaf(im)
        except Exception as e:
            row["error"] = type(e).__name__
            rows.append(row)
            continue
        p = CROPS / cls / name
        p.parent.mkdir(parents=True, exist_ok=True)
        crop.save(p, quality=95)
        row.update({"crop_path": p.relative_to(ROOT).as_posix(), "ok": True, "date_taken": dt, "latitude": lat,
                    "longitude": lon, "crop_fallback": info["fallback"], "idx": len(d_feat)})
        d_feat.append(feat(crop))
        d_kp.append(kp(crop))
        rows.append(row)
        if (k + 1) % 250 == 0:
            print(f"  read {k + 1}/{len(infos)}", flush=True)
    df = pd.DataFrame(rows)
    ok = df[df.ok].reset_index(drop=True)
    F = np.stack(d_feat)
    print(f"dhaka readable: {len(ok)} / {len(df)}", flush=True)

    # 2. Same leaf vs originals.
    best_in, best_path = [], []
    for j in range(len(ok)):
        top = np.argsort(-(o_feat @ F[j]))[:TOPK]
        sc = [(inliers(o_kp[t], d_kp[j]), t) for t in top]
        n, t = max(sc)
        best_in.append(n)
        best_path.append(man.path[t])
        if (j + 1) % 250 == 0:
            print(f"  vs originals {j + 1}/{len(ok)}", flush=True)
    ok["orig_inliers"] = best_in
    ok["orig_match"] = best_path
    ok["in_original"] = ok.orig_inliers >= SAME_LEAF_INLIERS

    # 3. Leaf groups within Dhaka.
    uf = UF(len(ok))
    S = F @ F.T
    np.fill_diagonal(S, -1)
    for j in range(len(ok)):
        for t in np.argsort(-S[j])[:TOPK]:
            if t > j or j not in np.argsort(-S[t])[:TOPK]:
                if inliers(d_kp[j], d_kp[t]) >= SAME_LEAF_INLIERS:
                    uf.union(j, int(t))
        if (j + 1) % 250 == 0:
            print(f"  within dhaka {j + 1}/{len(ok)}", flush=True)
    ok["leaf_group"] = [uf.find(j) for j in range(len(ok))]
    g_orig = ok.groupby("leaf_group").in_original.any()
    ok["group_in_original"] = ok.leaf_group.map(g_orig)

    # 4. New external test set.
    rng = np.random.default_rng(0)
    test_rows = []
    for cls in TEST_CLASSES:
        c = ok[(ok["class"] == cls) & ~ok.group_in_original & (ok.date_taken != "") & ok.latitude.notna()]
        groups = c.leaf_group.unique()
        rng.shuffle(groups)
        for g in groups[:N_TEST * 2]:  # 2x candidates for visual review
            r = c[c.leaf_group == g].sort_values("name").iloc[0]
            test_rows.append(r)
    cand = pd.DataFrame(test_rows)
    cand.to_csv(OUT / "test_candidates.csv", index=False)
    for cls in TEST_CLASSES:
        cc = cand[cand["class"] == cls]
        sheet([ROOT / p for p in cc.crop_path], [f"{i}" for i in range(len(cc))],
              OUT / f"test_candidates_{cls.replace(' ', '_')}.jpg")

    ok.drop(columns=["idx"]).to_csv(OUT / "dhaka_all_images.csv", index=False)
    summ = {"zip_images": len(df), "readable": len(ok),
            "in_original_per_class": ok.groupby("class").in_original.sum().to_dict(),
            "independent_images_per_class": (~ok.group_in_original).groupby(ok["class"]).sum().to_dict(),
            "independent_leaf_groups_per_class": ok[~ok.group_in_original].groupby("class").leaf_group.nunique().to_dict(),
            "test_candidates_per_class": cand["class"].value_counts().to_dict(),
            "same_leaf_rule": f"SIFT+RANSAC inliers >= {SAME_LEAF_INLIERS} among top-{TOPK} by feature cosine"}
    (OUT / "dhaka_prepare_summary.json").write_text(json.dumps(summ, indent=2, default=str))
    print(json.dumps(summ, indent=2, default=str))


if __name__ == "__main__":
    main()
