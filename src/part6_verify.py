"""Part 6c - verify that no extra-training image shows a test leaf (new 39-image test + retired 45-image test).

For each test image (leaf-cropped), the 30 most similar extra-train crops by model-feature cosine are checked
with the SIFT same-leaf test (src/sameleaf.py). Also reports the closest original-dataset match of the new
test images. Writes results/part6/verify_test_vs_extra_train.csv.

Run:  .venv\Scripts\python.exe -I src/part6_verify.py
"""
from __future__ import annotations
import sys, warnings
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")
import numpy as np, pandas as pd, torch
from PIL import Image
from common import CLEAN, DATA, RESULTS, ROOT
from leafcrop import crop_leaf
from sameleaf import SAME_LEAF_INLIERS, inliers, kp
from inference import FiveClass

five = FiveClass()
def feat(im):
    x = five.tf(torch.from_numpy(np.asarray(im, dtype=np.uint8).copy()).permute(2, 0, 1))[None]
    with torch.no_grad():
        f = five.model.forward_head(five.model.forward_features(x), pre_logits=True)[0].numpy()
    return f / np.linalg.norm(f)

ex = pd.read_csv(CLEAN / "extra_train_dhaka.csv")
ex_img = [Image.open(ROOT / p).convert("RGB") for p in ex.path]
E = np.stack([feat(i) for i in ex_img])
rows = []
for name, folder in (("new39", DATA / "test"), ("old45", DATA / "test_old45")):
    meta = pd.read_csv(folder / "metadata.csv")
    for _, r in meta.iterrows():
        c, _ = crop_leaf(Image.open(folder / r.file))
        k = kp(c)
        top = np.argsort(-(E @ feat(c)))[:30]
        best = max((inliers(k, kp(ex_img[j])), j) for j in top)
        rows.append({"test_set": name, "file": r.file, "max_inliers": best[0], "closest_extra_train": ex.path[best[1]]})
d = pd.DataFrame(rows)
d.to_csv(RESULTS / "part6" / "verify_test_vs_extra_train.csv", index=False)
print(d.groupby("test_set").max_inliers.describe())
bad = d[d.max_inliers >= SAME_LEAF_INLIERS]
print("SAME-LEAF HITS:", len(bad))
print(bad.to_string() if len(bad) else "none")
