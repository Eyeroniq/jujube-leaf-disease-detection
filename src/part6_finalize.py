"""Part 6b - write the new independent external test set and the extra-training list (after part6_dhaka_prepare).

Test picks were made by visual review of results/part6/test_candidates_*.jpg (indices below), from leaves that
are NOT in the original dataset (SIFT same-leaf check) and have EXIF date AND GPS, one photo per leaf:
  * Anthracnose    - clear brown/orange necrotic lesions;
  * Powdery Mildew - visible white powdery patches (only 9 independent geotagged leaves qualify);
  * Healthy        - green_excess >= 22 (Dhaka "Healthy" contains many dark, spotty leaves; the original
                     dataset's Healthy images have green_excess >= 22.8 at the 5th percentile), dusty/yellowing excluded.
Test images are copied at full resolution from the zip (EXIF kept); the test script leaf-crops them.

Extra TRAIN = Dhaka images whose leaf group has no image in the original data and no image in the test set;
for "Healthy" only green_excess >= 22. Saved as 224x224 leaf crops (data/clean/dhaka_crops/).

Run:  .venv\\Scripts\\python.exe -I src/part6_finalize.py
"""
from __future__ import annotations

import json
import shutil
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
from PIL import Image

from common import CLEAN, DATA, RESULTS, ROOT

P6 = RESULTS / "part6"
TEST = DATA / "test"
ZIP = DATA / "raw" / "dhaka_58py9f3nsy" / "download" / "Jujube Leaf Disease Classification Dataset.zip"
GREEN_MIN = 22.0
PICKS = {  # indices into the reviewed candidate sheets
    "Anthracnose": ("test_candidates.csv", [0, 2, 4, 8, 9, 10, 14, 18, 19, 20, 22, 24, 25, 26, 29]),
    "Powdery Mildew": ("test_candidates.csv", [0, 1, 2, 3, 4, 5, 10, 11, 12]),
    "Healthy": ("test_candidates_healthy_green.csv", [1, 3, 5, 6, 7, 9, 10, 12, 13, 14, 15, 16, 17, 18, 21]),
}
FOLDER = {"Anthracnose": "anthracnose", "Powdery Mildew": "powdery_mildew", "Healthy": "healthy"}


def main() -> None:
    d = pd.read_csv(P6 / "dhaka_all_images.csv")
    picks = []
    for cls, (f, idx) in PICKS.items():
        c = pd.read_csv(P6 / f)
        c = c[c["class"] == cls].reset_index(drop=True)
        picks.append(c.iloc[idx].assign(label=FOLDER[cls]))
    test = pd.concat(picks, ignore_index=True)

    # Rewrite data/test (the previous set had 14/45 leaves also present in the training data).
    for sub in FOLDER.values():
        shutil.rmtree(TEST / sub, ignore_errors=True)
    for f in ("metadata.csv", "contact_sheet.jpg"):
        (TEST / f).unlink(missing_ok=True)
    z = zipfile.ZipFile(ZIP)
    rows, n = [], {}
    for _, r in test.sort_values(["label", "date_taken"]).iterrows():
        n[r.label] = n.get(r.label, 0) + 1
        fn = f"{r.label}/{r.label}_{n[r.label]:02d}.jpg"
        (TEST / r.label).mkdir(parents=True, exist_ok=True)
        (TEST / fn).write_bytes(z.read(r.zip_path))
        rows.append({"file": fn, "label": r.label, "date_taken": r.date_taken, "latitude": round(r.latitude, 6),
                     "longitude": round(r.longitude, 6), "location": "Savar, Dhaka, Bangladesh",
                     "original_name": r["name"], "source_zip_path": r.zip_path, "leaf_group": int(r.leaf_group),
                     "same_leaf_inliers_vs_training_data": int(r.orig_inliers),
                     "source": "Mendeley Data 58py9f3nsy v1 (Plum/Jujube Leaf Disease Classification Dataset)",
                     "source_url": "https://data.mendeley.com/datasets/58py9f3nsy/1", "license": "CC BY 4.0"})
    meta = pd.DataFrame(rows)
    meta.to_csv(TEST / "metadata.csv", index=False)

    # Contact sheet of the leaf crops.
    s = 200
    sheet = Image.new("RGB", (15 * s, 3 * s), "white")
    for j, lab in enumerate(FOLDER.values()):
        for i, (_, r) in enumerate(test[test.label == lab].iterrows()):
            sheet.paste(Image.open(ROOT / r.crop_path).convert("RGB").resize((s, s)), (i * s, j * s))
    sheet.save(TEST / "contact_sheet.jpg", quality=85)

    # Extra training list.
    test_groups = set(test.leaf_group)
    # Also keep the leaves of the first (retired) 45-image test set out of training, so it stays usable.
    old = pd.read_csv(DATA / "test_old45" / "metadata.csv")
    old_groups = set(d[d.zip_path.isin(old.source_zip_path)].leaf_group)
    test_groups |= old_groups
    ex = d[d.ok & ~d.group_in_original & ~d.leaf_group.isin(test_groups)]
    ex = ex[(ex["class"] != "Healthy") | (ex.green_excess >= GREEN_MIN)]
    ex = ex.rename(columns={"crop_path": "path"})[["path", "class", "zip_path", "date_taken", "leaf_group"]]
    ex.to_csv(CLEAN / "extra_train_dhaka.csv", index=False)

    # Remove crops not used for training (test leaves are kept only as full-res originals in data/test).
    keep = set(ex.path) | set(test.crop_path)
    removed = 0
    for p in (CLEAN / "dhaka_crops").rglob("*.jpg"):
        if p.relative_to(ROOT).as_posix() not in keep:
            p.unlink()
            removed += 1

    summ = {"test_per_class": meta.label.value_counts().to_dict(), "old_test_leaf_groups_excluded": len(old_groups),
            "test_max_same_leaf_inliers_vs_training": int(meta.same_leaf_inliers_vs_training_data.max()),
            "extra_train_per_class": ex["class"].value_counts().to_dict(), "extra_train_total": len(ex),
            "dhaka_healthy_dropped_not_green": int(((d["class"] == "Healthy") & d.ok & ~d.group_in_original
                                                    & (d.green_excess < GREEN_MIN)).sum()),
            "unused_crops_deleted": removed}
    (P6 / "finalize_summary.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
