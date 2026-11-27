"""Copy 2 real test photos per class (Anthracnose, Powdery Mildew, Healthy) into ../ui test/ for trying the app.
Files keep their EXIF date and GPS; names are <disease>_<n>.jpg; metadata.csv + README.txt.

Run:  .venv\\Scripts\\python.exe -I src/make_ui_test_folder.py
"""
from __future__ import annotations

import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
from PIL import Image

from common import DATA, ROOT
from weather_context import env_for, exif_date_gps

OUT = ROOT.parent / "ui test"
PICK = [("ant", "anthracnose/anthracnose_01.jpg"), ("ant", "anthracnose/anthracnose_05.jpg"),
        ("pow", "powdery_mildew/powdery_mildew_01.jpg"), ("pow", "powdery_mildew/powdery_mildew_02.jpg"),
        ("hea", "healthy/healthy_01.jpg"), ("hea", "healthy/healthy_03.jpg")]
LABEL = {"ant": "Anthracnose", "pow": "Powdery Mildew", "hea": "Healthy"}

README = """UI TEST IMAGES - jujube leaf disease app
=======================================
10 real leaf photos, 2 per class, from the Dhaka dataset; none was seen by the app's models in training.
File names: ant = Anthracnose, pow = Powdery Mildew, hea = Healthy, yel = Yellow Leaf, ins = Insect Damage,
then the date and time the photo was taken. (ant/pow/hea come from the 39-photo independent test set;
yel/ins are leaves held out in the app model's test split - see metadata.csv.)
Each file keeps its EXIF date and GPS, so the app fills in the date and place by itself.
Full details (true label, date, GPS, weather) are in metadata.csv.

How to test:
  1. Start the app from the jujube-demo folder:
       .venv\\Scripts\\python.exe -m streamlit run app\\app.py --server.address 127.0.0.1
     then open http://localhost:8501
  2. Upload one photo from this folder and compare the prediction with the true label in metadata.csv.
  3. Open the 'What-if weather' tab to see the same leaf under different seasons.

Note: {hard} is a hard case - the image model alone calls it Yellow Leaf;
with post-monsoon weather (What-if tab) the image + weather model calls it Anthracnose.
"""


_COUNT: dict[str, int] = {}


def next_name(label: str) -> str:
    """<disease>_<n>.jpg, e.g. anthracnose_1.jpg (date and time are in metadata.csv and the EXIF)."""
    stem = label.lower().replace(" ", "_")
    _COUNT[stem] = _COUNT.get(stem, 0) + 1
    return f"{stem}_{_COUNT[stem]}.jpg"


EXTRA = {"Yellow Leaf": ("yel", ["IMG_20250323_122157.jpg", "IMG_20250323_153220.jpg"]),
         "Insect Damage": ("ins", ["IMG_20250323_125921.jpg", "IMG_20250318_115316.jpg"])}
ZIP = DATA / "raw" / "dhaka_58py9f3nsy" / "download" / "Jujube Leaf Disease Classification Dataset.zip"


def yellow_insect() -> list[dict]:
    """Yellow Leaf / Insect Damage photos (the 39-photo test set has none of these classes).
    Chosen so the app's models never saw them: each is a Dhaka photo of a leaf that is also in the ORIGINAL
    dataset's seed-1 TEST split (the app's image model is v2 seed 1; the weather model was fitted on validation
    photos only). Checked: every photo of the same leaf is outside training and validation."""
    import zipfile
    from data import get_split
    from common import RESULTS
    a = pd.read_csv(RESULTS / "part6" / "dhaka_all_images.csv")
    ex = set(pd.read_csv(DATA / "clean" / "extra_train_dhaka.csv").path)
    s1 = get_split(1).set_index("path").split
    # Full-resolution originals: from the dataset zip if present, else from a folder given as the first argument
    # (e.g. files fetched from the Mendeley zip by HTTP range requests).
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else None
    z = zipfile.ZipFile(ZIP) if ZIP.exists() else None
    rows = []
    for cls, (pre, names) in EXTRA.items():
        for n in names:
            r = a[(a["class"] == cls) & (a.name == n)].iloc[0]
            grp = a[a.leaf_group == r.leaf_group]
            assert not grp.crop_path.isin(ex).any(), f"{n}: a photo of this leaf is in Dhaka training"
            assert set(grp.orig_match[grp.in_original].map(s1)) == {"test"}, f"{n}: leaf not only in seed-1 test"
            dt = pd.Timestamp(r.date_taken)
            name = next_name(cls)
            (OUT / name).write_bytes(z.read(r.zip_path) if z else (src / n).read_bytes())
            d2, la, lo = exif_date_gps(Image.open(OUT / name))
            e = env_for("diu", dt)[0]
            rows.append({"file": name, "true label": cls, "date/time taken": r.date_taken,
                         "latitude": None if pd.isna(r.latitude) else round(r.latitude, 6),
                         "longitude": None if pd.isna(r.longitude) else round(r.longitude, 6),
                         "location": "Savar, Dhaka, Bangladesh" if pd.notna(r.latitude) else "Savar, Dhaka (no GPS in photo)",
                         "weather 14 days before (NASA POWER)":
                             f"{e['tmin']:.0f}-{e['tmax']:.0f} C, morning RH {e['rh_morning']:.0f} %, rain {e['rain']:.0f} mm",
                         "original file name": n, "test-set file": f"same leaf as {Path(r.orig_match).parent.name}/"
                                                                    f"{Path(r.orig_match).name} (original dataset, seed-1 test split)",
                         "source": "Mendeley Data 58py9f3nsy v1 (CC BY 4.0); not seen by the app's models",
                         "EXIF inside file": f"{d2} / " + (f"{la:.5f}, {lo:.5f}" if la is not None else "no GPS")})
    return rows


def main() -> None:
    OUT.mkdir(exist_ok=True)
    meta = pd.read_csv(DATA / "test" / "metadata.csv").set_index("file")
    rows, hard = [], ""
    for pre, f in PICK:
        r = meta.loc[f]
        dt = pd.Timestamp(r.date_taken)
        name = next_name(LABEL[pre])
        shutil.copy2(DATA / "test" / f, OUT / name)
        d2, la, lo = exif_date_gps(Image.open(OUT / name))
        e = env_for("diu", dt)[0]
        if f.endswith("anthracnose_05.jpg"):
            hard = name
        rows.append({"file": name, "true label": LABEL[pre], "date/time taken": r.date_taken,
                     "latitude": r.latitude, "longitude": r.longitude, "location": "Savar, Dhaka, Bangladesh",
                     "weather 14 days before (NASA POWER)":
                         f"{e['tmin']:.0f}-{e['tmax']:.0f} C, morning RH {e['rh_morning']:.0f} %, rain {e['rain']:.0f} mm",
                     "original file name": r.original_name, "test-set file": f"data/test/{f}",
                     "source": "Mendeley Data 58py9f3nsy v1 (CC BY 4.0); never used in training",
                     "EXIF inside file": f"{d2} / {la:.5f}, {lo:.5f}" if d2 and la is not None else "missing"})
    rows += yellow_insect()
    m = pd.DataFrame(rows)
    m.to_csv(OUT / "metadata.csv", index=False)
    (OUT / "README.txt").write_text(README.format(hard=hard), encoding="utf-8")
    print(m[["file", "true label", "date/time taken", "EXIF inside file"]].to_string(index=False))


if __name__ == "__main__":
    main()
