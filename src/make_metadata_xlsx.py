"""Excel workbook: metadata of every image in the training pool (original + Dhaka) and the test photos, with
EXIF date/time and GPS (where they exist) and NASA POWER weather (photo day + the 14 days before), literature
risk scores, and the SIMULATED weather windows used to fit the multimodal (image + environment) model.

Run:  .venv\\Scripts\\python.exe -I src/make_metadata_xlsx.py [output.xlsx]
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from common import CLASSES, CLEAN, DATA, RESULTS, ROOT
from data import get_split, labels_of
from weather_context import SITE_LATLON, daily, env_for, km

DIU = SITE_LATLON["diu"]
DEFAULT_OUT = ROOT.parent / "training_images_metadata.xlsx"
WIN_COLS = ["season", "tmax", "tmin", "tmean", "rh_morning", "rh_evening", "rain", "rainy_days", "hours_rh90",
            "wind", "kt", "kumar_fav_frac", "wet_frac", "an_temp"]
WIN_NAMES = {"season": "season", "tmax": "mean daily max temp (C)", "tmin": "mean daily min temp (C)",
             "tmean": "mean temp (C)", "rh_morning": "mean RH 07:00 (%)", "rh_evening": "mean RH 14:00 (%)",
             "rain": "total rain (mm)", "rainy_days": "rain days (>=2.5 mm)", "hours_rh90": "hours/day RH>=90%",
             "wind": "mean wind 2 m (m/s)", "kt": "clearness index KT", "kumar_fav_frac": "Kumar favourable-day fraction",
             "wet_frac": "wet-day fraction", "an_temp": "anthracnose temp. suitability"}
DAY_NAMES = {"tmax": "T2M_MAX max temp (C)", "tmin": "T2M_MIN min temp (C)", "tmean": "T2M mean temp (C)",
             "rh_mean": "RH2M mean (%)", "rh_morning": "RH2M at 07:00 (%)", "rh_evening": "RH2M at 14:00 (%)",
             "hours_rh90": "hours RH>=90%", "rain": "PRECTOTCORR rain (mm)", "wind": "WS2M wind (m/s)",
             "kt": "ALLSKY_KT clearness", "srad": "ALLSKY_SFC_SW_DWN radiation (MJ/m2/day)"}


def yellow_stats():
    w = pd.read_csv(RESULTS / "part2" / "env" / "diu_windows.csv")
    return {"rh": (w.rh_evening.mean(), w.rh_evening.std()), "rain": (np.log1p(w.rain).mean(), np.log1p(w.rain).std()),
            "kt": (w.kt.mean(), w.kt.std())}


YS = yellow_stats()


def s_y(f) -> float:
    z = lambda v, k: (v - YS[k][0]) / YS[k][1]
    d = (-z(f["rh_evening"], "rh") - z(np.log1p(f["rain"]), "rain") + z(f["kt"], "kt")) / 3
    return float(1 / (1 + np.exp(-2 * d)))


def weather_cols(date, prefix_day="NASA photo day: ", prefix_win="NASA 14 days before: ") -> dict:
    out = {}
    if date is None or pd.isna(date):
        return out
    d = pd.Timestamp(date).normalize()
    dd = daily("diu")
    if d in dd.index:
        row = dd.loc[d]
        out |= {prefix_day + v: round(float(row[k]), 2) for k, v in DAY_NAMES.items()}
    e = env_for("diu", d)
    if e:
        f, note, _, risk, (spm, san) = e
        out |= {prefix_win + "window": f"{(d - pd.Timedelta(days=14)).date()} to {(d - pd.Timedelta(days=1)).date()}"}
        out |= {prefix_win + WIN_NAMES[c]: (f[c] if c == "season" else round(float(f[c]), 3)) for c in WIN_COLS}
        out |= {"risk S_an (anthracnose, literature)": round(san, 3), "risk S_pm (powdery mildew, literature)": round(spm, 3),
                "risk S_h (healthy = 1 - max)": round(1 - max(spm, san), 3),
                "risk S_y (yellow leaf, ASSUMED rule)": round(s_y(f), 3), "weather note (text given to models)": note}
    return out


def simulated_windows() -> dict:
    """Reproduce the SIMULATED windows given to the app's multimodal fit (v2 seed 1, pairing 0, alpha 1, yellow rule)."""
    import part9_env_fusion as P9
    P9.RULE["Yellow Leaf"] = "S_y"
    w = P9.add_yellow_rule(pd.read_csv(RESULTS / "part2" / "env" / "diu_windows.csv"))
    pool = w[w.pool == "trainval"].reset_index(drop=True)
    r = np.load(RESULTS / "part7" / "logits" / "densenet121_seed1_plusdhaka_v2.npz", allow_pickle=True)
    m = get_split(1)
    val_paths = list(m.iloc[np.load(RESULTS / "part1" / "runs" / "densenet121_seed1_plusdhaka_v2.npz")["val_idx"]].path)
    ex = pd.read_csv(CLEAN / "extra_train_dhaka.csv")
    grp = ex.groupby("leaf_group")["class"].first()
    _, g_val = train_test_split(grp.index, test_size=0.15, stratify=grp.values, random_state=1)
    xv = ex[ex.leaf_group.isin(set(g_val))]
    paths = val_paths + list(xv.path)
    y = np.concatenate([r["y_val"], r["y_xval"]])
    assert (labels_of(pd.DataFrame({"class": list(m.set_index("path").loc[val_paths, "class"]) + list(xv["class"])})) == y).all()
    idx = P9.draw(y, pool, 1.0, np.random.default_rng(1000 * 1 + 100 * 0 + 10))
    out = {}
    for p, i in zip(paths, idx):
        q = pool.iloc[i]
        out[p] = {"SIMULATED window (multimodal fit)": f"{q.start} to {q.end}", "SIMULATED season": q.season,
                  "SIMULATED mean max temp (C)": round(q.tmax, 2), "SIMULATED mean min temp (C)": round(q.tmin, 2),
                  "SIMULATED RH 07:00 (%)": round(q.rh_morning, 1), "SIMULATED RH 14:00 (%)": round(q.rh_evening, 1),
                  "SIMULATED total rain (mm)": round(q.rain, 1), "SIMULATED clearness KT": round(q.kt, 3),
                  "SIMULATED S_an": round(q.S_an, 3), "SIMULATED S_pm": round(q.S_pm, 3), "SIMULATED S_h": round(q.S_h, 3),
                  "SIMULATED S_y (assumed)": round(q.S_y, 3)}
    return out


def roles(path: str, dataset: str, splits: dict, xval: dict) -> dict:
    out = {}
    for s in (0, 1, 2):
        if dataset == "original":
            sp = splits[s].get(path)
            out[f"role seed {s}"] = {"train": "train", "val": "validation", "test": "test (not trained)"}[sp]
        else:
            out[f"role seed {s}"] = "Dhaka validation" if path in xval[s] else "train"
    return out


def main() -> None:
    out_path = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_OUT
    splits = {s: dict(zip(get_split(s).path, get_split(s).split)) for s in (0, 1, 2)}
    ex = pd.read_csv(CLEAN / "extra_train_dhaka.csv")
    grp = ex.groupby("leaf_group")["class"].first()
    xval = {}
    for s in (0, 1, 2):
        _, g = train_test_split(grp.index, test_size=0.15, stratify=grp.values, random_state=s)
        xval[s] = set(ex[ex.leaf_group.isin(set(g))].path)
    sim = simulated_windows()

    rows = []
    man = pd.read_csv(CLEAN / "manifest.csv")
    man = man[man.excluded.astype(str) != "True"]
    for _, r in man.iterrows():
        rows.append({"dataset": "original (Anik et al. 2026, Mendeley V4)", "file": r.path, "file name": Path(r.path).name,
                     "label (leaf disease)": r["class"], **roles(r.path, "original", splits, xval),
                     "date/time taken": "2025-10-01 to 2025-12-08 (assumed)",
                     "date source": "not confirmed (no EXIF)",
                     "latitude": DIU[0], "longitude": DIU[1],
                     "location source": "dataset collection site",
                     "location": "DIU, Savar, Dhaka, Bangladesh", "km to NASA POWER point": 0.0,
                     "image size": f"{r.width}x{r.height}", "leaf group (same leaf)": f"orig-{r.group}",
                     **sim.get(r.path, {})})
    allimg = pd.read_csv(RESULTS / "part6" / "dhaka_all_images.csv").set_index("crop_path")
    for _, r in ex.iterrows():
        a = allimg.loc[r.path]
        lat, lon = a.latitude, a.longitude
        has_gps = pd.notna(lat)
        rows.append({"dataset": "Dhaka (Mendeley 58py9f3nsy v1)", "file": r.path, "file name": a["name"],
                     "label (leaf disease)": r["class"], **roles(r.path, "dhaka", splits, xval),
                     "date/time taken": r.date_taken if pd.notna(r.date_taken) and r.date_taken
                     else "2025-03-16 to 2025-03-27 (assumed)",
                     "date source": "EXIF DateTimeOriginal" if pd.notna(r.date_taken) and r.date_taken
                     else "not confirmed (no EXIF)",
                     "latitude": round(lat, 6) if has_gps else None, "longitude": round(lon, 6) if has_gps else None,
                     "location source": "EXIF GPS" if has_gps else "dataset collection site",
                     "location": "Savar, Dhaka, Bangladesh",
                     "km to NASA POWER point": round(km((lat, lon), DIU), 1) if has_gps else None,
                     "image size": "224x224 leaf crop of the original photo", "leaf group (same leaf)": f"dhaka-{r.leaf_group}",
                     "same-leaf inliers vs original data": int(a.orig_inliers), "green excess": round(a.green_excess, 1),
                     **(weather_cols(r.date_taken) if pd.notna(r.date_taken) and r.date_taken else {}),
                     **sim.get(r.path, {})})
    train = pd.DataFrame(rows)

    trows = []
    for folder, name in (("test", "new 39 (independent)"), ("test_old45", "old 45 (retired, 14 leaves in original data)")):
        meta = pd.read_csv(DATA / folder / "metadata.csv")
        for _, r in meta.iterrows():
            trows.append({"test set": name, "file": f"data/{folder}/{r.file}", "original name": r.get("original_name"),
                          "label (leaf disease)": r.label, "date/time taken": r.date_taken, "date source": "EXIF",
                          "latitude": r.latitude, "longitude": r.longitude, "location": r.get("location", "Savar, Dhaka, Bangladesh"),
                          "km to NASA POWER point": round(km((r.latitude, r.longitude), DIU), 1),
                          "leaf group": r.get("leaf_group"), "same-leaf inliers vs training data": r.get("same_leaf_inliers_vs_training_data"),
                          **weather_cols(r.date_taken), "used in training": "NO"})
    test = pd.DataFrame(trows)

    dd = daily("diu")
    keep = ((dd.index >= "2025-02-28") & (dd.index <= "2025-03-31")) | ((dd.index >= "2025-09-17") & (dd.index <= "2025-12-08"))
    day = dd[keep].round(2).reset_index().rename(columns={"index": "date", **DAY_NAMES})
    day["date"] = day["date"].dt.date
    day.insert(1, "period", np.where(pd.to_datetime(day["date"]) < pd.Timestamp("2025-06-01"),
                                     "Dhaka photos (Mar 2025) + 14 days before",
                                     "ASSUMED original collection window (1 Oct - 8 Dec 2025) + 14 days before"))
    write(out_path, train, test, day)
    print(f"saved {out_path}  training rows {len(train)}  test rows {len(test)}  weather days {len(day)}")


def write(path: Path, train: pd.DataFrame, test: pd.DataFrame, day: pd.DataFrame) -> None:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    F = Font(name="Arial", size=10)
    H = Font(name="Arial", size=10, bold=True, color="FFFFFF")
    HFILL = PatternFill("solid", fgColor="2F5496")
    SIMFILL = PatternFill("solid", fgColor="FCE4D6")
    wb = Workbook()

    def sheet(ws, df, sim_prefix="SIMULATED"):
        ws.append(list(df.columns))
        for row in df.itertuples(index=False):
            ws.append([None if (isinstance(v, float) and np.isnan(v)) else v for v in row])
        for j, c in enumerate(df.columns, 1):
            h = ws.cell(1, j)
            h.font, h.fill = H, (PatternFill("solid", fgColor="C55A11") if str(c).startswith(sim_prefix) else HFILL)
            h.alignment = Alignment(wrap_text=True, vertical="top")
            width = min(45, max(10, len(str(c)) * 0.55 + 4, *(len(str(v)) * 0.9 for v in df[c].head(50) if v is not None)))
            ws.column_dimensions[get_column_letter(j)].width = 60 if "note" in str(c) else width
        for row in ws.iter_rows(min_row=2):
            for cell in row:
                cell.font = F
                if str(df.columns[cell.column - 1]).startswith(sim_prefix) and cell.value is not None:
                    cell.fill = SIMFILL
        ws.row_dimensions[1].height = 45
        ws.freeze_panes = "C2"
        ws.auto_filter.ref = ws.dimensions

    ws = wb.active
    ws.title = "README"
    n_tr = len(train)
    lines = [
        ("Jujube leaf images - metadata and NASA POWER weather", True),
        ("Created by src/make_metadata_xlsx.py from the project's records (no values typed by hand).", False),
        ("", False),
        ("Sheets", True),
        ("Training images: every image in the training pool (original 1,004 + Dhaka 1,168). 'role seed N' says how each image was used by image model v2 seed N (the app uses seed 1): train, validation, or test (not trained).", False),
        ("Test images: the 39 + 45 Dhaka test photos. They were NEVER used for training or validation.", False),
        ("NASA POWER daily (DIU): daily values at the DIU point (23.88 N, 90.32 E) for the Dhaka photo period and the assumed original collection window.", False),
        ("Summary: image counts by dataset, label and role (Excel formulas).", False),
        ("Rahuri powdery mildew: ber powdery-mildew disease index by week at MPKV Rahuri (More et al. 2022) with NASA POWER weather of the 2 weeks before, and published vs our correlations.", False),
        ("Anthracnose lab experiment: Colletotrichum temperature requirements from the lab study of Salotti et al. (2022), the response curve (Excel formulas; edit the blue cardinal temperatures) and its monthly value at DIU, Dhaka.", False),
        ("Nuangmek 2025 Thailand: pathogens of postharvest anthracnose / fruit rot of Indian jujube (C. fructicola, C. siamense, F. weifangense), lesion sizes, storage conditions and fungicide tests.", False),
        ("", False),
        ("Where the weather rules come from", True),
        ("Powdery mildew (S_pm): More et al. (2022), Rahuri - weights are the paper's published weather correlations.", False),
        ("Anthracnose (S_an): Salotti et al. (2022) lab cardinal temperatures for the C. gloeosporioides clade; Nuangmek et al. (2025) shows the jujube anthracnose pathogens belong to that complex. Wet-day threshold from secondary sources.", False),
        ("Healthy (S_h): 1 - max(S_an, S_pm), derived from the two above.", False),
        ("Yellow leaf (S_y): not from these papers (none of them studies yellow leaf); our assumption that yellowing follows dry spells.", False),
        ("", False),
        ("Dates and places", True),
        ("Original dataset: the files have no EXIF, so the date is the ASSUMED collection window 2025-10-01 to 2025-12-08 (visual estimate, low confidence; certificate dated 8 Dec 2025), marked 'not confirmed (no EXIF)'. Latitude/longitude = the dataset's collection site (DIU), the same for all; no weather is attached to these images.", False),
        ("Dhaka photos without an EXIF date (18): date = the range of the other Dhaka photos (2025-03-16 to 2025-03-27), marked 'not confirmed (no EXIF)'; no weather attached.", False),
        ("Dhaka dataset: date/time and GPS come from each photo's EXIF (Savar, Dhaka, 16-23 March 2025). Weather = NASA POWER at the DIU point (same ~0.5 degree grid cell, ~8 km away).", False),
        ("", False),
        ("Weather columns (NASA POWER, MERRA-2 / CERES; gridded reanalysis, not a weather station)", True),
        ("'NASA photo day: ...' = values on the day the photo was taken. RH at 07:00/14:00 and hours RH>=90% come from hourly RH2M (local solar time).", False),
        ("'NASA 14 days before: ...' = averages/totals over the 14 days before the photo date. This is what the models' weather input uses.", False),
        ("risk S_an / S_pm = literature weather-risk scores (Salotti et al. 2022; More et al. 2022). S_h = 1 - max(S_an, S_pm). S_y = ASSUMED yellow-leaf dryness rule (no published source).", False),
        ("", False),
        ("SIMULATED columns (orange)", True),
        ("The multimodal (image + environment) model was fitted on validation photos with SIMULATED weather windows (DIU, 2015-2021), drawn using the literature rules + the assumed yellow-leaf rule (alpha = 1). These columns show the window each photo was given for the app's model (v2 seed 1, pairing seed 0). They are NOT the real photo date. Blank = photo not used to fit the multimodal model.", False),
        ("", False),
        ("Sources: images - Anik et al. (2026) Mendeley Data V4 and Mendeley 58py9f3nsy v1 (both CC BY 4.0). Weather - NASA POWER: 'The data was obtained from the NASA Langley Research Center (LaRC) POWER Project funded through the NASA Earth Science Division.'", False),
    ]
    for t, bold in lines:
        ws.append([t])
        ws.cell(ws.max_row, 1).font = Font(name="Arial", size=12 if ws.max_row == 1 else 10, bold=bold)
        ws.cell(ws.max_row, 1).alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 150

    sheet(wb.create_sheet("Training images"), train)
    sheet(wb.create_sheet("Test images"), test)
    sheet(wb.create_sheet("NASA POWER daily (DIU)"), day)

    ws = wb.create_sheet("Summary")
    tr = "'Training images'"
    lab = get_column_letter(list(train.columns).index("label (leaf disease)") + 1)
    dsc = get_column_letter(list(train.columns).index("dataset") + 1)
    r1 = get_column_letter(list(train.columns).index("role seed 1") + 1)
    last = n_tr + 1
    ws.append(["Counts (formulas over the 'Training images' sheet). Roles are for the app's image model (v2 seed 1)."])
    ws.append([])
    ws.append(["dataset", "label", "all images", "train", "validation", "Dhaka validation", "test (not trained)"])
    for ds in sorted(train.dataset.unique()):
        for c in CLASSES:
            i = ws.max_row + 1
            base = f"{tr}!${dsc}$2:${dsc}${last},$A{i},{tr}!${lab}$2:${lab}${last},$B{i}"
            ws.append([ds, c, f"=COUNTIFS({base})"] +
                      [f'=COUNTIFS({base},{tr}!${r1}$2:${r1}${last},"{role}")'
                       for role in ("train", "validation", "Dhaka validation", "test (not trained)")])
    i = ws.max_row
    ws.append(["TOTAL", None] + [f"=SUM({get_column_letter(j)}4:{get_column_letter(j)}{i})" for j in range(3, 8)])
    for row in ws.iter_rows():
        for cell in row:
            cell.font = Font(name="Arial", size=10, bold=cell.row in (1, 3) or cell.row == ws.max_row)
    for j, wdt in enumerate((42, 16, 12, 10, 12, 16, 18), 1):
        ws.column_dimensions[get_column_letter(j)].width = wdt
    from metadata_extra_sheets import add_anthracnose, add_rahuri
    from nuangmek_sheet import add_nuangmek
    add_rahuri(wb)
    add_anthracnose(wb)
    add_nuangmek(wb)
    wb.save(path)


if __name__ == "__main__":
    main()
