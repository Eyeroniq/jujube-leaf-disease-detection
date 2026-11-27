"""Part 0 - data preparation.

Builds data/clean/manifest.csv, near-duplicate groups (pHash, Hamming <= 6,
union-find), per-class contact sheets for the human label audit, and a summary.
Never removes images automatically: exclusions come only from
data/clean/exclusions.csv, written by the human reviewer.

Run:  .venv\\Scripts\\python.exe -I src/part0_prepare.py
"""
from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import imagehash
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from common import (CERTS_DIR, CLASSES, CLEAN, DATASET_ZIP_SHA256, PHASH_MAX_HAMMING,
                    RAW_IMAGES, RESULTS, ROOT, seed_everything)

OUT = RESULTS / "part0"
SHEETS = OUT / "contact_sheets"
DUP_SHEETS = OUT / "duplicate_groups"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_manifest() -> pd.DataFrame:
    rows = []
    for cls in CLASSES:
        for p in sorted((RAW_IMAGES / cls).iterdir()):
            if not p.is_file():
                continue
            data = p.read_bytes()
            with Image.open(p) as im:
                im.load()
                w, h = im.size
                mode = im.mode
                exif_n = len(im.getexif())
                ph = imagehash.phash(im.convert("RGB"))
            rows.append({
                "path": p.relative_to(ROOT).as_posix(),
                "class": cls,
                "width": w,
                "height": h,
                "mode": mode,
                "exif_tags": exif_n,
                "bytes": len(data),
                "md5": hashlib.md5(data).hexdigest(),
                "phash": str(ph),
            })
    return pd.DataFrame(rows)


class UnionFind:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[max(ra, rb)] = min(ra, rb)


def phash64_pairs(df: pd.DataFrame) -> list[tuple[int, int, int]]:
    """DIAGNOSTIC ONLY: pairs under the original spec rule (64-bit pHash <= 6).
    Visual inspection showed these are look-alike, not duplicate, leaves, so
    they are NOT used for grouping (see LIMITATIONS.md)."""
    bits = np.array([imagehash.hex_to_hash(h).hash.flatten() for h in df["phash"]], dtype=np.uint8)
    dist = (bits[:, None, :] != bits[None, :, :]).sum(-1)
    ii, jj = np.where(np.triu(dist <= PHASH_MAX_HAMMING, k=1))
    return [(int(i), int(j), int(dist[i, j])) for i, j in zip(ii, jj)]


def group_near_duplicates(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """Union-find over human-confirmed same-leaf pairs (duplicate_review.csv)."""
    review = CLEAN / "duplicate_review.csv"
    idx = {p: i for i, p in enumerate(df["path"])}
    n = len(df)
    uf = UnionFind(n)
    n_yes = 0
    if review.exists():
        rv = pd.read_csv(review, dtype=str).fillna("")
        bad = set(rv["same_leaf"].str.lower()) - {"yes", "no"}
        if bad:
            raise SystemExit(f"duplicate_review.csv: same_leaf must be yes/no, found {bad}")
        for a, b in rv.loc[rv["same_leaf"].str.lower() == "yes", ["a", "b"]].itertuples(index=False):
            uf.union(idx[a], idx[b])
            n_yes += 1
    else:
        print("WARNING: data/clean/duplicate_review.csv missing -> all images singleton groups. "
              "Run src/part0_dup_candidates.py and review it.")
    roots = [uf.find(i) for i in range(n)]
    # Stable group ids ordered by first appearance.
    remap = {}
    gids = []
    for r in roots:
        remap.setdefault(r, len(remap))
        gids.append(remap[r])
    df = df.copy()
    df["group"] = gids
    df["group_size"] = df.groupby("group")["group"].transform("size")
    return df, n_yes


def _font(size: int):
    for name in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except OSError:
            continue
    return ImageFont.load_default()


def contact_sheet(paths: list[str], labels: list[str], title: str, out: Path,
                  cols: int = 6, rows: int = 6, thumb: int = 160) -> None:
    pad, cap, head = 6, 30, 34
    font, tfont = _font(11), _font(18)
    W = cols * (thumb + pad) + pad
    H = head + rows * (thumb + cap + pad) + pad
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    d.text((pad, 8), title, fill="black", font=tfont)
    for k, (p, lab) in enumerate(zip(paths, labels)):
        r, c = divmod(k, cols)
        x = pad + c * (thumb + pad)
        y = head + r * (thumb + cap + pad)
        with Image.open(ROOT / p) as im:
            t = im.convert("RGB").resize((thumb, thumb))
        sheet.paste(t, (x, y))
        for li, line in enumerate(lab.split("\n")[:2]):
            d.text((x, y + thumb + 2 + li * 13), line[:26], fill="black", font=font)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)


def make_contact_sheets(df: pd.DataFrame) -> list[str]:
    made = []
    per = 36
    for cls in CLASSES:
        sub = df[df["class"] == cls].reset_index(drop=True)
        pages = math.ceil(len(sub) / per)
        for pg in range(pages):
            chunk = sub.iloc[pg * per:(pg + 1) * per]
            labels = [f"{Path(p).name}\ng{g} (n={s})" for p, g, s in
                      zip(chunk["path"], chunk["group"], chunk["group_size"])]
            out = SHEETS / f"{cls.replace(' ', '_')}_p{pg + 1:02d}.jpg"
            contact_sheet(list(chunk["path"]), labels,
                          f"{cls}  page {pg + 1}/{pages}  (filename / near-dup group)", out)
            made.append(out.relative_to(ROOT).as_posix())
    return made


def make_duplicate_sheets(df: pd.DataFrame) -> None:
    multi = df[df["group_size"] > 1].sort_values(["group_size", "group"], ascending=[False, True])
    groups = list(dict.fromkeys(multi["group"]))
    # One sheet per up to 6 groups, one row per group (max 6 members shown).
    for s in range(0, len(groups), 6):
        paths, labels = [], []
        rows_used = 0
        for g in groups[s:s + 6]:
            mem = multi[multi["group"] == g].head(6)
            row_p = list(mem["path"]) + [None] * (6 - len(mem))
            row_l = [f"{Path(p).name}\n{c}" for p, c in zip(mem["path"], mem["class"])] + [""] * (6 - len(mem))
            paths += row_p
            labels += row_l
            rows_used += 1
        keep = [(p, l) for p, l in zip(paths, labels)]
        # contact_sheet needs real paths; draw blanks by filtering with positions.
        _dup_sheet(keep, rows_used, DUP_SHEETS / f"dup_groups_{s // 6 + 1:02d}.jpg",
                   f"Near-duplicate groups {s + 1}-{min(s + 6, len(groups))} of {len(groups)} (one row per group)")


def _dup_sheet(items, rows, out: Path, title: str, cols: int = 6, thumb: int = 160):
    pad, cap, head = 6, 30, 34
    font, tfont = _font(11), _font(16)
    W = cols * (thumb + pad) + pad
    H = head + rows * (thumb + cap + pad) + pad
    sheet = Image.new("RGB", (W, H), "white")
    d = ImageDraw.Draw(sheet)
    d.text((pad, 8), title, fill="black", font=tfont)
    for k, (p, lab) in enumerate(items):
        if p is None:
            continue
        r, c = divmod(k, cols)
        x = pad + c * (thumb + pad)
        y = head + r * (thumb + cap + pad)
        with Image.open(ROOT / p) as im:
            sheet.paste(im.convert("RGB").resize((thumb, thumb)), (x, y))
        for li, line in enumerate(lab.split("\n")[:2]):
            d.text((x, y + thumb + 2 + li * 13), line[:26], fill="black", font=font)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=90)


def load_exclusions() -> pd.DataFrame:
    f = CLEAN / "exclusions.csv"
    if not f.exists():
        f.write_text("path,reason\n", encoding="utf-8")
    ex = pd.read_csv(f, dtype=str).fillna("")
    return ex


def main() -> None:
    seed_everything(0)
    OUT.mkdir(parents=True, exist_ok=True)
    CLEAN.mkdir(parents=True, exist_ok=True)

    zip_path = ROOT / "data/raw/download/Jujubi Dataset with Verification.zip"
    zip_sha = sha256_of(zip_path)
    assert zip_sha == DATASET_ZIP_SHA256, f"SHA-256 mismatch: {zip_sha}"

    df = build_manifest()
    df, n_confirmed = group_near_duplicates(df)
    pairs = phash64_pairs(df)

    ex = load_exclusions()
    unknown = set(ex["path"]) - set(df["path"])
    if unknown:
        raise SystemExit(f"exclusions.csv lists paths not in manifest: {sorted(unknown)[:5]}")
    df["excluded"] = df["path"].isin(set(ex["path"]))
    df = df.merge(ex.rename(columns={"reason": "exclusion_reason"}), on="path", how="left")
    df["exclusion_reason"] = df["exclusion_reason"].fillna("")
    df.to_csv(CLEAN / "manifest.csv", index=False)

    pd.DataFrame([{"a": df.path[i], "b": df.path[j], "class_a": df["class"][i],
                   "class_b": df["class"][j], "hamming": d} for i, j, d in pairs]
                 ).to_csv(OUT / "REJECTED_rule_phash64_le6_pairs.csv", index=False)
    (OUT / "near_duplicate_pairs.csv").unlink(missing_ok=True)

    # Exact duplicates (identical bytes).
    md5_dups = df[df.duplicated("md5", keep=False)].sort_values("md5")
    md5_dups[["path", "class", "md5"]].to_csv(OUT / "exact_duplicates.csv", index=False)

    # Group statistics.
    gsizes = df.groupby("group").size()
    mixed = df.groupby("group")["class"].nunique()
    mixed_groups = mixed[mixed > 1].index.tolist()
    df[df["group"].isin(mixed_groups)].sort_values("group")[["group", "path", "class"]].to_csv(
        OUT / "cross_class_groups.csv", index=False)

    summary = []
    for cls in CLASSES:
        s = df[df["class"] == cls]
        summary.append({
            "class": cls,
            "images_before": len(s),
            "excluded": int(s["excluded"].sum()),
            "images_after": int((~s["excluded"]).sum()),
            "exact_dup_images": int(s["md5"].isin(md5_dups["md5"]).sum()),
            "in_near_dup_group": int((s["group_size"] > 1).sum()),
            "groups": s["group"].nunique(),
        })
    summ = pd.DataFrame(summary)
    tot = summ.drop(columns="class").sum()
    tot["groups"] = df["group"].nunique()
    summ.loc[len(summ)] = {"class": "TOTAL", **tot.to_dict()}
    summ.to_csv(OUT / "summary.csv", index=False)

    sheets = make_contact_sheets(df)
    for old in DUP_SHEETS.glob("*.jpg"):
        old.unlink()
    make_duplicate_sheets(df)

    info = {
        "zip_sha256": zip_sha,
        "zip_sha256_matches_expected": True,
        "n_images": len(df),
        "sizes": df.groupby(["width", "height"]).size().rename("n").reset_index().to_dict("records"),
        "modes": df["mode"].value_counts().to_dict(),
        "images_with_exif": int((df["exif_tags"] > 0).sum()),
        "verification_certificates": sorted(p.name for p in CERTS_DIR.iterdir()),
        "grouping_rule": "union-find over human-confirmed same-leaf pairs; candidates = "
                         "EfficientNet-B0 cosine >= 0.90 OR pHash-16 Hamming <= 40",
        "confirmed_same_leaf_pairs": n_confirmed,
        "REJECTED_rule_phash64_le6_pairs": len(pairs),
        "REJECTED_rule_note": "64-bit pHash <= 6 links visually different leaves; diagnostic only",
        "n_groups": int(df["group"].nunique()),
        "group_size_distribution": gsizes.value_counts().sort_index().to_dict(),
        "exact_duplicate_sets": int(md5_dups["md5"].nunique()),
        "cross_class_groups": len(mixed_groups),
        "n_contact_sheets": len(sheets),
        "n_excluded": int(df["excluded"].sum()),
    }
    (OUT / "part0_info.json").write_text(json.dumps(info, indent=2, default=int), encoding="utf-8")
    print(json.dumps(info, indent=2, default=int))
    print(summ.to_string(index=False))


if __name__ == "__main__":
    main()
