"""Dataset access and group-aware stratified splits (shared by Parts 1, 2, 4)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
from PIL import Image
from sklearn.model_selection import train_test_split

from common import CLASSES, CLEAN, ROOT

SPLITS = CLEAN / "splits"
SEEDS = (0, 1, 2)


def load_manifest(classes: list[str] | None = None) -> pd.DataFrame:
    m = pd.read_csv(CLEAN / "manifest.csv")
    m = m[~m["excluded"]].reset_index(drop=True)
    if classes is not None:
        m = m[m["class"].isin(classes)].reset_index(drop=True)
    return m


def make_split(m: pd.DataFrame, seed: int, val: float = 0.15, test: float = 0.15) -> pd.Series:
    """Group-aware stratified 70/15/15. Groups are single-class (verified in Part 0),
    so splitting group ids stratified by the group's class keeps every group in one split."""
    g = m.groupby("group")["class"].agg(lambda s: s.iloc[0])
    assert (m.groupby("group")["class"].nunique() == 1).all(), "cross-class group found"
    # Sizes in images ~ sizes in groups because almost all groups are singletons.
    g_trv, g_te = train_test_split(g.index, test_size=test, stratify=g.values, random_state=seed)
    g_tr, g_va = train_test_split(g_trv, test_size=val / (1 - test), stratify=g.loc[g_trv].values,
                                  random_state=seed)
    lab = pd.Series("train", index=g.index)
    lab.loc[g_va] = "val"
    lab.loc[g_te] = "test"
    return m["group"].map(lab).rename("split")


def get_split(seed: int) -> pd.DataFrame:
    """Return manifest (non-excluded) with a 'split' column; cached to data/clean/splits/."""
    SPLITS.mkdir(parents=True, exist_ok=True)
    f = SPLITS / f"split_seed{seed}.csv"
    m = load_manifest()
    if f.exists():
        s = pd.read_csv(f)
        if list(s["path"]) == list(m["path"]):
            m["split"] = s["split"].values
            return m
    m["split"] = make_split(m, seed).values
    m[["path", "class", "group", "split"]].to_csv(f, index=False)
    # Leakage checks.
    for a in ("train", "val", "test"):
        for b in ("train", "val", "test"):
            if a < b:
                ga = set(m.loc[m.split == a, "group"])
                gb = set(m.loc[m.split == b, "group"])
                assert not (ga & gb), f"group leak between {a} and {b}"
                assert not (set(m.loc[m.split == a, "md5"]) & set(m.loc[m.split == b, "md5"]))
    return m


def labels_of(m: pd.DataFrame, classes: list[str] = CLASSES) -> np.ndarray:
    idx = {c: i for i, c in enumerate(classes)}
    return m["class"].map(idx).to_numpy()


_CACHE: dict[str, torch.Tensor] = {}


def load_uint8_tensor(path: str) -> torch.Tensor:
    """224x224 RGB as uint8 CHW tensor (images are already 224x224)."""
    if path not in _CACHE:
        with Image.open(ROOT / path) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.uint8).copy()
        _CACHE[path] = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
    return _CACHE[path]


def write_split_summary() -> None:
    rows = []
    for s in SEEDS:
        m = get_split(s)
        t = m.groupby(["split", "class"]).size().unstack(fill_value=0)
        for split, r in t.iterrows():
            rows.append({"seed": s, "split": split, **r.to_dict(), "total": int(r.sum())})
    out = pd.DataFrame(rows)
    out.to_csv(CLEAN / "splits" / "split_summary.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    write_split_summary()
