r"""Re-digitise More et al. (2022) Fig. 1 bar heights from the raster image in the PDF.

Image: extracted from data/raw/papers/more2022/More2022_JAM_24-2_211.pdf (page 2).
Calibration: y-axis tick marks at 0 and 70 % located from dark pixels left of the axis.
Bars: red (2018-19) / green (2019-20) pixel masks; top = first row where >=60 % of the
bar's central columns are bar-coloured. Updates data/weather/more2022_fig1_digitised.csv
(column di_redigitised). Run: .venv\Scripts\python.exe -I src/part3_digitise_fig1.py
"""
from __future__ import annotations
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
import pandas as pd
import pymupdf
from PIL import Image
from common import ROOT, RESULTS, WEATHER

PDF = ROOT / "data/raw/papers/more2022/More2022_JAM_24-2_211.pdf"
OUT = RESULTS / "part3" / "digitise"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    doc = pymupdf.open(PDF)
    xref = doc[1].get_images(full=True)[0][0]
    raw = doc.extract_image(xref)
    (OUT / "fig1_raw.jpeg").write_bytes(raw["image"])
    im = np.asarray(Image.open(OUT / "fig1_raw.jpeg").convert("RGB")).astype(int)
    H, W, _ = im.shape
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    gray = im.mean(-1)
    dark = gray < 200  # axis/ticks are mid-grey (~155)

    def longest_run(col):
        best = cur = 0
        for v in col:
            cur = cur + 1 if v else 0
            best = max(best, cur)
        return best

    # y-axis line: column (left quarter) with the longest contiguous grey run.
    ax_x = int(np.argmax([longest_run(dark[:, x]) for x in range(W // 4)]))
    # Tick marks: rows where every pixel in a short segment left of the axis is grey.
    tick_rows = np.where(dark[:, ax_x - 10: ax_x - 3].all(1))[0]
    groups = np.split(tick_rows, np.where(np.diff(tick_rows) > 2)[0] + 1)
    ticks = sorted(float(g.mean()) for g in groups if len(g) and 5 < g.mean() < H - 5)  # drop image border
    assert len(ticks) == 8, f"expected 8 ticks (0..70), got {len(ticks)}: {ticks}"
    y70, y0 = ticks[0], ticks[-1]
    spacing = np.diff(ticks)
    px_per_unit = (y0 - y70) / 70.0

    red = (R > 150) & (G < 120) & (B < 120)
    green = (G > 150) & (R > 110) & (R < 200) & (B < 120)
    # x-axis category boundaries: grey tick marks just below the x-axis line.
    below = dark[int(round(y0)) + 3: int(round(y0)) + 9].all(0)
    tcols = np.where(below)[0]
    tgroups = np.split(tcols, np.where(np.diff(tcols) > 2)[0] + 1)
    xticks = sorted(float(g.mean()) for g in tgroups
                    if len(g) and len(g) < 8 and ax_x - 3 <= g.mean() < W - 5)  # drop label digits, border
    assert len(xticks) == 16, f"expected 16 x ticks (15 categories), got {len(xticks)}: {xticks}"
    rows = []
    for name, mask, season in (("red", red, 2018), ("green", green, 2019)):
        cols = np.where(mask[int(y70):int(y0) - 2].sum(0) > 5)[0]
        runs = np.split(cols, np.where(np.diff(cols) > 1)[0] + 1)
        for run in runs:
            if len(run) < 10:
                continue
            c0, c1 = run[0], run[-1]
            mid = slice(c0 + (c1 - c0) // 4, c1 - (c1 - c0) // 4 + 1)
            frac = mask[:, mid].mean(1)
            # Scan up from just above the baseline; allow gaps of <= 3 rows.
            y = int(y0) - 3
            if frac[y] < 0.3:
                continue  # legend square or noise: not touching the baseline
            top, gap = y, 0
            while y > 0:
                y -= 1
                if frac[y] >= 0.3:
                    top, gap = y, 0
                else:
                    gap += 1
                    if gap > 3:
                        break
            value = (y0 - top) / px_per_unit
            cx = (c0 + c1) / 2
            k = int(np.searchsorted(xticks, cx)) - 1
            assert 0 <= k < 15
            rows.append({"season_year": season, "smw": 33 + k, "di_pixel": round(value, 2),
                         "x0": int(c0), "x1": int(c1), "top_px": int(top)})
    dig = pd.DataFrame(rows).sort_values(["season_year", "smw"])
    dig.to_csv(OUT / "fig1_pixel_measurements.csv", index=False)
    print(f"axis x={ax_x}, y0={y0:.1f}, y70={y70:.1f}, tick spacing px: {np.round(spacing, 1)}")
    print(dig.to_string(index=False))

    t = pd.read_csv(WEATHER / "more2022_fig1_digitised.csv")
    t = t.drop(columns=["di_redigitised"]).merge(
        dig[["season_year", "smw", "di_pixel"]].rename(columns={"di_pixel": "di_redigitised"}),
        on=["season_year", "smw"], how="left")
    missing = t[t.di_redigitised.isna()]
    assert missing.empty, f"bars not found: {missing}"
    extra = set(map(tuple, dig[["season_year", "smw"]].values)) - set(map(tuple, t[["season_year", "smw"]].values))
    assert not extra, f"unexpected bars {extra}"
    t["diff_vs_brief"] = (t.di_redigitised - t.di_brief).round(2)
    t.to_csv(WEATHER / "more2022_fig1_digitised.csv", index=False)
    print(t.to_string(index=False))

    # Overlay for visual verification.
    vis = Image.open(OUT / "fig1_raw.jpeg").convert("RGB")
    from PIL import ImageDraw
    dr = ImageDraw.Draw(vis)
    for r in dig.itertuples():
        dr.line([(r.x0, r.top_px), (r.x1, r.top_px)], fill=(0, 0, 255), width=3)
        dr.text((r.x0, r.top_px - 14), f"{r.di_pixel:.1f}", fill=(0, 0, 255))
    vis.save(OUT / "fig1_digitised_overlay.png")


if __name__ == "__main__":
    main()
