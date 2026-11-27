"""Extra sheets for training_images_metadata.xlsx (used by make_metadata_xlsx.py):
  * Rahuri powdery mildew  - More et al. (2022) disease index + NASA POWER weather (Part 3 data)
  * Anthracnose lab experiment - Salotti et al. (2022) cardinal temperatures, response curve, DIU monthly values
"""
from __future__ import annotations

import calendar
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd
from openpyxl.chart import LineChart, Reference
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

from common import RESULTS
from weather import AN_CARDINAL

F = Font(name="Arial", size=10)
B = Font(name="Arial", size=10, bold=True)
TITLE = Font(name="Arial", size=12, bold=True)
HFONT = Font(name="Arial", size=10, bold=True, color="FFFFFF")
HFILL = PatternFill("solid", fgColor="2F5496")


def header(ws, row, col0, names):
    for j, t in enumerate(names):
        c = ws.cell(row, col0 + j, t)
        c.font, c.fill = HFONT, HFILL
        c.alignment = Alignment(wrap_text=True, vertical="top")


def add_rahuri(wb) -> None:
    obs = pd.read_csv(RESULTS / "part3" / "observations_with_weather.csv")
    cor = pd.read_csv(RESULTS / "part3" / "correlations_published_vs_ours.csv")
    ws = wb.create_sheet("Rahuri powdery mildew")
    notes = [
        "Ber (Indian jujube) powdery mildew at MPKV Rahuri, Maharashtra: disease index vs NASA POWER weather",
        "Disease index (%): More et al. (2022) Fig. 1, measured on FRUIT, cv. Chhuhara, 2 seasons. 'stated in text' = value "
        "given in the paper; 're-digitised' = read from the figure by pixel measurement (src/part3_digitise_fig1.py).",
        "Weather: NASA POWER at 19.38 N, 74.64 E (same grid cell as Rahuri) for the 2 standard meteorological weeks (SMW) "
        "before the observation week, as in the paper. SMW 1 = 1-7 Jan.",
        "S_pm = powdery-mildew weather score (weights = the paper's published correlations; Part 3).",
    ]
    for k, t in enumerate(notes):
        ws.append([t])
        ws.cell(ws.max_row, 1).font = TITLE if k == 0 else F
    ws.append([])
    cols = ["season", "SMW (week)", "observation week", "weather window (2 weeks before)", "disease index (%)",
            "disease index source", "mean max temp (C)", "mean min temp (C)", "mean temp (C)", "mean RH 07:00 (%)",
            "mean RH 14:00 (%)", "mean wind 2 m (m/s)", "clearness index KT", "total rain (mm)", "rain days (>=2.5 mm)",
            "hours/day RH>=90%", "Kumar favourable-day fraction", "wet-day fraction", "S_pm score"]
    hr = ws.max_row + 1
    header(ws, hr, 1, cols)
    for _, r in obs.iterrows():
        y0 = pd.Timestamp(f"{int(r.season_year)}-01-01")
        wk = lambda w: y0 + pd.Timedelta(days=7 * (int(w) - 1))
        ws.append([r.season, int(r.smw), f"{wk(r.smw).date()} to {(wk(r.smw) + pd.Timedelta(days=6)).date()}",
                   f"{wk(r.smw - 2).date()} to {(wk(r.smw) - pd.Timedelta(days=1)).date()}", round(r.di, 2), r.di_source,
                   *[round(float(r[c]), 2) for c in ("tmax", "tmin", "tmean", "rh_morning", "rh_evening", "wind", "kt", "rain")],
                   int(r.rainy_days), round(r.hours_rh90, 2), round(r.kumar_fav_frac, 3), round(r.wet_frac, 3),
                   round(r.S_pm, 3)])
    last = ws.max_row
    for row in ws.iter_rows(min_row=hr + 1, max_row=last):
        for c in row:
            c.font = F
    ws.append([])
    ws.append(["Correlation with the disease index (Pearson r)"])
    ws.cell(ws.max_row, 1).font = B
    h2 = ws.max_row + 1
    header(ws, h2, 1, ["variable", "published r (More et al. 2022, pooled)", "our r, pooled (NASA POWER)", "our p",
                       "our r 2018-19", "our r 2019-20"])
    for _, r in cor.iterrows():
        ws.append([r.variable, None if pd.isna(r.published_r_pooled) else float(r.published_r_pooled),
                   round(r.ours_r_pooled, 3), round(r.ours_p, 3), round(r.ours_r_2018_19, 3), round(r.ours_r_2019_20, 3)])
        for c in ws[ws.max_row]:
            c.font = F
    ws.append([])
    i = ws.max_row + 1
    ws.cell(i, 1, "Check: pooled r of S_pm with the disease index, recomputed by Excel from the weekly table").font = F
    ws.cell(i, 3, f"=CORREL(E{hr + 1}:E{last},S{hr + 1}:S{last})").font = F
    ws.cell(i, 3).number_format = "0.000"
    for j, wdt in enumerate([34, 12, 24, 26, 12, 20] + [12] * 13, 1):
        ws.column_dimensions[get_column_letter(j)].width = wdt
    ws.row_dimensions[hr].height = 45
    ws.freeze_panes = ws.cell(hr + 1, 3)


def add_anthracnose(wb) -> None:
    ws = wb.create_sheet("Anthracnose lab experiment")
    notes = [
        "Anthracnose (Colletotrichum): temperature response from a laboratory experiment",
        "Source: Salotti, I., Ji, T., Rossi, V. (2022). Temperature requirements of Colletotrichum spp. belonging to "
        "different clades. Front. Plant Sci. 13:953760 (lab: conidial germination and infection; C. gloeosporioides clade).",
        "Curve: Yan & Hunt (1999) temperature response (0 = no development, 1 = optimum), our modelling choice. Used in the "
        "anthracnose weather score S_an = mean daily response(Tmean) x wet-day fraction.",
        "Wet day (secondary sources): rain >= 1 mm or >= 6 hours with RH >= 90 %.",
        "",
        "Cardinal temperatures (C): edit the blue cells and the curve updates",
    ]
    for k, t in enumerate(notes):
        ws.append([t])
        ws.cell(ws.max_row, 1).font = TITLE if k == 0 else (B if k == 5 else F)
    for name, v in zip(("Tmin (minimum)", "Topt (optimum)", "Tmax (maximum)"), AN_CARDINAL):
        ws.append([name, v])
        ws.cell(ws.max_row, 1).font = F
        ws.cell(ws.max_row, 2).font = Font(name="Arial", size=10, color="0000FF")
    # cardinal temperatures are in B7:B9
    assert ws["B7"].value == AN_CARDINAL[0] and ws["B9"].value == AN_CARDINAL[2]
    ws.append([])
    h = ws.max_row + 1
    header(ws, h, 1, ["temperature (C)", "relative germination / infection (0-1)"])
    for t in range(5, 41):
        i = ws.max_row + 1
        ws.cell(i, 1, t).font = F
        c = ws.cell(i, 2, f"=IF(OR(A{i}<=$B$7,A{i}>=$B$9),0,(($B$9-A{i})/($B$9-$B$8))*((A{i}-$B$7)/($B$8-$B$7))"
                          f"^(($B$8-$B$7)/($B$9-$B$8)))")
        c.font, c.number_format = F, "0.000"
    lastr = ws.max_row
    ch = LineChart()
    ch.title = "Anthracnose temperature response (Salotti et al. 2022)"
    ch.y_axis.title = "relative response"
    ch.x_axis.title = "temperature (C)"
    ch.add_data(Reference(ws, min_col=2, min_row=h, max_row=lastr), titles_from_data=True)
    ch.set_categories(Reference(ws, min_col=1, min_row=h + 1, max_row=lastr))
    ch.roundedCorners = False
    ch.legend = None
    ch.title.overlay = False
    ch.x_axis.title.overlay = False
    ch.y_axis.title.overlay = False
    ch.x_axis.delete = False
    ch.y_axis.delete = False
    ch.height, ch.width = 9, 18
    ws.add_chart(ch, "D11")

    w = pd.read_csv(RESULTS / "part2" / "env" / "diu_windows.csv", parse_dates=["end"])
    mon = w.groupby(w.end.dt.month)[["tmean", "an_temp", "wet_frac", "S_an"]].mean().round(3)
    r0 = 31
    ws.cell(r0, 4, "Applied to NASA POWER at DIU, Dhaka: mean of 14-day windows ending in each month, 2015-2025").font = B
    header(ws, r0 + 1, 4, ["month", "mean temp (C)", "temperature response", "wet-day fraction", "S_an score"])
    for k, (m, r) in enumerate(mon.iterrows()):
        for j, v in enumerate([calendar.month_abbr[m], r.tmean, r.an_temp, r.wet_frac, r.S_an]):
            ws.cell(r0 + 2 + k, 4 + j, v).font = F
    ws.column_dimensions["A"].width = 18
    ws.column_dimensions["B"].width = 24
    for col in "DEFGH":
        ws.column_dimensions[col].width = 16
