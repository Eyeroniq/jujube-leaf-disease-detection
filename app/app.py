"""Jujube leaf disease demo app (Streamlit).

Run from the project root:
    .venv\\Scripts\\python.exe -m streamlit run app/app.py --server.address 127.0.0.1
Uses only local files (cached NASA POWER weather and trained models); no network calls.
"""
from __future__ import annotations

import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image, ImageOps

from common import CLASSES

st.set_page_config(page_title="Jujube Leaf Disease Detection", page_icon="🍃", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2rem; max-width: 1200px;}
.pred-label {font-size: 0.85rem; opacity: 0.7; margin-bottom: 0.1rem;}
.pred-value {font-size: 1.6rem; font-weight: 700; line-height: 1.2; overflow-wrap: normal; word-break: keep-all;}
.pred-value.small {font-size: 1.15rem;}
.rules td, .rules th {font-size: 0.85rem; vertical-align: top; padding: 0.35rem 0.5rem;}
.pred-conf {font-size: 0.95rem; opacity: 0.8;}
.bar-row {display: flex; align-items: center; gap: 0.5rem; margin: 0.25rem 0;}
.bar-name {width: 8.5rem; font-size: 0.85rem;}
.bar-track {flex: 1; height: 0.65rem; border-radius: 0.4rem; background: rgba(128,128,128,0.18); overflow: hidden;}
.bar-fill {height: 100%; border-radius: 0.4rem; background: #3b82f6;}
.bar-fill.top {background: #16a34a;}
.bar-pct {width: 3rem; text-align: right; font-size: 0.85rem; font-variant-numeric: tabular-nums;}
</style>
""", unsafe_allow_html=True)

SITES = {"Dhaka, Bangladesh (DIU)": "diu", "Rahuri, Maharashtra (MPKV)": "rahuri"}


@st.cache_resource
def five_class():
    from inference import FiveClass
    return FiveClass.for_app()


@st.cache_resource
def env_multimodal():
    from inference import EnvMultimodal
    return EnvMultimodal()


def env_for(site: str, d) -> tuple | None:
    from weather_context import env_for as _env
    return _env(site, pd.Timestamp(d))


def bars(probs: np.ndarray) -> str:
    order = np.argsort(-probs)
    top = order[0]
    rows = "".join(
        f'<div class="bar-row"><div class="bar-name">{CLASSES[i]}</div>'
        f'<div class="bar-track"><div class="bar-fill{" top" if i == top else ""}" style="width:{probs[i] * 100:.1f}%"></div></div>'
        f'<div class="bar-pct">{probs[i] * 100:.0f}%</div></div>' for i in order)
    return rows


def prediction_card(title: str, probs: np.ndarray, note: str | None = None, small: bool = False) -> None:
    with st.container(border=True):
        k = int(probs.argmax())
        st.markdown(f'<div class="pred-label">{title}</div>'
                    f'<div class="pred-value{" small" if small else ""}">{CLASSES[k]}</div>'
                    f'<div class="pred-conf">confidence {probs[k] * 100:.0f}%</div>', unsafe_allow_html=True)
        st.markdown(bars(probs), unsafe_allow_html=True)
        if note:
            st.caption(note)


# ------------------------------------------------------------------ header
st.title("🍃 Jujube Leaf Disease Detection")
st.markdown("Upload a photo of a jujube leaf. The model identifies **Anthracnose, Powdery Mildew, Yellow Leaf, "
            "Insect Damage** or **Healthy**, from the image alone and from the image combined with the weather of "
            "the two weeks before the photo.")

# ------------------------------------------------------------------ inputs
left, right = st.columns([1, 1], gap="large")
with left:
    st.subheader("Leaf photo")
    up = st.file_uploader("One leaf on a plain background works best", type=["jpg", "jpeg", "png", "webp", "bmp"])
    examples = {"—": None, "Anthracnose leaf (Dhaka)": "data/test/anthracnose/anthracnose_05.jpg",
                "Powdery mildew leaf (Dhaka)": "data/test/powdery_mildew/powdery_mildew_02.jpg",
                "Healthy leaf (Dhaka)": "data/test/healthy/healthy_03.jpg"}
    ex = None if up else st.selectbox("…or try an example leaf", list(examples))
    src = up if up else (ROOT / examples[ex] if ex and examples[ex] else None)
    exif_dt = exif_lat = exif_site = None
    img = None
    if src is not None:
        from weather_context import exif_date_gps, site_from_gps
        raw = Image.open(src)
        exif_dt, exif_lat, exif_lon = exif_date_gps(raw)
        exif_site, _ = site_from_gps(exif_lat, exif_lon)
        img = ImageOps.exif_transpose(raw).convert("RGB")
        st.image(img, width=300)

with right:
    st.subheader("Place and date")
    names = list(SITES)
    site_name = st.selectbox("Location", names, index=1 if exif_site == "rahuri" else 0)
    site = SITES[site_name]
    default = exif_dt.date() if exif_dt else date(2025, 11, 1)
    d = st.date_input("Photo date", value=min(max(default, date(2015, 1, 15)), date(2025, 12, 31)),
                      min_value=date(2015, 1, 15), max_value=date(2025, 12, 31))
    if exif_dt:
        st.caption(f"Date read from the photo: {exif_dt:%d %b %Y}"
                   + (f" · GPS {exif_lat:.3f}, {exif_lon:.3f}" if exif_lat is not None else ""))
    env = env_for(site, d)
    if env:
        f, note, note_clip, risk, (spm, san) = env
        st.markdown(f"**Weather, 14 days before** · {f['season']} season · NASA POWER")
        m1, m2 = st.columns(2)
        m1.metric("Temperature (min–max)", f"{f['tmin']:.0f}–{f['tmax']:.0f} °C")
        m2.metric("Morning humidity", f"{f['rh_morning']:.0f} %")
        m3, m4 = st.columns(2)
        m3.metric("Rain", f"{f['rain']:.0f} mm")
        m4.metric("Rain days", f"{f['rainy_days']}")
        r1, r2 = st.columns(2)
        r1.metric("Powdery mildew weather risk", f"{spm * 100:.0f}%")
        r2.metric("Anthracnose weather risk", f"{san * 100:.0f}%")

# ------------------------------------------------------------------ results
st.divider()
if img is None:
    st.info("Upload a leaf photo to see the prediction.")
else:
    fc = five_class()
    r5 = fc.predict(img, cam=True)
    p_img = np.array([r5["probs"][c] for c in CLASSES])
    mm = env_multimodal() if env else None
    p_mm = mm.predict(p_img, f) if mm is not None else None

    tab1, tab2, tab3 = st.tabs(["Prediction", "What-if weather", "About the models"])
    with tab1:
        c1, c2, c3 = st.columns([1, 1, 0.9], gap="medium")
        with c1:
            prediction_card("Image only", p_img)
        with c2:
            if p_mm is not None:
                prediction_card(f"Image + weather · {pd.Timestamp(d):%d %b %Y}, {site_name.split(',')[0]}", p_mm)
            else:
                st.info("No weather available for this date.")
        with c3:
            from pytorch_grad_cam.utils.image import show_cam_on_image
            st.image(show_cam_on_image(r5["rgb224"], r5["cam"], use_rgb=True),
                     caption="Where the model looked (Grad-CAM)", use_container_width=True)
        if r5["unknown"]:
            st.warning("The image model is not confident about this leaf. It may show something outside the five "
                       "classes, or the photo may differ from the training photos.")

    with tab2:
        st.markdown("The same leaf under different weather. Weather mainly changes the answer for leaves the image "
                    "alone finds ambiguous.")
        scen = {"Humid monsoon · 15 Aug 2024": "2024-08-15", "Post-monsoon · 20 Oct 2025": "2025-10-20",
                "Cool dry winter · 15 Jan 2025": "2025-01-15", "Hot dry pre-monsoon · 20 Mar 2025": "2025-03-20"}
        cols = st.columns(len(scen))
        for col, (k, dd) in zip(cols, scen.items()):
            e2 = env_for(site, dd)
            with col:
                if e2 and mm is not None:
                    w = e2[0]
                    prediction_card(k, mm.predict(p_img, w), small=True,
                                    note=f"{w['tmin']:.0f}–{w['tmax']:.0f} °C · RH {w['rh_morning']:.0f}% · rain "
                                         f"{w['rain']:.0f} mm · mildew risk {e2[4][0] * 100:.0f}% · anthracnose risk "
                                         f"{e2[4][1] * 100:.0f}%")

        st.markdown("#### Where these weather rules come from")
        st.markdown("""
<table class="rules">
<tr><th>Disease</th><th>Weather rule used</th><th>Source</th></tr>
<tr><td><b>Powdery mildew</b></td>
<td>Risk rises with warm nights (min temp), humid mornings and evenings, wind and cloudy skies over the 2 weeks
before. Each factor is weighted by the correlation the study measured (min temp 0.79, morning humidity 0.74,
wind 0.74, sunshine −0.71, evening humidity 0.57).</td>
<td>More, Walunj, Deore &amp; Joshi (2022). Effect of meteorological variables on powdery mildew disease intensity
of ber at Rahuri, Maharashtra. <i>J. Agrometeorology</i> 24(2):211–213.
<a href="https://doi.org/10.54386/jam.v24i2.384">doi:10.54386/jam.v24i2.384</a><br>
Field study on ber (jujube), 2 seasons; we re-checked it against NASA POWER weather at Rahuri
(pooled r = 0.47, p = 0.02).</td></tr>
<tr><td><b>Anthracnose</b></td>
<td>Daily temperature response of the fungus (none below 9 °C, best at 26.7 °C, none above 38 °C) multiplied by
the share of wet days (rain ≥ 1 mm or ≥ 6 h above 90 % humidity).</td>
<td>Salotti, Ji &amp; Rossi (2022). Temperature requirements of <i>Colletotrichum</i> spp. belonging to different
clades. <i>Front. Plant Sci.</i> 13:953760.
<a href="https://doi.org/10.3389/fpls.2022.953760">doi:10.3389/fpls.2022.953760</a> (lab cardinal temperatures,
<i>C. gloeosporioides</i> clade).<br>
Nuangmek et al. (2025). Fungal pathogens causing postharvest anthracnose and fruit rot in Indian jujube.
<i>Front. Plant Sci.</i> 16:1634557.
<a href="https://doi.org/10.3389/fpls.2025.1634557">doi:10.3389/fpls.2025.1634557</a>: jujube anthracnose is
caused by <i>C. siamense</i> and <i>C. fructicola</i>, both in that clade.<br>
Curve shape: Yan &amp; Hunt (1999), <i>Annals of Botany</i> 84:607–614.</td></tr>
<tr><td><b>Healthy</b></td><td>The lower the two disease risks, the higher the healthy score
(1 − the larger risk).</td><td>Derived from the two rules above.</td></tr>
<tr><td><b>Yellow leaf</b></td><td>More likely after dry spells.</td>
<td>Clifford, Arndt, Popp &amp; Jones (2002). Mucilages and polysaccharides in <i>Ziziphus</i> species.
<i>J. Exp. Bot.</i> 53(366):131–138. <a href="https://doi.org/10.1093/jexbot/53.366.131">doi:10.1093/jexbot/53.366.131</a>:
drought-stressed <i>Z. mauritiana</i> (ber) shed their leaves (potted trees, glasshouse).<br>
Song et al. (2023). Effects of drought stress on the growth and physiological characteristics of grafted
<i>Ziziphus jujuba</i> var. <i>inermis</i>. <i>Hortic. Sci. Technol.</i> 41(1):11–26.
<a href="https://doi.org/10.7235/HORT.20230002">doi:10.7235/HORT.20230002</a>: drought lowered leaf chlorophyll
(growth chamber).<br>
Zhou et al. (2026). <i>Front. Plant Sci.</i> 17:1901882.
<a href="https://doi.org/10.3389/fpls.2026.1901882">doi:10.3389/fpls.2026.1901882</a>: leaf yellowing in
drought-stressed sour jujube seedlings.</td></tr>
<tr><td><b>Insect damage</b></td><td>No weather rule.</td><td>—</td></tr>
</table>
""", unsafe_allow_html=True)
        st.caption("Weather values: NASA POWER (daily reanalysis, ~0.5° grid) for the 14 days before each date.")

    with tab3:
        st.markdown("**Image model.** DenseNet-121 trained on the Anik et al. (2026) jujube leaf dataset plus 993 "
                    "photos from the Dhaka dataset (Mendeley 58py9f3nsy), with the leaf cropped from the background. "
                    "On 39 independent Dhaka photos it is 78 % accurate (mean of 3 training runs).")
        st.markdown("**Weather model.** NASA POWER weather of the 14 days before the photo, combined with the image "
                    "model. Disease–weather rules: powdery mildew from More et al. (2022, Rahuri); anthracnose from "
                    "Salotti et al. (2022) lab temperatures for the *Colletotrichum gloeosporioides* group, the group "
                    "of the jujube pathogens in Nuangmek et al. (2025); yellow leaf: more likely after dry spells, in line with "
                    "drought studies showing leaf yellowing and leaf drop in jujube (Clifford et al. 2002; Song et al. "
                    "2023; Zhou et al. 2026).")
        st.dataframe(pd.DataFrame({
            "Image only": ["86.3%", "77.8%"], "Image + weather": ["92.3%", "86.5%"]},
            index=["Original dataset test split", "39 Dhaka photos"]), use_container_width=True)

st.divider()
st.caption("Weather: NASA Langley Research Center (LaRC) POWER Project, funded through the NASA Earth Science Division. "
           "Images: Anik et al. (2026), Mendeley Data V4, CC BY 4.0. Class names are the dataset authors' labels.")
