"""Build report/index.html - a self-contained results page (figures embedded as base64).

Run:  .venv\\Scripts\\python.exe -I src/make_report.py
"""
from __future__ import annotations

import base64
import html
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from common import RESULTS, ROOT

OUT = ROOT / "report" / "index.html"


def img(path: Path, caption: str, simulated: bool = False) -> str:
    if not path.exists():
        return f'<p class="missing">Figure not available: {html.escape(str(path.relative_to(ROOT)))}</p>'
    b64 = base64.b64encode(path.read_bytes()).decode()
    badge = '<span class="badge sim">SIMULATED</span> ' if simulated else ""
    return (f'<figure class="{"sim" if simulated else ""}"><img src="data:image/png;base64,{b64}" alt="{html.escape(caption)}">'
            f'<figcaption>{badge}{html.escape(caption)}</figcaption></figure>')


def table(df: pd.DataFrame, cls: str = "", floatfmt: str = "{:.3f}") -> str:
    def f(v):
        if isinstance(v, float):
            return "" if pd.isna(v) else floatfmt.format(v)
        return html.escape(str(v))
    head = "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns)
    body = "".join("<tr>" + "".join(f"<td>{f(v)}</td>" for v in r) + "</tr>" for r in df.itertuples(index=False))
    return f'<div class="tw"><table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def md_to_html(text: str) -> str:
    out, in_list = [], False
    for line in text.splitlines():
        s = line.rstrip()
        def inline(t):
            t = html.escape(t)
            t = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", t)
            t = re.sub(r"\*(.+?)\*", r"<em>\1</em>", t)
            t = re.sub(r"`(.+?)`", r"<code>\1</code>", t)
            return t
        if s.startswith("- "):
            if not in_list:
                out.append("<ul>")
                in_list = True
            out.append(f"<li>{inline(s[2:])}</li>")
            continue
        if in_list and s.startswith("  "):
            out[-1] = out[-1].replace("</li>", " " + inline(s.strip()) + "</li>")
            continue
        if in_list:
            out.append("</ul>")
            in_list = False
        if s.startswith("### "):
            out.append(f"<h4>{inline(s[4:])}</h4>")
        elif s.startswith("## "):
            out.append(f"<h3>{inline(s[3:])}</h3>")
        elif s.startswith("# "):
            continue
        elif s:
            out.append(f"<p>{inline(s)}</p>")
    if in_list:
        out.append("</ul>")
    return "\n".join(out)


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


CSS = """
:root{--bg:#ffffff;--fg:#1d2430;--muted:#5b6575;--card:#f5f7fa;--line:#d9dee6;--accent:#2f5d9e;
--sim:#b03a2e;--simbg:#fdecea;--real:#1e7d4f;--realbg:#e6f4ec;--ctl:#7a5c00;--ctlbg:#fff4d6}
@media (prefers-color-scheme: dark){:root:not([data-theme="light"]){--bg:#14181f;--fg:#e4e8ef;--muted:#9aa4b4;
--card:#1d232c;--line:#2e3744;--accent:#7fa7d9;--sim:#ff8a7a;--simbg:#3a1f1c;--real:#6fd3a0;--realbg:#173326;
--ctl:#f0c95a;--ctlbg:#352c12}}
:root[data-theme="dark"]{--bg:#14181f;--fg:#e4e8ef;--muted:#9aa4b4;--card:#1d232c;--line:#2e3744;--accent:#7fa7d9;
--sim:#ff8a7a;--simbg:#3a1f1c;--real:#6fd3a0;--realbg:#173326;--ctl:#f0c95a;--ctlbg:#352c12}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:15px/1.55 system-ui,-apple-system,
"Segoe UI",Roboto,sans-serif}main{max-width:1100px;margin:0 auto;padding:24px 16px 80px}
h1{font-size:1.7rem;margin:.2em 0}h2{margin-top:2.2em;padding-top:.6em;border-top:2px solid var(--line)}
h3{margin-top:1.6em}a{color:var(--accent)}nav{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--line);
padding:8px 16px;z-index:5;overflow-x:auto;white-space:nowrap}nav a{margin-right:14px;font-size:.9rem;text-decoration:none}
.banner{background:var(--simbg);color:var(--sim);border:1px solid var(--sim);border-radius:8px;padding:10px 14px;font-weight:600}
.badge{display:inline-block;font-size:.72rem;font-weight:700;letter-spacing:.04em;border-radius:4px;padding:1px 6px;
vertical-align:middle}.badge.sim{background:var(--simbg);color:var(--sim);border:1px solid var(--sim)}
.badge.real{background:var(--realbg);color:var(--real);border:1px solid var(--real)}
.badge.ctl{background:var(--ctlbg);color:var(--ctl);border:1px solid var(--ctl)}
.card{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px 16px;margin:12px 0}
figure{margin:16px 0;background:var(--card);border:1px solid var(--line);border-radius:8px;padding:8px}
figure.sim{border:2px solid var(--sim)}figure img{max-width:100%;height:auto;display:block;margin:0 auto;background:#fff;border-radius:4px}
figcaption{font-size:.85rem;color:var(--muted);margin-top:6px}.tw{overflow-x:auto;margin:10px 0}
table{border-collapse:collapse;font-size:.82rem;min-width:100%}th,td{border:1px solid var(--line);padding:4px 7px;text-align:left;
vertical-align:top}th{background:var(--card);position:sticky;top:0}tr.sel td{font-weight:700}
.muted{color:var(--muted)}.missing{color:var(--sim);font-style:italic}code{font-size:.85em}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:12px}@media (max-width:760px){.grid2{grid-template-columns:1fr}}
"""


def main() -> None:
    p0 = RESULTS / "part0"
    p1 = RESULTS / "part1"
    p2 = RESULTS / "part2"
    p3 = RESULTS / "part3"
    p4 = RESULTS / "part4"
    info0 = read_json(p0 / "part0_info.json") or {}
    sel = read_json(p1 / "selection.json")
    meta2 = read_json(p2 / "runs" / "meta.json")
    env = read_json(p2 / "env" / "env_summary.json")
    cal5 = read_json(ROOT / "app" / "artifacts" / "five_class_calibration.json")
    s = []
    s.append('<nav><a href="#purpose">Purpose</a><a href="#data">Data</a><a href="#p1">Part 1</a><a href="#p3">Part 3</a>'
             '<a href="#p2">Part 2</a><a href="#p4">Part 4</a><a href="#tiers">Evidence</a><a href="#lim">Limitations</a>'
             '<a href="#cit">Citations</a></nav><main>')
    s.append("<h1>Jujube leaf disease: multimodal demo on public data</h1>")
    s.append('<p class="muted">M.Tech (Data Science) dissertation demo, COEP Technological University. Obj. 1 → Obj. 3 '
             "pipeline on public data only. Generated automatically from the results folders.</p>")
    s.append('<div class="banner">Environmental fusion trained on simulated pairing; real gain not yet measured. '
             "No real paired image–weather data exists yet.</div>")
    s.append('<section id="purpose"><h2>Purpose and reading guide</h2>'
             '<p>Every number below is one of: <span class="badge real">REAL</span> measured on real data; '
             '<span class="badge ctl">CONTROL</span> a deliberate leakage or null control; '
             '<span class="badge sim">SIMULATED</span> built from label-based pairing (an upper bound, never evidence that '
             "environment text improves accuracy). The environmental text is paired to images <em>using the image label</em> "
             "via published weather–disease relationships, so any gain from it is created by construction (report gap G4). "
             "A low text-only score under the null control is what a genuine gain would require.</p></section>")

    # Data
    s.append('<section id="data"><h2>Data <span class="badge real">REAL</span></h2>')
    s.append("<p>Anik et al. (2026), <em>Jujube Leaf Disease and Health Image Dataset</em>, Mendeley Data V4 "
             "(CC BY 4.0), collected at the Daffodil International University Agriculture Field Lab, Dhaka, Bangladesh. "
             f"Zip SHA-256 verified ({info0.get('zip_sha256', '')[:12]}…).</p>")
    disc = pd.DataFrame([
        ("Image count", "1,260", f"{info0.get('n_images', '?')} (Anthracnose 246, Healthy 203, Insect Damage 185, Powdery Mildew 75, Yellow Leaf 300)"),
        ("Image type", "natural field conditions, varying backgrounds", "mostly detached leaves on a plain background"),
        ("Resolution", "no preprocessing or resizing", "all 224×224, no EXIF"),
        ("Collection date", "not stated", "certificate dated 08/12/2025; estimated window Oct–early Dec 2025 (low confidence)"),
    ], columns=["Item", "Dataset page says", "We found"])
    s.append("<h3>Discrepancies with the dataset page</h3>" + table(disc))
    if (p0 / "summary.csv").exists():
        s.append("<h3>Part 0 summary (after label audit)</h3>" + table(pd.read_csv(p0 / "summary.csv"), floatfmt="{:.0f}"))
    s.append('<div class="card"><strong>Near-duplicate grouping.</strong> The planned 64-bit pHash ≤ 6 rule linked visually '
             "different leaves (chained groups of 61 and 50 images) and missed re-photographed leaves, so it was rejected. "
             "Two signals (EfficientNet-B0 cosine ≥ 0.90 or pHash-16 ≤ 40) proposed 125 candidate pairs; human review confirmed "
             f"{info0.get('confirmed_same_leaf_pairs', '?')} same-leaf pairs → {info0.get('n_groups', '?')} groups. All splits are group-aware.</div>")
    s.append('<div class="card"><strong>Label audit.</strong> 5 images excluded. Class-level concerns (kept, flagged): many '
             "“Powdery Mildew” images show insect-egg-like specks rather than powdery growth; many “Anthracnose” images "
             "show leaf-miner trails; “Healthy” leaves are fresh and green while the other classes are dried, sooty, old "
             "leaves (acquisition confound).</div>")
    certs = sorted((p0 / "certificates").glob("*.png"))
    if certs:
        s.append(img(certs[0], "Disease verification certificate (included with the dataset), dated 08/12/2025"))
    s.append("</section>")

    # Part 1
    s.append('<section id="p1"><h2>Part 1: Obj. 1 model benchmark <span class="badge real">REAL</span></h2>')
    s.append("<p>Five classes, group-aware stratified 70/15/15 split, 3 seeds (0, 1, 2). Fine-tuned CNNs follow the survey "
             "recipe; ViT-B/16 uses frozen features + logistic regression (CPU fallback); CLIP ViT-B/32 is evaluated as a "
             "linear probe and zero-shot. Model selected on <strong>validation</strong> macro-F1 (tie → CPU latency); "
             "test is reported only afterwards.</p>")
    if (p1 / "benchmark.csv").exists():
        b = pd.read_csv(p1 / "benchmark.csv")
        cols = ["model", "val_macro_f1", "test_acc", "test_macro_f1", "test_macro_auc", "test_macro_precision",
                "test_macro_recall", "params_M", "size_MB", "cpu_latency_ms", "selected"]
        s.append(table(b[cols], floatfmt="{:.1f}"))
        s.append("<h4>Per-class test F1 (mean ± s.d.)</h4>" + table(b[["model"] + [c for c in b.columns if c.startswith("test_f1_")]]))
    if sel:
        cm = sel.get("calibration_mean", {})
        s.append(f'<div class="card">Selected model: <strong>{html.escape(sel["selected_model"])}</strong> '
                 f'({html.escape(sel["selection_rule"])}). Temperature scaling on validation: test ECE '
                 f'{cm.get("test_ece_before", float("nan")):.3f} → {cm.get("test_ece_after", float("nan")):.3f} '
                 f'(mean of 3 seeds, T ≈ {cm.get("temperature", float("nan")):.2f}).</div>')
    s.append(img(p1 / "figures" / "benchmark_macro_f1.png", "Validation and test macro-F1 per model (mean ± s.d. over 3 seeds)"))
    s.append(img(p1 / "figures" / "f1_vs_latency.png", "Test macro-F1 vs single-image CPU latency (8 threads)"))
    s.append(img(p1 / "figures" / "confusion_matrices_seed0.png", "Confusion matrices, test split, seed 0"))
    for g in sorted((p1 / "figures").glob("gradcam_*.png")):
        s.append(img(g, "Grad-CAM for the selected model on test images (correct and incorrect)"))
    s.append("</section>")

    # Part 3
    s.append('<section id="p3"><h2>Part 3: Rule check against published Rahuri data <span class="badge real">REAL</span></h2>')
    s.append("<p>More et al. (2022): ber powdery mildew disease index by standard week, MPKV Rahuri, 2018-19 and 2019-20 "
             "(scored on <strong>fruit</strong>). Weather of the two preceding weeks from NASA POWER at 19.38 N, 74.64 E. "
             "Disease values: 6 stated in the paper's text; 17 re-digitised by us from Fig. 1 (method reproduces the stated "
             "values within 0.6 points; the brief's value for 2019-20 SMW 42 was 22.0, the figure shows 17.9).</p>")
    if (p3 / "correlations_published_vs_ours.csv").exists():
        c = pd.read_csv(p3 / "correlations_published_vs_ours.csv")
        s.append("<h3>Published vs our correlations</h3>" + table(c))
        s.append("<h3>Leave-one-season-out linear models</h3>" + table(pd.read_csv(p3 / "loso_linear.csv")))
    s.append('<div class="card">Signs agree for 6 of 8 variables but magnitudes are smaller; morning RH reverses between '
             "seasons; the S_pm composite tracks disease within each season but no model beat a training-season-mean "
             "baseline across seasons. The rule is supported in <em>direction</em>, not as a predictor.</div>")
    s.append(img(p3 / "pm_score_vs_published_curve.png", "Published disease index vs S_pm and the Kumar favourable-day fraction"))
    s.append(img(p3 / "correlations_published_vs_ours.png", "Correlation with disease index: published vs ours"))
    s.append(img(p3 / "digitise" / "fig1_digitised_overlay.png", "Re-digitisation check: measured bar tops drawn on the paper's Fig. 1"))
    s.append("</section>")

    # Part 2
    s.append('<section id="p2"><h2>Part 2: Obj. 3 leakage-controlled multimodal protocol</h2>')
    s.append("<p>Classes: Anthracnose, Healthy, Powdery Mildew. 5-fold stratified group CV; identical folds for every "
             "condition. Image encoder: the Part 1 selected architecture with <strong>ImageNet</strong> weights, frozen "
             "(the Part 1 fine-tuned checkpoint saw these images' labels and would leak into the CV test folds). Text encoder: "
             "CLIP ViT-B/32 text tower, frozen, on a compact field note; a numeric weather vector is the diagnostic variant. "
             "Weather: real NASA POWER 14-day windows, <strong>DIU Dhaka (primary, where the images were collected)</strong> "
             "and MPKV Rahuri (sensitivity).</p>")
    if meta2:
        s.append(f'<p class="muted">Image encoder: {html.escape(str(meta2.get("image_encoder")))}; n = {meta2.get("n_images")} '
                 f'images (class counts {meta2.get("class_counts")}); beta = {meta2.get("beta")}; lambda = {meta2.get("lambda")}; '
                 f'pairing seeds {meta2.get("pair_seeds")}.</p>')
    conds = pd.DataFrame([
        ("A", "alpha = 0: random real windows", "null control", "text-only ≈ chance; fusion ≈ image-only", "CONTROL"),
        ("B", "class-level symptom description", "positive leakage control", "text-only ≈ 100 %; inflated gain", "CONTROL"),
        ("C", "alpha = 0.25…1: rule-informed windows", "upper-bound curve", "text-only and fusion rise with alpha", "SIMULATED"),
        ("D", "real field notes", "placeholder for Maharashtra data", "empty row", "—"),
        ("E0 / E", "SIMULATED per-image dates in the estimated window (1 Oct – 8 Dec 2025, DIU)", "realistic null / bounded upper bound",
         "E0 ≈ null; E rises with alpha", "SIMULATED"),
    ], columns=["ID", "Text given to the model", "Purpose", "Expected", "Type"])
    s.append(table(conds))
    if (p2 / "SIMULATED_part2_summary_long.csv").exists():
        L = pd.read_csv(p2 / "SIMULATED_part2_summary_long.csv")

        def g(tag, mod, col="macro_f1"):
            r = L[(L.tag == tag) & (L.modality == mod)]
            return float(r[col].iloc[0]) if len(r) else float("nan")
        img_f1 = g("A_diu_alpha0.00", "image")
        s.append('<div class="card"><strong>Key findings (DIU weather, primary).</strong><ul>'
                 f'<li><span class="badge ctl">CONTROL</span> B (leaked symptom text): text-only {g("B_symptom_text_LEAK", "text_clip"):.3f}, '
                 f'early fusion {g("B_symptom_text_LEAK", "early_lr_clip"):.3f} vs image-only {img_f1:.3f} '
                 f'(McNemar p = {g("B_symptom_text_LEAK", "early_lr_clip", "mcnemar_p_seed0"):.1g}): leakage produces a large, '
                 "highly significant and entirely spurious gain.</li>"
                 f'<li><span class="badge ctl">CONTROL</span> A (random real weather): text-only {g("A_diu_alpha0.00", "text_clip"):.3f} '
                 f'(chance = 0.333); early fusion {g("A_diu_alpha0.00", "early_lr_clip"):.3f} ≈ image-only. '
                 f'The training-free knowledge prior <em>hurts</em> ({g("A_diu_alpha0.00", "kprior"):.3f}, McNemar p = '
                 f'{g("A_diu_alpha0.00", "kprior", "mcnemar_p_seed0"):.1g}) when the weather is uninformative.</li>'
                 f'<li><span class="badge sim">SIMULATED</span> C at alpha = 1 (maximally rule-informed weather): text-only '
                 f'{g("C_diu_alpha1.00_SIMULATED", "text_clip"):.3f}, early fusion {g("C_diu_alpha1.00_SIMULATED", "early_lr_clip"):.3f} '
                 f'(+{g("C_diu_alpha1.00_SIMULATED", "early_lr_clip") - img_f1:.3f} over image-only; McNemar p = '
                 f'{g("C_diu_alpha1.00_SIMULATED", "early_lr_clip", "mcnemar_p_seed0"):.2f}, significant in '
                 f'{int(g("C_diu_alpha1.00_SIMULATED", "early_lr_clip", "n_seeds_p_lt_0.05"))}/5 pairing seeds). '
                 "Even the upper bound is small, because the image model is already near ceiling and the two disease rules overlap.</li>"
                 f'<li><span class="badge sim">SIMULATED</span> Robustness: with weather paired to the wrong class, late fusion, '
                 "early fusion (CLIP) and the knowledge prior fall <em>below</em> image-only - they do not fall back to the image.</li>"
                 "<li>Rahuri weather (sensitivity) and condition E (SIMULATED dates in the estimated window) show the same pattern.</li>"
                 "</ul></div>")
    s.append(img(p2 / "env" / "scores_by_season.png", "Literature risk scores of real 14-day windows by season (both sites)"))
    s.append('<div class="card"><strong>Finding.</strong> With the specified weights, S_pm and S_an are strongly correlated '
             "(r ≈ 0.9 at both sites) and both peak in the monsoon, so the rules mainly separate disease-favourable from dry-season "
             "(healthy) weather and hardly separate powdery mildew from anthracnose. The Kumar favourable-day rule points to a "
             "different season (post-monsoon/winter).</div>")
    s.append(img(p2 / "env" / "diu_collection_window_context.png",
                 "DIU real weather in the estimated collection window vs 2015-2024 (descriptive context only)"))
    s.append(img(p2 / "SIMULATED_main_alpha_curve.png", "MAIN FIGURE - SIMULATED environmental pairing (upper bound), "
                 "macro-F1 vs alpha; A at alpha = 0, B at the right", simulated=True))
    if (p2 / "SIMULATED_part2_main_table.csv").exists():
        t = pd.read_csv(p2 / "SIMULATED_part2_main_table.csv")
        s.append('<h3>Main table <span class="badge sim">SIMULATED</span> (macro-F1 [95 % t-CI over folds])</h3>' + table(t))
    s.append(img(p2 / "SIMULATED_conditionE_dates_curve.png", "Condition E - SIMULATED per-image dates in the estimated window", simulated=True))
    s.append(img(p2 / "SIMULATED_robustness_mismatch.png", "Robustness - test-time weather paired to the wrong class", simulated=True))
    if (p2 / "SIMULATED_robustness_mismatch.csv").exists():
        s.append(table(pd.read_csv(p2 / "SIMULATED_robustness_mismatch.csv")))
    if (p2 / "SIMULATED_part2_summary_long.csv").exists():
        L = pd.read_csv(p2 / "SIMULATED_part2_summary_long.csv")
        k = L[L.modality.isin(["image", "early_lr_clip", "kprior"])][
            ["tag", "modality", "PM_pred_as_An", "An_pred_as_PM", "mcnemar_p_seed0", "n_seeds_p_lt_0.05"]]
        s.append('<h3>Powdery Mildew ↔ Anthracnose confusions and McNemar tests <span class="badge sim">SIMULATED</span></h3>' + table(k))
    s.append(img(p2 / "SIMULATED_gradcam_image_vs_fused.png", "Grad-CAM, image-only vs fused head on the same images", simulated=True))
    s.append("</section>")

    # Part 4 - out of scope for this demo.
    s.append('<section id="p4"><h2>Part 4: Farm photos</h2><p class="muted">Not part of this demo (left out by the '
             "project owner). The script <code>src/part4_farm.py</code> is kept for later use with the owner's orchard photos. "
             "The app's unknown flag uses the same validation-based threshold.</p>")
    if cal5:
        s.append(f'<p class="muted">5-class unknown threshold tau = {cal5["tau"]:.3f} (temperature {cal5["temperature"]:.2f}); '
                 f'in-distribution test images kept: {100 * cal5["test_kept_in_distribution"]:.1f} %.</p>')
    s.append("</section>")

    # Evidence tiers
    s.append('<section id="tiers"><h2>Evidence tiers for the weather rules</h2>')
    tiers = pd.DataFrame([
        ("Powdery mildew", "A", "More et al. 2022 (ber, MPKV Rahuri, field, fruit, 2 seasons); Kumar et al. 2000 favourable-day rule",
         "Direction reproduced with independent reanalysis weather (Part 3); not predictive across seasons; applied to Bangladesh without local validation"),
        ("Anthracnose", "B", "Nuangmek et al. 2025 (pathogen on Indian jujube fruit, lab); Salotti et al. 2022 (gloeosporioides clade "
         "cardinal temperatures, lab, many hosts); moisture thresholds from secondary sources; Yan & Hunt 1999 curve (our modelling choice)",
         "Not tested against field disease data"),
        ("Insect Damage, Yellow Leaf", "—", "no weather evidence", "excluded from the multimodal part"),
    ], columns=["Class", "Tier", "Evidence", "Status in this demo"])
    s.append(table(tiers) + "</section>")

    for sec, fn, title in (("lim", "LIMITATIONS.md", "Limitations"), ("cit", "CITATIONS.md", "Citations")):
        p = ROOT / fn
        s.append(f'<section id="{sec}"><h2>{title}</h2>{md_to_html(p.read_text(encoding="utf-8")) if p.exists() else ""}</section>')
    s.append('<p class="muted">The data was obtained from the National Aeronautics and Space Administration (NASA) Langley '
             "Research Center (LaRC) Prediction of Worldwide Energy Resource (POWER) Project funded through the NASA Earth "
             "Science Division.</p></main>")
    page = ('<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,'
            'initial-scale=1"><title>Jujube Multimodal Demo</title><style>' + CSS + "</style></head><body>"
            + "\n".join(s) + "</body></html>")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(page, encoding="utf-8")
    print(f"wrote {OUT} ({OUT.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
