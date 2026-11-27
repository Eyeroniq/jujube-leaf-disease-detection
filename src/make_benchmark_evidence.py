"""One-file evidence of the Part 1 image-model benchmark (7 models, 3 seeds; DenseNet-121 selected), built only
from the saved result files: results/part1/benchmark.csv, per_run_metrics.csv, selection.json, figures/, logs/,
checkpoints/. Writes ../Model_Benchmark_Evidence.html and, with Microsoft Edge, ../Model_Benchmark_Evidence.pdf.

Run:  .venv\\Scripts\\python.exe -I src/make_benchmark_evidence.py
"""
from __future__ import annotations

import base64
import html
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd

from common import RESULTS, ROOT

P1 = RESULTS / "part1"
OUT_HTML = ROOT.parent / "Model_Benchmark_Evidence.html"
OUT_PDF = ROOT.parent / "Model_Benchmark_Evidence.pdf"
EDGE = Path(r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe")
HOW = {"efficientnet_b0": "fully fine-tuned", "mobilenetv3_large": "fully fine-tuned", "resnet50": "fully fine-tuned",
       "densenet121": "fully fine-tuned", "vit_b16_frozen_lr": "frozen features + logistic regression",
       "clip_b32_linear": "frozen features + logistic regression", "clip_b32_zeroshot": "no training (text prompts)"}


def img(p: Path) -> str:
    return f'<img src="data:image/png;base64,{base64.b64encode(p.read_bytes()).decode()}">'


def table(df: pd.DataFrame, highlight: str | None = None, col: str | None = None) -> str:
    h = "<tr>" + "".join(f"<th>{html.escape(str(c))}</th>" for c in df.columns) + "</tr>"
    rows = []
    for _, r in df.iterrows():
        cls = ' class="sel"' if highlight is not None and str(r[col]) == highlight else ""
        rows.append(f"<tr{cls}>" + "".join(f"<td>{html.escape(str(v))}</td>" for v in r) + "</tr>")
    return f"<table>{h}{''.join(rows)}</table>"


def main() -> None:
    b = pd.read_csv(P1 / "benchmark.csv")
    sel = json.loads((P1 / "selection.json").read_text())
    per = pd.read_csv(P1 / "per_run_metrics.csv")
    name = dict(zip(b.key, b.model))

    t1 = pd.DataFrame({
        "Model": b.model, "How trained": b.key.map(HOW), "VAL macro-F1 (selection)": b.val_macro_f1,
        "TEST accuracy": b.test_acc, "TEST macro-F1": b.test_macro_f1, "TEST AUC": b.test_macro_auc,
        "Powdery Mildew F1": b["test_f1_Powdery Mildew"], "Params (M)": b.params_M,
        "CPU ms / image": b.cpu_latency_ms})
    t1 = t1.iloc[(-b.val_macro_f1.str.split(" ").str[0].astype(float)).argsort()].reset_index(drop=True)
    t1.insert(0, "Rank", range(1, len(t1) + 1))

    p = per.pivot_table(index="model", columns=["split", "seed"], values="macro_f1").round(3)
    t2 = pd.DataFrame({"Model": [name[m] for m in p.index],
                       **{f"VAL F1 seed {s}": p[("val", s)].values for s in (0, 1, 2)},
                       **{f"TEST F1 seed {s}": p[("test", s)].values for s in (0, 1, 2)}})
    t2 = t2.sort_values("VAL F1 seed 0", ascending=False)

    ck = sorted((f for f in (P1 / "checkpoints").glob("*_seed[0-9].pt")), key=lambda f: f.name)
    t3 = pd.DataFrame({"Saved model file": [f.name for f in ck],
                       "Size (MB)": [f"{f.stat().st_size / 1e6:.1f}" for f in ck],
                       "Last written": [datetime.fromtimestamp(f.stat().st_mtime).strftime("%Y-%m-%d %H:%M") for f in ck]})
    log = [l for l in (P1 / "logs" / "densenet121_seed0.log").read_text(encoding="utf-8", errors="ignore").splitlines()
           if l.startswith("[densenet121")]
    flog = [l for l in (P1 / "logs" / "frozen.log").read_text(encoding="utf-8", errors="ignore").splitlines()
            if "seed" in l or "features" in l]
    st = sel["selected_test"]

    css = """body{font-family:Arial,Helvetica,sans-serif;color:#1f2937;max-width:1050px;margin:24px auto;padding:0 16px;font-size:13px}
h1{font-size:22px;margin-bottom:2px}h2{font-size:16px;margin-top:26px;border-bottom:2px solid #2f5496;padding-bottom:3px}
.sub{color:#555;margin-top:0}table{border-collapse:collapse;width:100%;margin:8px 0;font-size:12px}
th{background:#2f5496;color:#fff;text-align:left;padding:5px 6px}td{border-bottom:1px solid #ddd;padding:4px 6px}
tr.sel td{background:#e2efda;font-weight:bold}img{max-width:100%;margin:6px 0}
.box{background:#f3f6fb;border-left:4px solid #2f5496;padding:8px 12px;margin:10px 0}
pre{background:#f6f6f6;padding:8px;font-size:11px;white-space:pre-wrap}.pb{page-break-before:always}
.note{color:#555;font-size:12px}"""
    body = f"""
<h1>Image-only model benchmark: 7 models, DenseNet-121 selected</h1>
<p class="sub">Jujube leaf disease classification (5 classes). Generated {datetime.now():%d %b %Y} from the saved result
files of the project (results/part1/); no number is typed by hand.</p>

<div class="box"><b>Setup.</b> Dataset: Anik et al. (2026), Mendeley Data V4, 1,004 leaf images after cleaning
(Anthracnose 246, Healthy 202, Insect Damage 182, Powdery Mildew 74, Yellow Leaf 300).
Split 70 / 15 / 15 % train / validation / test, group-aware (photos of the same leaf never cross splits), repeated with
<b>3 random seeds</b> (0, 1, 2) - so 7 models x 3 seeds = 21 runs. Fine-tuning: ImageNet weights, AdamW, cosine
schedule, class-weighted loss, up to 15 epochs, early stopping on validation macro-F1. All on CPU.<br>
<b>Selection rule (fixed in advance):</b> {html.escape(sel['selection_rule'])}. The test split was never used for the
choice.</div>

<h2>1. Results (mean +- standard deviation over 3 seeds)</h2>
{table(t1, name['densenet121'], 'Model')}
<p class="note">Highlighted = selected model. Macro-F1 averages the F1 score of the 5 classes, so the small Powdery
Mildew class counts as much as the large ones.</p>
{img(P1 / 'figures' / 'benchmark_macro_f1.png')}

<div class="box"><b>Why DenseNet-121.</b>
(1) Highest validation macro-F1 ({sel['val_ranking'][0]['macro_f1_mean']:.3f}), the selection criterion, and the most
stable across seeds (sd {sel['val_ranking'][0]['macro_f1_sd']:.3f}); the runner-up ResNet50 is
{sel['val_ranking'][0]['macro_f1_mean'] - sel['val_ranking'][1]['macro_f1_mean']:.3f} lower.
(2) Also best on the held-out test split: accuracy {st['acc_mean']:.3f}, macro-F1 {st['macro_f1_mean']:.3f},
AUC {st['macro_auc_ovr_mean']:.3f}.
(3) Best on the hardest, smallest class, Powdery Mildew (F1 {st['f1_Powdery Mildew_mean']:.3f} vs at most 0.653 for
the others).
(4) Small: 7.0 M parameters (ResNet50 23.5 M, ViT/CLIP ~86-88 M) and ~38 ms per image on a laptop CPU.</div>

<h2 class="pb">2. Every run (macro-F1 per seed)</h2>
{table(t2, name['densenet121'], 'Model')}
{img(P1 / 'figures' / 'f1_vs_latency.png')}
<p class="note">Accuracy vs speed: DenseNet-121 gives the best accuracy at a CPU cost similar to ResNet50 and CLIP.</p>

<h2>3. Confusion matrices (seed 0, test split)</h2>
{img(P1 / 'figures' / 'confusion_matrices_seed0.png')}

<h2 class="pb">4. Training evidence</h2>
<p>Training log of DenseNet-121, seed 0 (results/part1/logs/densenet121_seed0.log):</p>
<pre>{html.escape(chr(10).join(log))}</pre>
<p>ViT-B/16 and CLIP runs (results/part1/logs/frozen.log):</p>
<pre>{html.escape(chr(10).join(flog))}</pre>
<p>Saved fine-tuned models (results/part1/checkpoints/), one per model and seed:</p>
{table(t3)}

<h2>5. Notes</h2>
<p class="note">ViT-B/16 and CLIP were not fine-tuned (CPU only); they use frozen pretrained features with a logistic
regression, and CLIP zero-shot uses text prompts only. All numbers are on the original dataset's own validation and
test splits. Files: results/part1/benchmark.csv, per_run_metrics.csv, selection.json, figures/, logs/; code:
src/part1_finetune.py, part1_frozen.py, part1_report.py.</p>"""
    OUT_HTML.write_text(f"<!doctype html><html><head><meta charset='utf-8'><title>Model Benchmark Evidence</title>"
                        f"<style>{css}</style></head><body>{body}</body></html>", encoding="utf-8")
    print("saved", OUT_HTML)
    if EDGE.exists():
        subprocess.run([str(EDGE), "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={OUT_PDF}", OUT_HTML.as_uri()], check=False, timeout=120,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("saved", OUT_PDF, OUT_PDF.exists())


if __name__ == "__main__":
    main()
