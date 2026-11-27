"""Part 1 - aggregate metrics, efficiency, model selection (on VAL only),
calibration (temperature scaling on VAL, ECE on TEST), confusion matrices,
plots and Grad-CAM for the selected model.

Run AFTER all training has finished (latency is measured here and must not
compete with training for CPU):
    .venv\\Scripts\\python.exe -I src/part1_report.py
"""
from __future__ import annotations

import io
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_recall_fscore_support, roc_auc_score)

from common import CLASSES, RESULTS, ROOT, seed_everything
from data import SEEDS, get_split, labels_of, load_uint8_tensor

P1 = RESULTS / "part1"
RUNS = P1 / "runs"
FIG = P1 / "figures"
FINETUNED = ["efficientnet_b0", "mobilenetv3_large", "resnet50", "densenet121"]
FROZEN = ["vit_b16_frozen_lr", "clip_b32_linear", "clip_b32_zeroshot"]
ALL = FINETUNED + FROZEN
PRETTY = {
    "efficientnet_b0": "EfficientNet-B0 (fine-tune)",
    "mobilenetv3_large": "MobileNetV3-Large (fine-tune)",
    "resnet50": "ResNet50 (fine-tune)",
    "densenet121": "DenseNet121 (fine-tune)",
    "vit_b16_frozen_lr": "ViT-B/16 (frozen + LR)",
    "clip_b32_linear": "CLIP ViT-B/32 (linear probe)",
    "clip_b32_zeroshot": "CLIP ViT-B/32 (zero-shot)",
}
TIE_TOL = 0.005  # mean val macro-F1 within this -> tie, broken by CPU latency


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def metrics(y, logits):
    p = softmax(logits)
    pred = p.argmax(1)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=range(len(CLASSES)), average="macro",
                                                    zero_division=0)
    per = f1_score(y, pred, labels=range(len(CLASSES)), average=None, zero_division=0)
    try:
        auc = roc_auc_score(y, p, multi_class="ovr", average="macro", labels=range(len(CLASSES)))
    except ValueError:
        auc = np.nan
    d = {"acc": accuracy_score(y, pred), "macro_precision": pr, "macro_recall": rc, "macro_f1": f1,
         "macro_auc_ovr": auc}
    d.update({f"f1_{c}": v for c, v in zip(CLASSES, per)})
    return d


def ece(y, p, bins=15):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    e = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            e += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(e)


def fit_temperature(logits, y):
    z = torch.tensor(logits, dtype=torch.float64)
    t = torch.tensor(y)
    logT = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([logT], lr=0.1, max_iter=200)

    def closure():
        opt.zero_grad()
        loss = nn.functional.cross_entropy(z / logT.exp(), t)
        loss.backward()
        return loss

    opt.step(closure)
    return float(logT.exp().detach())


# ---------------------------------------------------------------- efficiency
def build_inference_model(name: str):
    """Return (torch module mapping a 1x3x224x224 float tensor -> logits, n_params, size_MB)."""
    if name in FINETUNED:
        from part1_finetune import build
        m = build(name, pretrained=False)
        m.load_state_dict(torch.load(P1 / "checkpoints" / f"{name}_seed0.pt", weights_only=True))
        mod = m.eval()
    elif name == "vit_b16_frozen_lr":
        import timm
        from part1_frozen import VIT_NAME
        bb = timm.create_model(VIT_NAME, pretrained=False, num_classes=0)
        mod = nn.Sequential(bb, nn.Linear(768, len(CLASSES))).eval()
    else:
        import open_clip
        cm, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained=None)
        vis = cm.visual
        head = nn.Linear(512, len(CLASSES), bias=(name == "clip_b32_linear"))
        mod = nn.Sequential(vis, head).eval()
    n = sum(p.numel() for p in mod.parameters())
    buf = io.BytesIO()
    torch.save(mod.state_dict(), buf)
    return mod, n, buf.getbuffer().nbytes / 2**20


def latency_ms(mod, runs=100, warmup=10):
    torch.set_num_threads(8)
    x = torch.randn(1, 3, 224, 224)
    with torch.inference_mode():
        for _ in range(warmup):
            mod(x)
        ts = []
        for _ in range(runs):
            t = time.perf_counter()
            mod(x)
            ts.append((time.perf_counter() - t) * 1000)
    return float(np.median(ts))


# ---------------------------------------------------------------- Grad-CAM
def gradcam_selected(name: str, sel_seed: int = 0, per_class: int = 2):
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from part1_finetune import build, eval_tf

    if name not in FINETUNED:
        print(f"Grad-CAM: selected model {name} is not a fine-tuned CNN; skipped (stated in report).")
        return None
    m = build(name, pretrained=False)
    m.load_state_dict(torch.load(P1 / "checkpoints" / f"{name}_seed{sel_seed}.pt", weights_only=True))
    m.eval()
    from inference import cam_layer
    layer = cam_layer(name, m)
    cam = GradCAM(model=m, target_layers=[layer])
    split = get_split(sel_seed)
    r = np.load(RUNS / f"{name}_seed{sel_seed}.npz")
    te, yt, pt = r["test_idx"], r["y_test"], softmax(r["test_logits"])
    rng = np.random.default_rng(0)
    rows = []
    for c in range(len(CLASSES)):
        idx = np.where(yt == c)[0]
        ok = [i for i in idx if pt[i].argmax() == c]
        bad = [i for i in idx if pt[i].argmax() != c]
        pick = list(rng.choice(ok, min(per_class, len(ok)), replace=False)) if ok else []
        if bad:
            pick.append(rng.choice(bad))
        rows.append(pick)
    ncol = max(len(r_) for r_ in rows)
    fig, axes = plt.subplots(len(CLASSES), ncol * 2, figsize=(ncol * 4.2, len(CLASSES) * 2.3))
    for ri, pick in enumerate(rows):
        for ci in range(ncol):
            a1, a2 = axes[ri, 2 * ci], axes[ri, 2 * ci + 1]
            a1.axis("off"); a2.axis("off")
            if ci >= len(pick):
                continue
            i = pick[ci]
            path = split["path"].iloc[te[i]]
            u8 = load_uint8_tensor(path)
            x = eval_tf(u8)[None]
            g = cam(input_tensor=x, targets=None)[0]
            rgb = u8.permute(1, 2, 0).numpy() / 255.0
            a1.imshow(rgb)
            a1.set_title(f"true: {CLASSES[yt[i]]}", fontsize=7)
            a2.imshow(show_cam_on_image(rgb.astype(np.float32), g, use_rgb=True))
            pc = pt[i].argmax()
            a2.set_title(f"pred: {CLASSES[pc]} ({pt[i, pc]:.2f})", fontsize=7,
                         color="green" if pc == yt[i] else "red")
    fig.suptitle(f"Grad-CAM, {PRETTY[name]}, seed {sel_seed}, TEST images "
                 f"(cols: 2 correct + 1 error per class where available)", fontsize=9)
    fig.tight_layout()
    out = FIG / f"gradcam_{name}_seed{sel_seed}.png"
    fig.savefig(out, dpi=130)
    plt.close(fig)
    return out


def main() -> None:
    seed_everything(0)
    FIG.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ALL:
        for s in SEEDS:
            f = RUNS / f"{name}_seed{s}.npz"
            if not f.exists():
                raise SystemExit(f"missing run {f}")
            r = np.load(f)
            info = json.loads((RUNS / f"{name}_seed{s}.json").read_text())
            for split in ("val", "test"):
                d = metrics(r[f"y_{split}"], r[f"{split}_logits"])
                rows.append({"model": name, "seed": s, "split": split, **d,
                             "best_epoch": info.get("best_epoch"), "train_minutes": info.get("train_minutes")})
    per_run = pd.DataFrame(rows)
    per_run.to_csv(P1 / "per_run_metrics.csv", index=False)

    # Efficiency (measured now, nothing else should be running).
    eff = []
    for name in ALL:
        mod, n, mb = build_inference_model(name)
        eff.append({"model": name, "params_M": n / 1e6, "size_MB": mb, "cpu_latency_ms": latency_ms(mod)})
        print(f"latency {name}: {eff[-1]['cpu_latency_ms']:.1f} ms", flush=True)
    eff = pd.DataFrame(eff)

    metric_cols = [c for c in per_run.columns if c not in ("model", "seed", "split", "best_epoch", "train_minutes")]
    agg = []
    for (name, split), g in per_run.groupby(["model", "split"], sort=False):
        d = {"model": name, "split": split}
        for c in metric_cols:
            d[f"{c}_mean"] = g[c].mean()
            d[f"{c}_sd"] = g[c].std(ddof=1)
        agg.append(d)
    agg = pd.DataFrame(agg).merge(eff, on="model")

    # Selection on VAL only.
    val = agg[agg.split == "val"].sort_values("macro_f1_mean", ascending=False)
    top = val.iloc[0]["macro_f1_mean"]
    tied = val[val["macro_f1_mean"] >= top - TIE_TOL].sort_values("cpu_latency_ms")
    selected = tied.iloc[0]["model"]

    # Calibration of the selected model: temperature fitted on val, ECE on test.
    cal = []
    for s in SEEDS:
        r = np.load(RUNS / f"{selected}_seed{s}.npz")
        T_ = fit_temperature(r["val_logits"], r["y_val"])
        cal.append({"seed": s, "temperature": T_,
                    "test_ece_before": ece(r["y_test"], softmax(r["test_logits"])),
                    "test_ece_after": ece(r["y_test"], softmax(r["test_logits"] / T_)),
                    "val_ece_before": ece(r["y_val"], softmax(r["val_logits"])),
                    "val_ece_after": ece(r["y_val"], softmax(r["val_logits"] / T_))})
    cal = pd.DataFrame(cal)
    cal.to_csv(P1 / "calibration_selected.csv", index=False)

    # Main table.
    def fmt(row, c):
        return f"{row[c + '_mean']:.3f} ± {row[c + '_sd']:.3f}"

    bench = []
    for name in ALL:
        v = agg[(agg.model == name) & (agg.split == "val")].iloc[0]
        t = agg[(agg.model == name) & (agg.split == "test")].iloc[0]
        b = {"model": PRETTY[name], "key": name,
             "val_macro_f1": fmt(v, "macro_f1"),
             "test_acc": fmt(t, "acc"), "test_macro_precision": fmt(t, "macro_precision"),
             "test_macro_recall": fmt(t, "macro_recall"), "test_macro_f1": fmt(t, "macro_f1"),
             "test_macro_auc": fmt(t, "macro_auc_ovr")}
        b.update({f"test_f1_{c}": fmt(t, f"f1_{c}") for c in CLASSES})
        b.update({"params_M": round(v["params_M"], 2), "size_MB": round(v["size_MB"], 1),
                  "cpu_latency_ms": round(v["cpu_latency_ms"], 1), "selected": name == selected})
        bench.append(b)
    bench = pd.DataFrame(bench)
    bench.to_csv(P1 / "benchmark.csv", index=False)
    agg.to_csv(P1 / "benchmark_numeric.csv", index=False)

    # Plots.
    t = agg[agg.split == "test"].set_index("model").loc[ALL]
    v = agg[agg.split == "val"].set_index("model").loc[ALL]
    fig, ax = plt.subplots(figsize=(9, 4))
    xs = np.arange(len(ALL))
    ax.bar(xs - 0.2, v["macro_f1_mean"], 0.4, yerr=v["macro_f1_sd"], label="val", color="#9db4d6", capsize=3)
    ax.bar(xs + 0.2, t["macro_f1_mean"], 0.4, yerr=t["macro_f1_sd"], label="test", color="#2f5d9e", capsize=3)
    ax.set_xticks(xs, [PRETTY[n] for n in ALL], rotation=25, ha="right", fontsize=8)
    ax.set_ylabel("macro-F1 (mean ± s.d., 3 seeds)")
    ax.set_ylim(0, 1)
    ax.axhline(0.2, ls=":", c="grey", lw=1)
    ax.text(len(ALL) - 0.5, 0.21, "chance (5 classes)", fontsize=7, ha="right", color="grey")
    ax.legend(fontsize=8)
    ax.set_title(f"Part 1 benchmark (REAL). Selected on val: {PRETTY[selected]}", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "benchmark_macro_f1.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6, 4))
    for n in ALL:
        ax.errorbar(t.loc[n, "cpu_latency_ms"], t.loc[n, "macro_f1_mean"], yerr=t.loc[n, "macro_f1_sd"],
                    fmt="o", capsize=3)
        ax.annotate(PRETTY[n].split(" (")[0], (t.loc[n, "cpu_latency_ms"], t.loc[n, "macro_f1_mean"]),
                    fontsize=7, xytext=(4, 4), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("CPU latency, 1 image, 8 threads (ms, log scale)")
    ax.set_ylabel("test macro-F1")
    ax.set_title("Accuracy vs CPU latency (REAL)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIG / "f1_vs_latency.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    short = ["Anthr.", "Healthy", "Insect", "P.Mildew", "Yellow"]
    for ax, n in zip(axes.flat, ALL):
        r = np.load(RUNS / f"{n}_seed0.npz")
        cm = confusion_matrix(r["y_test"], r["test_logits"].argmax(1), labels=range(len(CLASSES)))
        ax.imshow(cm, cmap="Blues")
        for i in range(len(CLASSES)):
            for j in range(len(CLASSES)):
                ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=8,
                        color="white" if cm[i, j] > cm.max() / 2 else "black")
        ax.set_xticks(range(5), short, fontsize=7, rotation=30)
        ax.set_yticks(range(5), short, fontsize=7)
        ax.set_title(PRETTY[n] + (" [selected]" if n == selected else ""), fontsize=8)
        ax.set_xlabel("predicted", fontsize=7)
        ax.set_ylabel("true", fontsize=7)
    axes.flat[-1].axis("off")
    fig.suptitle("Confusion matrices, TEST split, seed 0 (REAL)", fontsize=11)
    fig.tight_layout()
    fig.savefig(FIG / "confusion_matrices_seed0.png", dpi=130)
    plt.close(fig)

    cam_path = gradcam_selected(selected)

    summary = {
        "selected_model": selected,
        "selection_rule": f"best mean VAL macro-F1; ties within {TIE_TOL} broken by CPU latency",
        "val_ranking": val[["model", "macro_f1_mean", "macro_f1_sd", "cpu_latency_ms"]].to_dict("records"),
        "tied_candidates": list(tied["model"]),
        "selected_test": t.loc[selected, [c for c in t.columns if c.endswith("_mean") or c.endswith("_sd")]].to_dict(),
        "calibration_mean": cal.mean(numeric_only=True).to_dict(),
        "gradcam": str(cam_path.relative_to(ROOT)) if cam_path else None,
    }
    (P1 / "selection.json").write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
    pd.set_option("display.width", 250)
    print(bench[["model", "val_macro_f1", "test_acc", "test_macro_f1", "test_macro_auc",
                 "params_M", "size_MB", "cpu_latency_ms", "selected"]].to_string(index=False))
    print("\nper-class test F1:")
    print(bench[["model"] + [f"test_f1_{c}" for c in CLASSES]].to_string(index=False))
    print("\nselected:", selected, "| tied:", list(tied["model"]))
    print(cal.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
