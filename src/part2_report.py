"""Part 2c - statistics, tables and figures for the multimodal protocol.

Every simulated result carries "SIMULATED" in its title and filename.
Run:  .venv\\Scripts\\python.exe -I src/part2_report.py   [--runs results/part2/runs_quick]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import f1_score
from statsmodels.stats.contingency_tables import mcnemar

from common import RESULTS, ROOT, seed_everything

P2 = RESULTS / "part2"
MM_CLASSES = ["Anthracnose", "Healthy", "Powdery Mildew"]
AN, H, PM = 0, 1, 2
LABEL = {"image": "image-only", "text_clip": "text-only (CLIP note)", "text_num": "text-only (numeric diag.)",
         "late_clip": "late fusion (CLIP)", "late_num": "late fusion (numeric)",
         "early_lr_clip": "early fusion LR (CLIP)", "early_lr_num": "early fusion LR (numeric)",
         "early_mlp_clip": "early fusion MLP (CLIP)", "early_mlp_num": "early fusion MLP (numeric)",
         "kprior": "knowledge-prior fusion (lambda=1)", "rule_only": "rule-only (literature risk)"}
FUSIONS = ["late_clip", "late_num", "early_lr_clip", "early_lr_num", "early_mlp_clip", "early_mlp_num", "kprior"]
PLOT_MODS = ["image", "text_clip", "text_num", "late_clip", "early_lr_clip", "early_mlp_clip", "kprior"]
STYLE = {"image": ("k", "-", "o"), "text_clip": ("#2f5d9e", "--", "s"), "text_num": ("#7fa7d9", ":", "s"),
         "late_clip": ("#e67e22", "-", "^"), "early_lr_clip": ("#c0392b", "-", "D"),
         "early_mlp_clip": ("#8e44ad", "-", "v"), "kprior": ("#16a085", "-.", "P")}


def macro_f1(y, p):
    return f1_score(y, p.argmax(1), average="macro")


def mcn(y, pa, pb):
    a = pa.argmax(1) == y
    b = pb.argmax(1) == y
    tbl = [[int((a & b).sum()), int((a & ~b).sum())], [int((~a & b).sum()), int((~a & ~b).sum())]]
    disc = tbl[0][1] + tbl[1][0]
    r = mcnemar(tbl, exact=disc < 25, correction=True)
    return float(r.pvalue), tbl[0][1], tbl[1][0]


def summarise(tag, z, rng):
    y, fold = z["y"], z["fold"]
    rows = []
    for m in [k for k in z.files if k not in ("y", "fold", "win_ids")]:
        P = z[m]
        if np.isnan(P).any():
            continue
        S = P.shape[0]
        f1_seed = [macro_f1(y, P[s]) for s in range(S)]
        acc_seed = [(P[s].argmax(1) == y).mean() for s in range(S)]
        per_class = np.mean([f1_score(y, P[s].argmax(1), average=None, labels=[0, 1, 2]) for s in range(S)], 0)
        fold_f1 = np.array([[macro_f1(y[fold == k], P[s][fold == k]) for k in range(fold.max() + 1)]
                            for s in range(S)]).mean(0)
        tcrit = stats.t.ppf(0.975, len(fold_f1) - 1)
        half = tcrit * fold_f1.std(ddof=1) / np.sqrt(len(fold_f1))
        boot = []
        pred0 = P[0].argmax(1)
        for _ in range(1000):
            i = rng.integers(0, len(y), len(y))
            boot.append(f1_score(y[i], pred0[i], average="macro"))
        pm_to_an = np.mean([((y == PM) & (P[s].argmax(1) == AN)).sum() for s in range(S)])
        an_to_pm = np.mean([((y == AN) & (P[s].argmax(1) == PM)).sum() for s in range(S)])
        row = {"tag": tag, "modality": m, "macro_f1": np.mean(f1_seed), "macro_f1_sd_seeds": np.std(f1_seed, ddof=1) if S > 1 else 0,
               "t_ci_lo": fold_f1.mean() - half, "t_ci_hi": fold_f1.mean() + half,
               "boot_ci_lo_seed0": np.percentile(boot, 2.5), "boot_ci_hi_seed0": np.percentile(boot, 97.5),
               "acc": np.mean(acc_seed), **{f"f1_{c}": v for c, v in zip(MM_CLASSES, per_class)},
               "PM_pred_as_An": pm_to_an, "An_pred_as_PM": an_to_pm}
        base = m.replace("_mismatch", "")
        if base in FUSIONS and not m.endswith("_mismatch"):
            ps = [mcn(y, z["image"][s], P[s]) for s in range(S)]
            row.update({"mcnemar_p_seed0": ps[0][0], "img_right_fus_wrong_seed0": ps[0][1],
                        "img_wrong_fus_right_seed0": ps[0][2], "n_seeds_p_lt_0.05": int(sum(p[0] < 0.05 for p in ps))})
        rows.append(row)
    return rows


def parse(tag):
    if tag.startswith("B_"):
        return "B", None, np.nan
    cond, site, a = tag.split("_")[:3]
    a = float(a.replace("alpha", ""))
    if cond == "E" and a == 0:
        cond = "E0"
    return cond, site, a


def curve_plot(df, cond_sites, title, out, b_row=None):
    fig, axes = plt.subplots(1, len(cond_sites), figsize=(6.4 * len(cond_sites), 4.8), sharey=True)
    axes = np.atleast_1d(axes)
    for ax, (label, sub) in zip(axes, cond_sites):
        for m in PLOT_MODS:
            d = sub[sub.modality == m].sort_values("alpha")
            if d.empty:
                continue
            c, ls, mk = STYLE[m]
            ax.errorbar(d.alpha, d.macro_f1, yerr=[d.macro_f1 - d.t_ci_lo, d.t_ci_hi - d.macro_f1], color=c, ls=ls,
                        marker=mk, ms=5, capsize=2, lw=1.4, label=LABEL[m])
        if b_row is not None:
            for m, mk in (("text_clip", "s"), ("early_lr_clip", "D"), ("late_clip", "^")):
                v = b_row[b_row.modality == m].macro_f1
                if len(v):
                    ax.scatter([1.2], v, marker=mk, s=60, facecolor="none", edgecolor=STYLE[m][0], lw=1.5)
            ax.axvline(1.1, color="grey", lw=0.6)
            ax.text(1.2, 0.36, "B\n(leaked\nsymptom\ntext)", ha="center", fontsize=7, color="grey")
        ax.axhline(1 / 3, color="grey", ls=":", lw=0.8)
        ax.text(0.0, 1 / 3 + 0.01, "chance (3 classes)", fontsize=7, color="grey")
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0] + ([1.2] if b_row is not None else []),
                      ["0\n(A: null)", "0.25", "0.5", "0.75", "1.0"] + (["B"] if b_row is not None else []))
        ax.set_xlabel("alpha = informativeness of SIMULATED pairing")
        ax.set_title(label, fontsize=10)
        ax.set_ylim(0.2, 1.02)
        ax.grid(alpha=0.25)
    axes[0].set_ylabel("macro-F1 (5-fold group CV)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, fontsize=8, loc="lower center", ncol=4, frameon=False)
    fig.suptitle(title + "\nmean of 5 pairing seeds; bars = 95 % t-CI over folds", fontsize=10, color="#c0392b",
                 fontweight="bold")
    fig.tight_layout(rect=(0, 0.1, 1, 1))
    fig.savefig(out, dpi=150)
    plt.close(fig)


def gradcam_pair(runs_meta, out_path):
    """Grad-CAM, image-only vs early-fusion (CLIP) LR head, same test images (SIMULATED alpha=1, DIU)."""
    sel = json.loads((RESULTS / "part1" / "selection.json").read_text())["selected_model"] \
        if (RESULTS / "part1" / "selection.json").exists() else "densenet121"
    from part1_finetune import MODELS
    if sel not in MODELS:
        return None
    import timm
    import torch
    import torch.nn as nn
    from pytorch_grad_cam import GradCAM
    from pytorch_grad_cam.utils.image import show_cam_on_image
    from sklearn.model_selection import StratifiedGroupKFold
    from data import load_manifest, labels_of, load_uint8_tensor
    from part2_run import (clip_text_embeddings, draw_windows, fit_predict, image_features)
    seed_everything(0)
    m = load_manifest(MM_CLASSES)
    y = labels_of(m, MM_CLASSES)
    groups = m["group"].to_numpy()
    paths = list(m["path"])
    F, _ = image_features(paths, sel)
    tr, te = next(iter(StratifiedGroupKFold(5, shuffle=True, random_state=0).split(F, y, groups)))
    C = runs_meta["image_C_per_fold"][0]
    w = pd.read_csv(P2 / "env" / "diu_windows.csv")
    pool_tr, pool_te = w[w.pool == "trainval"].reset_index(drop=True), w[w.pool == "test"].reset_index(drop=True)
    rng = np.random.default_rng(12345)
    wt, we = pool_tr.iloc[draw_windows(y[tr], pool_tr, 1.0, rng)], pool_te.iloc[draw_windows(y[te], pool_te, 1.0, rng)]
    emb = clip_text_embeddings(list(wt.note_clip) + list(we.note_clip))
    Ttr = np.stack([emb[t] for t in wt.note_clip])
    Tte = np.stack([emb[t] for t in we.note_clip])
    _, (sc_i, m_i) = fit_predict(F[tr], y[tr], F[te], C)
    _, (sc_f, m_f) = fit_predict(np.concatenate([F[tr], Ttr], 1), y[tr], np.concatenate([F[te], Tte], 1), C)
    d = F.shape[1]
    backbone = timm.create_model(MODELS[sel], pretrained=True, num_classes=0).eval()

    class Head(nn.Module):
        def __init__(self, sc, lr, text_part=None):
            super().__init__()
            mu, sd = sc.mean_[:d], sc.scale_[:d]
            self.mu = torch.tensor(mu, dtype=torch.float32)
            self.sd = torch.tensor(sd, dtype=torch.float32)
            self.W = torch.tensor(lr.coef_[:, :d], dtype=torch.float32)
            self.b = torch.tensor(lr.intercept_, dtype=torch.float32)
            self.text = torch.zeros(3) if text_part is None else torch.tensor(text_part, dtype=torch.float32)

        def forward(self, f):
            return ((f - self.mu) / self.sd) @ self.W.T + self.b + self.text

    layer = {"densenet121": lambda b: b.features.norm5, "resnet50": lambda b: b.layer4[-1],
             "efficientnet_b0": lambda b: b.conv_head, "mobilenetv3_large": lambda b: b.blocks[-1]}[sel](backbone)
    cfg = timm.data.resolve_data_config({}, model=backbone)
    tf = timm.data.create_transform(**cfg)
    from PIL import Image
    pick = []
    for c in (AN, PM, H):
        pick += list(np.where(y[te] == c)[0][:2])
    fig, axes = plt.subplots(len(pick), 3, figsize=(7.5, 2.5 * len(pick)))
    for r, i in enumerate(pick):
        gi = te[i]
        x = tf(Image.open(ROOT / paths[gi]).convert("RGB"))[None]
        rgb = load_uint8_tensor(paths[gi]).permute(1, 2, 0).numpy().astype(np.float32) / 255.0
        tsd = sc_f.scale_[d:]
        tpart = ((Tte[i] - sc_f.mean_[d:]) / tsd) @ m_f.coef_[:, d:].T
        for ci, (sc, lrm, tp, name) in enumerate(((sc_i, m_i, None, "image-only"),
                                                 (sc_f, m_f, tpart, "fused (SIMULATED a=1)"))):
            model = nn.Sequential(backbone, Head(sc, lrm, tp)).eval()
            with torch.no_grad():
                p = torch.softmax(model(x), 1)[0].numpy()
            cam = GradCAM(model=model, target_layers=[layer])
            g = cam(input_tensor=x, targets=None)[0]
            ax = axes[r, ci + 1]
            ax.imshow(show_cam_on_image(rgb, g, use_rgb=True))
            k = int(p.argmax())
            ax.set_title(f"{name}: {MM_CLASSES[k]} {p[k]:.2f}", fontsize=7, color="green" if k == y[gi] else "red")
            ax.axis("off")
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_title(f"true: {MM_CLASSES[y[gi]]}", fontsize=7)
        axes[r, 0].axis("off")
    fig.suptitle("Grad-CAM image-only vs early-fusion head (SIMULATED pairing, alpha=1, DIU weather)\n"
                 "Backbone frozen: the image evidence map can change only through the head weights", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=130)
    plt.close(fig)
    return out_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(P2 / "runs"))
    ap.add_argument("--no-gradcam", action="store_true")
    args = ap.parse_args()
    runs = Path(args.runs)
    out = P2 if runs.name == "runs" else runs
    seed_everything(0)
    rng = np.random.default_rng(0)
    rows = []
    for f in sorted(runs.glob("*.npz")):
        tag = f.stem
        z = np.load(f, allow_pickle=True)
        for r in summarise(tag, z, rng):
            r["condition"], r["site"], r["alpha"] = parse(tag)
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(out / "SIMULATED_part2_summary_long.csv", index=False)

    # Main table (macro-F1 [95 % t-CI]).
    def cell(r):
        return f"{r.macro_f1:.3f} [{r.t_ci_lo:.3f}, {r.t_ci_hi:.3f}]"

    main_mods = ["image", "text_clip", "text_num", "late_clip", "early_lr_clip", "early_mlp_clip", "kprior"]
    tbl = []
    order = [("B", None)] + [(c, s) for s in ("diu", "rahuri") for c in ("A", "C")] + [("E0", "diu"), ("E", "diu")]
    for cond, site in order:
        sub = df[(df.condition == cond) & ((df.site == site) if site else df.site.isna()) &
                 ~df.modality.str.endswith("_mismatch")]
        for a in sorted(sub.alpha.dropna().unique()) if cond != "B" else [np.nan]:
            s2 = sub if cond == "B" else sub[sub.alpha == a]
            r = {"condition": cond, "site": site or "-", "alpha": "-" if cond == "B" else a,
                 "simulated": cond in ("C", "E", "E0")}
            for m in main_mods:
                x = s2[s2.modality == m]
                r[LABEL[m]] = cell(x.iloc[0]) if len(x) else "n/a"
            fx = s2[s2.modality == "early_lr_clip"]
            r["McNemar p (image vs early LR CLIP), seed 0"] = f"{fx.mcnemar_p_seed0.iloc[0]:.3g}" if len(fx) else "-"
            tbl.append(r)
    tbl.append({"condition": "D", "site": "Maharashtra (future)", "alpha": "-", "simulated": False,
                **{LABEL[m]: "— (no real paired data yet)" for m in main_mods},
                "McNemar p (image vs early LR CLIP), seed 0": "-"})
    tbl = pd.DataFrame(tbl)
    tbl.to_csv(out / "SIMULATED_part2_main_table.csv", index=False)

    # Figures.
    b = df[(df.condition == "B")]
    sites = [("DIU Dhaka weather (PRIMARY)", df[(df.site == "diu") & df.condition.isin(["A", "C"])]),
             ("MPKV Rahuri weather (sensitivity)", df[(df.site == "rahuri") & df.condition.isin(["A", "C"])])]
    curve_plot(df.assign(), sites, "SIMULATED environmental pairing (upper bound) - conditions A (alpha=0), C, B",
               out / "SIMULATED_main_alpha_curve.png", b_row=b)
    e = df[(df.site == "diu") & df.condition.isin(["E0", "E"])]
    curve_plot(df, [("Condition E: SIMULATED per-image dates, estimated window 1 Oct - 8 Dec 2025 (DIU)", e)],
               "SIMULATED dates (estimated collection window, low confidence) - E0 = alpha 0",
               out / "SIMULATED_conditionE_dates_curve.png")

    # Robustness: matched vs mismatched windows.
    rb = []
    for tag in sorted(df.tag.unique()):
        d = df[df.tag == tag]
        if not d.modality.str.endswith("_mismatch").any():
            continue
        img = d[d.modality == "image"].macro_f1.iloc[0]
        for m in ["text_clip", "text_num", "late_clip", "late_num", "early_lr_clip", "early_lr_num", "kprior", "rule_only"]:
            a, bm = d[d.modality == m], d[d.modality == m + "_mismatch"]
            if len(a) and len(bm):
                rb.append({"tag": tag, "modality": m, "matched_f1": a.macro_f1.iloc[0],
                           "mismatched_f1": bm.macro_f1.iloc[0], "drop": a.macro_f1.iloc[0] - bm.macro_f1.iloc[0],
                           "image_only_f1": img, "mismatched_minus_image": bm.macro_f1.iloc[0] - img})
    rb = pd.DataFrame(rb)
    rb.to_csv(out / "SIMULATED_robustness_mismatch.csv", index=False)
    if len(rb):
        tags = list(rb.tag.unique())
        fig, axes = plt.subplots(1, len(tags), figsize=(4.6 * len(tags), 4), sharey=True)
        axes = np.atleast_1d(axes)
        for ax, tg in zip(axes, tags):
            d = rb[rb.tag == tg]
            xs = np.arange(len(d))
            ax.bar(xs - 0.2, d.matched_f1, 0.4, label="matched windows", color="#9db4d6")
            ax.bar(xs + 0.2, d.mismatched_f1, 0.4, label="mismatched (wrong-class) windows", color="#c0392b")
            ax.axhline(d.image_only_f1.iloc[0], color="k", lw=1, ls="--", label="image-only")
            ax.set_xticks(xs, [LABEL[m].replace(" (", "\n(") for m in d.modality], rotation=60, fontsize=6)
            ax.set_title(tg.replace("_SIMULATED", "\nSIMULATED"), fontsize=8)
            ax.set_ylim(0, 1)
        axes[0].set_ylabel("macro-F1")
        axes[-1].legend(fontsize=7)
        fig.suptitle("SIMULATED robustness: test-time weather paired to the WRONG class", fontsize=10, color="#c0392b")
        fig.tight_layout()
        fig.savefig(out / "SIMULATED_robustness_mismatch.png", dpi=140)
        plt.close(fig)

    cam = None
    if not args.no_gradcam:
        meta = json.loads((runs / "meta.json").read_text())
        cam = gradcam_pair(meta, out / "SIMULATED_gradcam_image_vs_fused.png")
    pd.set_option("display.width", 250, "display.max_columns", 20, "display.max_colwidth", 30)
    show = tbl[["condition", "site", "alpha", LABEL["image"], LABEL["text_clip"], LABEL["text_num"],
                LABEL["early_lr_clip"], LABEL["kprior"]]]
    print(show.to_string(index=False))
    print(rb.round(3).to_string(index=False) if len(rb) else "")
    print("gradcam:", cam)


if __name__ == "__main__":
    main()
