"""Print accuracy, F1, per-class precision/recall/F1, confusion matrices and confidence/calibration for
IMAGE ONLY (v2) vs IMAGE + ENVIRONMENT (Part 9, SIMULATED dates) on the three test sets.

1. Averages over all runs (3 v2 seeds x 5 simulated pairings) from results/part9/env_fusion_summary*.csv -
   these are the headline numbers (e.g. Dhaka 39: 77.8 % -> 86.5 %).
2. Full detail for ONE run, reproduced exactly as in part9_env_fusion.py (same random seeds):
   accuracy, macro-F1, weighted-F1, per-class report, confusion matrix, mean confidence, ECE, log-loss.

Needs: results/part7/logits/*.npz (part7_logits.py) and the Part 9 run.
Run:  .venv\\Scripts\\python.exe -I src/show_metrics.py [--v2-seed 1] [--pair-seed 0] [--alpha 1.0] [--no-yellow-rule]
Output is printed and saved to results/part9/metrics_seed<S>_pair<P>_alpha<A><_yrule>.txt
"""
from __future__ import annotations

import argparse
import io
import sys
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.metrics import classification_report, confusion_matrix, f1_score, log_loss

import part9_env_fusion as P9
from common import CLASSES, RESULTS
from part1_report import fit_temperature

NAMES = {"test": "Original test split", "new39": "39 Dhaka photos (independent)", "old45": "45 old Dhaka photos"}


def softmax(z):
    z = z - z.max(1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(1, keepdims=True)


def ece(p, y, bins=10):
    conf, pred = p.max(1), p.argmax(1)
    edges = np.linspace(0, 1, bins + 1)
    out = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            out += m.mean() * abs((pred[m] == y[m]).mean() - conf[m].mean())
    return float(out)


def report(name, p, y):
    pred = p.argmax(1)
    present = sorted(set(y))
    f1 = f1_score(y, pred, labels=range(len(CLASSES)), average=None, zero_division=0)
    ok = pred == y
    print(f"  [{name}]")
    print(f"    accuracy          {ok.mean():.3f}  ({ok.sum()}/{len(y)})")
    print(f"    macro-F1          {f1[present].mean():.3f}  (over the {len(present)} classes present)")
    print(f"    weighted-F1       {f1_score(y, pred, average='weighted', zero_division=0):.3f}")
    print(f"    mean confidence   {p.max(1).mean():.3f}  (correct {p.max(1)[ok].mean() if ok.any() else float('nan'):.3f}, "
          f"wrong {p.max(1)[~ok].mean() if (~ok).any() else float('nan'):.3f})")
    print(f"    ECE (10 bins)     {ece(p, y):.3f}   log-loss {log_loss(y, np.clip(p, 1e-12, 1), labels=range(len(CLASSES))):.3f}")
    rep = classification_report(y, pred, labels=present, target_names=[CLASSES[i] for i in present],
                                digits=3, zero_division=0)
    print("    " + rep.replace("\n", "\n    "))
    cm = pd.DataFrame(confusion_matrix(y, pred, labels=range(len(CLASSES))),
                      index=[f"true {c}" for c in CLASSES], columns=[f"pred {c[:10]}" for c in CLASSES])
    cm = cm.loc[[f"true {CLASSES[i]}" for i in present]]
    print("    confusion matrix:\n    " + cm.to_string().replace("\n", "\n    "))
    print()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--v2-seed", type=int, default=1, choices=(0, 1, 2))
    ap.add_argument("--pair-seed", type=int, default=0, choices=P9.PAIR_SEEDS)
    ap.add_argument("--alpha", type=float, default=1.0, choices=P9.ALPHAS)
    ap.add_argument("--no-yellow-rule", action="store_true")
    a = ap.parse_args()
    yrule = not a.no_yellow_rule
    sfx = "_yrule" if yrule else ""
    buf = io.StringIO()
    with redirect_stdout(buf):
        print("=" * 100)
        print(f"IMAGE ONLY vs IMAGE + ENVIRONMENT   (environment = SIMULATED dates"
              f"{' + ASSUMED yellow-leaf dryness rule' if yrule else ''})")
        print("=" * 100)
        s = pd.read_csv(RESULTS / "part9" / f"env_fusion_summary{sfx}.csv", header=[0, 1], index_col=[0, 1])
        print("\n1) Mean +- sd over 3 v2 seeds x 5 simulated pairings (headline numbers)\n")
        rows = []
        for k in ("new39", "old45", "test"):
            img = s.loc[(k, "v2 image (as trained)")]
            mm = s.loc[(k, f"image + env, alpha={a.alpha:g}, env SIMULATED")]
            rows.append({"test set": NAMES[k],
                         "image acc": f"{img[('acc', 'mean')]:.3f} +- {img[('acc', 'std')]:.3f}",
                         "image+env acc": f"{mm[('acc', 'mean')]:.3f} +- {mm[('acc', 'std')]:.3f}",
                         "gain": f"{100 * (mm[('acc', 'mean')] - img[('acc', 'mean')]):+.1f} pts",
                         "image macro-F1": f"{img[('macro_f1', 'mean')]:.3f}",
                         "image+env macro-F1": f"{mm[('macro_f1', 'mean')]:.3f}"})
            real = (k, f"image + env, alpha={a.alpha:g}, env REAL (EXIF dates)")
            if real in s.index:
                rows[-1]["image+env acc, REAL dates"] = f"{s.loc[real][('acc', 'mean')]:.3f}"
        print(pd.DataFrame(rows).to_string(index=False))

        # 2) one run, reproduced exactly.
        if yrule:
            P9.RULE["Yellow Leaf"] = "S_y"
        w = pd.read_csv(RESULTS / "part2" / "env" / "diu_windows.csv")
        if yrule:
            w = P9.add_yellow_rule(w)
        pool_tr = w[w.pool == "trainval"].reset_index(drop=True)
        pool_te = w[w.pool == "test"].reset_index(drop=True)
        E_tr, E_te = P9.env_matrix(pool_tr), P9.env_matrix(pool_te)
        r = dict(np.load(P9.L / f"densenet121_seed{a.v2_seed}_plusdhaka_v2.npz", allow_pickle=True))
        T = float(fit_temperature(r["val"], r["y_val"]))
        Xtr = P9.logp(np.concatenate([r["val"], r["xval"]]), T)
        ytr = np.concatenate([r["y_val"], r["y_xval"]])
        rng = np.random.default_rng(1000 * a.v2_seed + 100 * a.pair_seed + int(10 * a.alpha))
        Etr = E_tr[P9.draw(ytr, pool_tr, a.alpha, rng)]
        l2, lb = P9.select(Xtr, Etr, ytr, seed=a.pair_seed)
        fm = P9.EnvFusion(l2, lb).fit(Xtr, Etr, ytr)
        print(f"\n2) One run in detail: v2 seed {a.v2_seed}, simulated pairing seed {a.pair_seed}, alpha {a.alpha:g} "
              f"(fusion settings chosen by CV on the fitting photos: L2 {l2:g}, learn offsets {lb})\n")
        for k in ("test", "new39", "old45"):
            X, y = P9.logp(r[k], T), r[f"y_{k}"]
            Ete = E_te[P9.draw(y, pool_te, a.alpha, rng)]
            print("-" * 100)
            print(f"{NAMES[k]}  (n = {len(y)})")
            report("IMAGE ONLY (v2)", softmax(X), y)
            report("IMAGE + ENVIRONMENT (SIMULATED)", softmax(fm.logits(X, Ete)), y)
    text = buf.getvalue()
    print(text)
    out = RESULTS / "part9" / f"metrics_seed{a.v2_seed}_pair{a.pair_seed}_alpha{a.alpha:g}{sfx}.txt"
    out.write_text(text, encoding="utf-8")
    print(f"saved: {out}")


if __name__ == "__main__":
    main()
