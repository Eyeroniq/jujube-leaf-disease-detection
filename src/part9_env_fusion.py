"""Part 9 - multimodal model: v2 image + ENVIRONMENT (14-day NASA POWER weather at DIU), SIMULATED dates.

Why simulated: neither dataset has dates that link weather to disease (original photos: no dates; Dhaka photos:
one dry week). So every photo - original AND Dhaka - gets a SIMULATED weather window:
  * Anthracnose / Powdery Mildew / Healthy: with probability alpha, a window drawn from softmax(beta * S_class)
    (literature rules: S_an Salotti et al. 2022, S_pm More et al. 2022, S_h = 1 - max); otherwise uniform.
  * Insect Damage / Yellow Leaf: always uniform (no published weather rule).
  alpha = 0 is the null (weather unrelated to disease); alpha = 1 is "the literature relations hold".
Training photos get windows ending 2015-2021, test photos windows ending 2022-2025 (no window shared).

Model (product of experts): logit_c = log P_v2(c | image) + w_c . env + b_c, with the v2 image term FIXED
(coefficient 1) and only the environment weights w (5 x 16, standardised env, L2 = 0.01) and offsets b learnt,
class-balanced cross-entropy. With no useful environment it reduces to the v2 image prediction.
(First design - logistic regression refitting the image part too - lost image accuracy on the small fitting set;
its results are kept in results/part9/env_fusion_summary_design1_LR.csv.)
  image only : v2 log-probabilities (as trained)
  image + env: v2 log-probabilities + environment features (12 weather variables + season one-hot = 16)
Both are fitted ONLY on photos v2 never trained on (that seed's original VAL + Dhaka XVAL) and evaluated on
the original TEST split, the new 39 and the old 45 Dhaka photos. v2 seeds 0/1/2 x pairing seeds 0-4.
Also: the alpha = 1 model evaluated with the REAL EXIF-date weather of the Dhaka photos.
App artifact: v2 seed 1, alpha = 1, pairing seed 0 -> app/artifacts/env_fusion_SIMULATED.pkl.

--yellow-rule adds an ASSUMED rule for Yellow Leaf (no published source; project owner's decision 2026-11-27):
  yellowing / senescence is more likely after dry spells:
  S_y = sigmoid(2 * mean(-z(rh_evening), -z(log1p(rain)), z(kt))), z-stats over all DIU windows.
  Fixed before scoring. Outputs get the suffix _yrule.

Run:  .venv\\Scripts\\python.exe -I src/part9_env_fusion.py [--yellow-rule]
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from common import CLASSES, RESULTS, ROOT
from part1_report import fit_temperature

L = RESULTS / "part7" / "logits"
OUT = RESULTS / "part9"
ART = ROOT / "app" / "artifacts"
NUM_COLS = ["tmax", "tmin", "tmean", "rh_morning", "rh_evening", "wind", "kt", "rain", "rainy_days",
            "hours_rh90", "kumar_fav_frac", "wet_frac"]
SEASONS = ["monsoon", "post-monsoon", "winter", "summer"]
ENV_COLS = NUM_COLS + [f"season_{s}" for s in SEASONS]
BETA = 8.0
RULE = {"Anthracnose": "S_an", "Powdery Mildew": "S_pm", "Healthy": "S_h"}
ALPHAS = (0.0, 0.5, 1.0)
PAIR_SEEDS = (0, 1, 2, 3, 4)


def env_vector(f: dict) -> np.ndarray:
    return np.array([float(f[c]) for c in NUM_COLS] + [float(f["season"] == s) for s in SEASONS])


def env_matrix(w: pd.DataFrame) -> np.ndarray:
    return np.stack([env_vector(r) for r in w.to_dict("records")])


def draw(y: np.ndarray, pool: pd.DataFrame, alpha: float, rng) -> np.ndarray:
    n = len(pool)
    probs = {}
    for c, col in RULE.items():
        z = BETA * pool[col].to_numpy()
        e = np.exp(z - z.max())
        probs[CLASSES.index(c)] = e / e.sum()
    out = np.empty(len(y), dtype=int)
    for i, c in enumerate(y):
        out[i] = rng.choice(n, p=probs[c]) if (c in probs and rng.random() < alpha) else rng.integers(n)
    return out


def logp(z: np.ndarray, T: float) -> np.ndarray:
    z = z / T
    z = z - z.max(1, keepdims=True)
    return z - np.log(np.exp(z).sum(1, keepdims=True))


class EnvFusion:
    """logit = image log-prob (fixed) + env @ W + b."""

    def __init__(self, l2: float = 0.01, learn_b: bool = True):
        self.l2, self.learn_b = l2, learn_b

    def fit(self, Ximg, E, y):
        import torch
        self.sc = StandardScaler().fit(E)
        e = torch.tensor(self.sc.transform(E), dtype=torch.float64)
        xi = torch.tensor(Ximg, dtype=torch.float64)
        yt = torch.tensor(y)
        cnt = np.bincount(y, minlength=len(CLASSES))
        cw = torch.tensor(len(y) / (len(CLASSES) * np.maximum(cnt, 1)), dtype=torch.float64)
        W = torch.zeros(E.shape[1], len(CLASSES), dtype=torch.float64, requires_grad=True)
        b = torch.zeros(len(CLASSES), dtype=torch.float64, requires_grad=self.learn_b)
        opt = torch.optim.LBFGS([W, b] if self.learn_b else [W], lr=0.5, max_iter=500)

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.cross_entropy(xi + e @ W + b, yt, weight=cw) + self.l2 * (W ** 2).sum()
            loss.backward()
            return loss
        opt.step(closure)
        self.W, self.b = W.detach().numpy(), b.detach().numpy()
        return self

    def logits(self, Ximg, E):
        return Ximg + self.sc.transform(E) @ self.W + self.b

    def predict(self, Ximg, E):
        return self.logits(Ximg, E).argmax(1)


GRID = [(l2, lb) for l2 in (0.01, 0.1, 1.0, 10.0) for lb in (True, False)]


def select(Ximg, E, y, seed: int):
    """Choose (l2, learn offsets) by 5-fold stratified CV on the FITTING photos only (macro-F1)."""
    from sklearn.model_selection import StratifiedKFold
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(Ximg, y))
    best = None
    for l2, lb in GRID:
        f1s = [f1_score(y[b], EnvFusion(l2, lb).fit(Ximg[a], E[a], y[a]).predict(Ximg[b], E[b]), average="macro")
               for a, b in folds]
        if best is None or np.mean(f1s) > best[0] + 1e-9:
            best = (np.mean(f1s), l2, lb)
    return best[1], best[2]


def fit(X, y):
    sc = StandardScaler().fit(X)
    m = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(sc.transform(X), y)
    return sc, m


def pred(model, X):
    sc, m = model
    return m.classes_[m.predict_proba(sc.transform(X)).argmax(1)]


def score(y, p):
    present = sorted(set(y))
    f1 = f1_score(y, p, labels=range(len(CLASSES)), average=None, zero_division=0)
    return float((p == y).mean()), float(f1[present].mean())


def real_env(key: str) -> np.ndarray:
    from weather_context import env_for
    c = pd.read_csv(RESULTS / "part8" / f"{key}_weather_context.csv")
    return np.stack([env_vector(env_for(s, pd.Timestamp(d))[0]) for s, d in zip(c.site, c.date)])


def add_yellow_rule(w: pd.DataFrame) -> pd.DataFrame:
    z = lambda v: (v - v.mean()) / v.std()
    d = (-z(w.rh_evening) - z(np.log1p(w.rain)) + z(w.kt)) / 3
    w = w.copy()
    w["S_y"] = 1 / (1 + np.exp(-2 * d))
    return w


def main() -> None:
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--yellow-rule", action="store_true")
    args = ap.parse_args()
    sfx = "_yrule" if args.yellow_rule else ""
    if args.yellow_rule:
        RULE["Yellow Leaf"] = "S_y"
    OUT.mkdir(parents=True, exist_ok=True)
    w = pd.read_csv(RESULTS / "part2" / "env" / "diu_windows.csv")
    if args.yellow_rule:
        w = add_yellow_rule(w)
    pool_tr = w[w.pool == "trainval"].reset_index(drop=True)
    pool_te = w[w.pool == "test"].reset_index(drop=True)
    E_tr, E_te = env_matrix(pool_tr), env_matrix(pool_te)
    E_real = {k: real_env(k) for k in ("new39", "old45")}
    rows, chosen = [], []
    for vseed in (0, 1, 2):
        r = dict(np.load(L / f"densenet121_seed{vseed}_plusdhaka_v2.npz", allow_pickle=True))
        T = float(fit_temperature(r["val"], r["y_val"]))
        Xtr = logp(np.concatenate([r["val"], r["xval"]]), T)
        ytr = np.concatenate([r["y_val"], r["y_xval"]])
        evals = {k: (logp(r[k], T), r[f"y_{k}"]) for k in ("test", "new39", "old45")}
        img_model = fit(Xtr, ytr)
        for k, (X, y) in evals.items():
            for name, p in (("v2 image (as trained)", X.argmax(1)), ("image only", pred(img_model, X))):
                acc, mf = score(y, p)
                rows.append({"v2_seed": vseed, "alpha": None, "pair_seed": None, "test": k, "env": "-",
                             "model": name, "acc": acc, "macro_f1": mf})
        for a in ALPHAS:
            for ps in PAIR_SEEDS:
                rng = np.random.default_rng(1000 * vseed + 100 * ps + int(10 * a))
                Etr = E_tr[draw(ytr, pool_tr, a, rng)]
                l2, lb = select(Xtr, Etr, ytr, seed=ps)
                fm = EnvFusion(l2, lb).fit(Xtr, Etr, ytr)
                chosen.append({"v2_seed": vseed, "alpha": a, "pair_seed": ps, "l2": l2, "learn_offsets": lb})
                for k, (X, y) in evals.items():
                    Ete = E_te[draw(y, pool_te, a, rng)]
                    acc, mf = score(y, fm.predict(X, Ete))
                    rows.append({"v2_seed": vseed, "alpha": a, "pair_seed": ps, "test": k,
                                 "env": "SIMULATED", "model": "image + env", "acc": acc, "macro_f1": mf})
                    if a == 1.0 and k in E_real:
                        acc, mf = score(y, fm.predict(X, E_real[k]))
                        rows.append({"v2_seed": vseed, "alpha": a, "pair_seed": ps, "test": k,
                                     "env": "REAL (EXIF dates)", "model": "image + env", "acc": acc,
                                     "macro_f1": mf})
                if vseed == 1 and a == 1.0 and ps == 0:
                    with open(ART / f"env_fusion_SIMULATED{sfx}.pkl", "wb") as f:
                        pickle.dump({"W": fm.W, "b": fm.b, "env_mean": fm.sc.mean_, "env_scale": fm.sc.scale_, "T": T, "env_cols": ENV_COLS,
                                     "classes": CLASSES, "v2_seed": 1, "alpha": 1.0, "beta": BETA,
                                     "yellow_rule": args.yellow_rule, "trained_on": "v2 seed-1 VAL + Dhaka XVAL photos with SIMULATED weather "
                                                   "windows (DIU, 2015-2021, literature rule alpha=1)"}, f)
    pd.DataFrame(chosen).to_csv(OUT / f"env_fusion_selected_settings{sfx}.csv", index=False)
    print(pd.DataFrame(chosen).groupby("alpha")[["l2", "learn_offsets"]].agg(lambda v: v.value_counts().to_dict()))
    df = pd.DataFrame(rows)
    df.to_csv(OUT / f"env_fusion_runs{sfx}.csv", index=False)
    df["setting"] = df.apply(lambda r: r.model if r.alpha is None or pd.isna(r.alpha)
                             else f"image + env, alpha={r.alpha:g}, env {r.env}", axis=1)
    agg = (df.groupby(["test", "setting"], sort=False)[["acc", "macro_f1"]].agg(["mean", "std"]).round(3))
    agg.to_csv(OUT / f"env_fusion_summary{sfx}.csv")
    pd.set_option("display.width", 200)
    print(agg.to_string())


if __name__ == "__main__":
    main()
