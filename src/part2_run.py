"""Part 2b - leakage-controlled multimodal protocol (SIMULATED pairing, real weather).

Classes: Anthracnose, Healthy, Powdery Mildew (authors' labels, after Part 0 exclusions).
5-fold stratified GROUP CV on images (identical folds for every condition/alpha/seed).

Image encoder: architecture selected in Part 1 with its IMAGENET weights, frozen
(the Part 1 fine-tuned checkpoint saw ~70 % of these images with labels and would leak
into the CV test folds). Penultimate features, cached.
Text encoder: CLIP ViT-B/32 text tower (frozen) on the compact field note; diagnostic
numeric variant = the same window features as a standardised vector.

Conditions (text given to the model):
  A   alpha = 0: random real windows (null control)
  B   class-level symptom description (deliberate leak; positive leakage control)
  C   alpha = 0.25..1: window drawn with prob alpha from softmax(beta * S_class) - SIMULATED
  D   real field notes - placeholder (no data)
  E   SIMULATED per-image dates in the ESTIMATED collection window (DIU only):
      E0 = alpha 0 (uniform date), E-alpha = rule-informed date with prob alpha.
Pools for A/C: train folds draw from windows ending 2015-2021, the test fold from 2022-2025.

Models per fold: image-only LR (C by inner group CV on the training folds only);
text-only LR (CLIP / numeric, C = 1 fixed); late fusion (mean of image and text
probabilities); early fusion LR (concatenation, image C) and 1-hidden-layer MLP;
knowledge-prior fusion P(c|img) * risk_c^lambda (lambda = 1, no training);
rule-only = normalised literature risk. Robustness: at test time give windows paired
to a WRONG class (alpha = 1) to models trained on the matched pairing.

Run:  .venv\\Scripts\\python.exe -I src/part2_run.py
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import zlib
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from common import RESULTS, ROOT, seed_everything
from data import load_manifest, labels_of

P1 = RESULTS / "part1"
P2 = RESULTS / "part2"
ENV = P2 / "env"
FEAT = P2 / "features"
RUNS = P2 / "runs"
MM_CLASSES = ["Anthracnose", "Healthy", "Powdery Mildew"]
SCORE_COL = {"Anthracnose": "S_an", "Healthy": "S_h", "Powdery Mildew": "S_pm"}
BETA = 8.0
LAMBDA = 1.0
ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
PAIR_SEEDS = (0, 1, 2, 3, 4)
N_FOLDS = 5
TEXT_C = 1.0
IMG_C_GRID = (0.001, 0.01, 0.1, 1.0)
NUM_COLS = ["tmax", "tmin", "tmean", "rh_morning", "rh_evening", "wind", "kt", "rain", "rainy_days",
            "hours_rh90", "kumar_fav_frac", "wet_frac"]
SEASONS = ["monsoon", "post-monsoon", "winter", "summer"]
B_TEXT = {  # deliberate leak (condition B) - symptom vocabulary
    "Anthracnose": "a leaf with brown sunken necrotic lesions and dark spots with defined margins, anthracnose",
    "Healthy": "a healthy green leaf without lesions, spots or discoloration",
    "Powdery Mildew": "a leaf covered with white powdery fungal growth, powdery mildew",
}


# ------------------------------------------------------------------ features
def image_features(paths: list[str], sel: str | None = None) -> tuple[np.ndarray, str]:
    sel = sel or json.loads((P1 / "selection.json").read_text())["selected_model"]
    FEAT.mkdir(parents=True, exist_ok=True)
    from part1_frozen import VIT_NAME
    from part1_finetune import MODELS
    name = {"vit_b16_frozen_lr": VIT_NAME}.get(sel, MODELS.get(sel))
    cache = FEAT / f"image_{sel}_imagenet.npz"
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        if list(z["paths"]) == paths:
            return z["F"], name
    if sel.startswith("clip"):
        allp = json.loads((P1 / "features" / "feature_paths.json").read_text())
        F_all = np.load(P1 / "features" / "clip_b32_image.npy")
        idx = {p: i for i, p in enumerate(allp)}
        F = F_all[[idx[p] for p in paths]]
        name = "open_clip ViT-B-32 openai (image tower)"
    else:
        import timm
        from PIL import Image
        torch.set_num_threads(8)
        model = timm.create_model(name, pretrained=True, num_classes=0).eval()
        cfg = timm.data.resolve_data_config({}, model=model)
        tf = timm.data.create_transform(**cfg)
        out = []
        with torch.no_grad():
            for i in range(0, len(paths), 32):
                x = torch.stack([tf(Image.open(ROOT / p).convert("RGB")) for p in paths[i:i + 32]])
                out.append(model(x).numpy())
        F = np.concatenate(out)
    np.savez(cache, F=F, paths=np.array(paths), name=name)
    return F, name


def clip_text_embeddings(texts: list[str]) -> dict[str, np.ndarray]:
    cache = FEAT / "text_clip_b32.npz"
    have = {}
    if cache.exists():
        z = np.load(cache, allow_pickle=True)
        have = dict(zip(z["texts"], z["E"]))
    todo = sorted(set(texts) - set(have))
    if todo:
        import open_clip
        model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        tok = open_clip.get_tokenizer("ViT-B-32")
        model.eval()
        with torch.no_grad():
            for i in range(0, len(todo), 64):
                e = model.encode_text(tok(todo[i:i + 64]))
                e = (e / e.norm(dim=-1, keepdim=True)).numpy()
                have.update(zip(todo[i:i + 64], e))
        keys = list(have)
        np.savez(cache, texts=np.array(keys), E=np.stack([have[k] for k in keys]))
    return have


def numeric_matrix(w: pd.DataFrame) -> np.ndarray:
    X = w[NUM_COLS].to_numpy(dtype=float)
    S = np.stack([(w["season"] == s).to_numpy(dtype=float) for s in SEASONS], 1)
    return np.concatenate([X, S], 1)


# ------------------------------------------------------------------ pairing
def softmax(z):
    z = z - z.max()
    e = np.exp(z)
    return e / e.sum()


def draw_windows(y: np.ndarray, pool: pd.DataFrame, alpha: float, rng, wrong: bool = False) -> np.ndarray:
    """Return positional indices into `pool` for each image (class index y)."""
    n = len(pool)
    probs = {}
    for ci, c in enumerate(MM_CLASSES):
        probs[ci] = softmax(BETA * pool[SCORE_COL[c]].to_numpy())
    out = np.empty(len(y), dtype=int)
    for i, c in enumerate(y):
        if wrong:
            c = rng.choice([k for k in range(len(MM_CLASSES)) if k != c])
        if rng.random() < alpha:
            out[i] = rng.choice(n, p=probs[c])
        else:
            out[i] = rng.integers(n)
    return out


# ------------------------------------------------------------------ models
def lr(C=1.0):
    return LogisticRegression(C=C, class_weight="balanced", max_iter=5000)


def fit_predict(X_tr, y_tr, X_te, C):
    sc = StandardScaler().fit(X_tr)
    m = lr(C).fit(sc.transform(X_tr), y_tr)
    return m.predict_proba(sc.transform(X_te)), (sc, m)


class MLP(nn.Module):
    def __init__(self, d, k=3, h=128):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d, h), nn.ReLU(), nn.Dropout(0.2), nn.Linear(h, k))

    def forward(self, x):
        return self.net(x)


def mlp_fit_predict(X_tr, y_tr, X_te, seed):
    torch.manual_seed(seed)
    sc = StandardScaler().fit(X_tr)
    xt = torch.tensor(sc.transform(X_tr), dtype=torch.float32)
    xe = torch.tensor(sc.transform(X_te), dtype=torch.float32)
    yt = torch.tensor(y_tr)
    cnt = np.bincount(y_tr, minlength=3)
    w = torch.tensor(len(y_tr) / (3 * np.maximum(cnt, 1)), dtype=torch.float32)
    m = MLP(xt.shape[1])
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3, weight_decay=1e-2)
    lossf = nn.CrossEntropyLoss(weight=w)
    for _ in range(150):
        m.train()
        opt.zero_grad()
        lossf(m(xt), yt).backward()
        opt.step()
    m.eval()
    with torch.no_grad():
        return torch.softmax(m(xe), 1).numpy()


def image_C_inner(X, y, groups, seed=0):
    """Choose image LR C by inner 3-fold group CV on TRAINING folds only."""
    inner = StratifiedGroupKFold(3, shuffle=True, random_state=seed)
    best = None
    for C in IMG_C_GRID:
        f1s = []
        for a, b in inner.split(X, y, groups):
            p, _ = fit_predict(X[a], y[a], X[b], C)
            f1s.append(f1_score(y[b], p.argmax(1), average="macro"))
        if best is None or np.mean(f1s) > best[0]:
            best = (np.mean(f1s), C)
    return best[1]


def risk_matrix(win: pd.DataFrame) -> np.ndarray:
    return np.stack([win[SCORE_COL[c]].to_numpy() for c in MM_CLASSES], 1)


def knowledge_prior(p_img, risk):
    p = p_img * np.clip(risk, 1e-6, None) ** LAMBDA
    return p / p.sum(1, keepdims=True)


# ------------------------------------------------------------------ main loop
MODALITIES = ["image", "text_clip", "text_num", "late_clip", "late_num", "early_lr_clip", "early_lr_num",
              "early_mlp_clip", "early_mlp_num", "kprior", "rule_only"]


def run_setting(tag, Fimg, y, groups, folds, img_cache, get_pools, alpha, clip_emb, robust, seeds=None,
                b_text=False):
    seeds = PAIR_SEEDS if seeds is None else seeds
    n = len(y)
    res = {m: np.zeros((len(seeds), n, 3)) for m in MODALITIES}
    if robust:
        for m in MODALITIES:
            res[m + "_mismatch"] = np.zeros((len(seeds), n, 3))
    win_ids = np.empty((len(seeds), n), dtype=object)
    for si, s in enumerate(seeds):
        rng = np.random.default_rng(zlib.crc32(f"{tag}|{s}".encode()))
        for k, (tr, te) in enumerate(folds):
            p_img, Cimg = img_cache[k]
            if b_text:
                T_tr = np.stack([clip_emb[B_TEXT[MM_CLASSES[c]]] for c in y[tr]])
                T_te = np.stack([clip_emb[B_TEXT[MM_CLASSES[c]]] for c in y[te]])
                N_tr = N_te = None
                R_te = np.full((len(te), 3), 1 / 3)
                win_ids[si, te] = "B"
            else:
                pool_tr, pool_te = get_pools()
                i_tr = draw_windows(y[tr], pool_tr, alpha, rng)
                i_te = draw_windows(y[te], pool_te, alpha, rng)
                w_tr, w_te = pool_tr.iloc[i_tr], pool_te.iloc[i_te]
                win_ids[si, te] = w_te["window_id"].to_numpy()
                T_tr = np.stack([clip_emb[t] for t in w_tr["note_clip"]])
                T_te = np.stack([clip_emb[t] for t in w_te["note_clip"]])
                N_tr, N_te = numeric_matrix(w_tr), numeric_matrix(w_te)
                R_te = risk_matrix(w_te)
            preds = {"image": p_img}
            ptc, mtc = fit_predict(T_tr, y[tr], T_te, TEXT_C)
            preds["text_clip"] = ptc
            preds["late_clip"] = (p_img + ptc) / 2
            Xe_tr = np.concatenate([Fimg[tr], T_tr], 1)
            Xe_te = np.concatenate([Fimg[te], T_te], 1)
            pec, mec = fit_predict(Xe_tr, y[tr], Xe_te, Cimg)
            preds["early_lr_clip"] = pec
            preds["early_mlp_clip"] = mlp_fit_predict(Xe_tr, y[tr], Xe_te, s * 100 + k)
            if N_tr is not None:
                ptn, mtn = fit_predict(N_tr, y[tr], N_te, TEXT_C)
                preds["text_num"] = ptn
                preds["late_num"] = (p_img + ptn) / 2
                Xn_tr = np.concatenate([Fimg[tr], N_tr], 1)
                Xn_te = np.concatenate([Fimg[te], N_te], 1)
                pen, men = fit_predict(Xn_tr, y[tr], Xn_te, Cimg)
                preds["early_lr_num"] = pen
                preds["early_mlp_num"] = mlp_fit_predict(Xn_tr, y[tr], Xn_te, s * 100 + k + 7)
                preds["kprior"] = knowledge_prior(p_img, R_te)
                preds["rule_only"] = R_te / R_te.sum(1, keepdims=True)
            else:
                for m in ("text_num", "late_num", "early_lr_num", "early_mlp_num", "kprior", "rule_only"):
                    preds[m] = np.full((len(te), 3), np.nan)
            for m, p in preds.items():
                res[m][si, te] = p
            if robust:
                pool_tr, pool_te = get_pools()
                i_bad = draw_windows(y[te], pool_te, 1.0, rng, wrong=True)
                wb = pool_te.iloc[i_bad]
                Tb = np.stack([clip_emb[t] for t in wb["note_clip"]])
                Nb = numeric_matrix(wb)
                Rb = risk_matrix(wb)
                sc_t, m_t = mtc
                ptc_b = m_t.predict_proba(sc_t.transform(Tb))
                sc_n, m_n = mtn
                ptn_b = m_n.predict_proba(sc_n.transform(Nb))
                sc_e, m_e = mec
                sc_en, m_en = men
                bad = {"image": p_img, "text_clip": ptc_b, "late_clip": (p_img + ptc_b) / 2,
                       "early_lr_clip": m_e.predict_proba(sc_e.transform(np.concatenate([Fimg[te], Tb], 1))),
                       "early_mlp_clip": np.full((len(te), 3), np.nan),
                       "text_num": ptn_b, "late_num": (p_img + ptn_b) / 2,
                       "early_lr_num": m_en.predict_proba(sc_en.transform(np.concatenate([Fimg[te], Nb], 1))),
                       "early_mlp_num": np.full((len(te), 3), np.nan),
                       "kprior": knowledge_prior(p_img, Rb), "rule_only": Rb / Rb.sum(1, keepdims=True)}
                for m, p in bad.items():
                    res[m + "_mismatch"][si, te] = p
    return res, win_ids


def main() -> None:
    global ALPHAS, PAIR_SEEDS, RUNS
    ap = argparse.ArgumentParser()
    ap.add_argument("--selected", default=None, help="override Part 1 selection (testing only)")
    ap.add_argument("--quick", action="store_true", help="smoke test: 1 seed, alphas 0 and 1, output to runs_quick/")
    args = ap.parse_args()
    if args.quick:
        ALPHAS, PAIR_SEEDS, RUNS = (0.0, 1.0), (0,), P2 / "runs_quick"
    t0 = time.time()
    seed_everything(0)
    RUNS.mkdir(parents=True, exist_ok=True)
    m = load_manifest(MM_CLASSES)
    y = labels_of(m, MM_CLASSES)
    groups = m["group"].to_numpy()
    paths = list(m["path"])
    Fimg, enc_name = image_features(paths, args.selected)
    print(f"image features {Fimg.shape} from {enc_name} (ImageNet weights, frozen)", flush=True)

    folds = list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=0).split(Fimg, y, groups))
    fold_id = np.empty(len(y), dtype=int)
    for k, (_, te) in enumerate(folds):
        fold_id[te] = k
    for a in range(N_FOLDS):
        for b in range(a + 1, N_FOLDS):
            assert not set(groups[folds[a][1]]) & set(groups[folds[b][1]])

    # Image-only per fold (independent of text): C chosen on training folds only.
    img_cache = {}
    for k, (tr, te) in enumerate(folds):
        C = image_C_inner(Fimg[tr], y[tr], groups[tr], seed=k)
        p, _ = fit_predict(Fimg[tr], y[tr], Fimg[te], C)
        img_cache[k] = (p, C)
    print("image C per fold:", [img_cache[k][1] for k in range(N_FOLDS)], flush=True)

    win = {s: pd.read_csv(ENV / f"{s}_windows.csv") for s in ("diu", "rahuri")}
    win_e = pd.read_csv(ENV / "diu_conditionE_SIMULATED_dates_windows.csv")
    texts = list(B_TEXT.values()) + [t for s in win for t in win[s]["note_clip"]] + list(win_e["note_clip"])
    clip_emb = clip_text_embeddings(texts)
    print(f"text embeddings: {len(clip_emb)}", flush=True)

    meta = {"image_encoder": enc_name, "image_encoder_weights": "ImageNet (frozen; NOT the Part 1 fine-tuned checkpoint)",
            "classes": MM_CLASSES, "beta": BETA, "lambda": LAMBDA, "alphas": list(ALPHAS), "pair_seeds": list(PAIR_SEEDS),
            "n_folds": N_FOLDS, "text_C": TEXT_C, "image_C_per_fold": [img_cache[k][1] for k in range(N_FOLDS)],
            "n_images": int(len(y)), "class_counts": np.bincount(y).tolist(), "settings": []}

    def save(tag, res, win_ids, extra):
        np.savez_compressed(RUNS / f"{tag}.npz", y=y, fold=fold_id, win_ids=win_ids,
                            **{k: v.astype(np.float32) for k, v in res.items()})
        meta["settings"].append({"tag": tag, **extra})
        f1 = {k: np.mean([f1_score(y, v[s].argmax(1), average="macro") for s in range(v.shape[0])])
              for k, v in res.items() if not np.isnan(v).any()}
        print(f"[{time.time() - t0:5.0f}s] {tag}: " + ", ".join(f"{k} {v:.3f}" for k, v in f1.items()
                                                            if not k.endswith("mismatch")), flush=True)

    # Condition B (positive leakage control).
    res, wid = run_setting("B", Fimg, y, groups, folds, img_cache, None, None, clip_emb, robust=False, b_text=True)
    save("B_symptom_text_LEAK", res, wid, {"condition": "B", "site": None, "alpha": None})

    for site in ("diu", "rahuri"):
        w = win[site]
        pools = (w[w.pool == "trainval"].reset_index(drop=True), w[w.pool == "test"].reset_index(drop=True))
        for a in ALPHAS:
            cond = "A" if a == 0 else "C"
            tag = f"{cond}_{site}_alpha{a:.2f}" + ("" if cond == "A" else "_SIMULATED")
            res, wid = run_setting(tag, Fimg, y, groups, folds, img_cache, lambda: pools, a, clip_emb,
                                   robust=(a in (0.5, 1.0)))
            save(tag, res, wid, {"condition": cond, "site": site, "alpha": a})
    pool_e = win_e.reset_index(drop=True)
    for a in ALPHAS:
        tag = f"E_diu_alpha{a:.2f}_SIMULATED_dates"
        res, wid = run_setting(tag, Fimg, y, groups, folds, img_cache, lambda: (pool_e, pool_e), a, clip_emb,
                               robust=(a == 1.0))
        save(tag, res, wid, {"condition": "E0" if a == 0 else "E", "site": "diu", "alpha": a})

    meta["runtime_min"] = (time.time() - t0) / 60
    (RUNS / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"done in {meta['runtime_min']:.1f} min", flush=True)


if __name__ == "__main__":
    main()
