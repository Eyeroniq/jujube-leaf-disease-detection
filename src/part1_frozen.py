"""Part 1 - frozen-backbone models (REAL results), all seeds.

  vit_b16_frozen_lr    timm vit_base_patch16_224.augreg2_in21k_ft_in1k, frozen CLS
                       features + multinomial logistic regression (CPU fallback for
                       ViT fine-tuning; stated in the report).
  clip_b32_linear      open_clip ViT-B-32 (OpenAI weights), frozen image features +
                       logistic regression (linear probe).
  clip_b32_zeroshot    same CLIP, zero-shot with a fixed, a-priori prompt ensemble
                       (no tuning on any split).

Features are extracted once (no augmentation; they do not depend on the split).
Logistic regression: features standardised on TRAIN, class_weight='balanced',
C chosen on VAL macro-F1 from {0.001, 0.01, 0.1, 1, 10}. Stored "logits" are
log-probabilities so softmax() recovers the predicted probabilities.

Run:  .venv\\Scripts\\python.exe -I src/part1_frozen.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import open_clip
import timm
import torch
from PIL import Image
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler

from common import CLASSES, RESULTS, ROOT, seed_everything
from data import SEEDS, get_split, labels_of, load_manifest

OUT = RESULTS / "part1" / "runs"
FEAT = RESULTS / "part1" / "features"
C_GRID = (0.001, 0.01, 0.1, 1.0, 10.0)
VIT_NAME = "vit_base_patch16_224.augreg2_in21k_ft_in1k"

# Fixed a-priori prompt ensemble (dataset authors' class meanings, no tuning).
PROMPTS = {
    "Anthracnose": ["a photo of a jujube leaf with anthracnose.",
                    "a close-up photo of a jujube leaf with anthracnose disease.",
                    "a photo of a ziziphus leaf with anthracnose.",
                    "a leaf infected with anthracnose."],
    "Healthy": ["a photo of a healthy jujube leaf.",
                "a close-up photo of a healthy green jujube leaf.",
                "a photo of a healthy ziziphus leaf.",
                "a healthy leaf with no disease."],
    "Insect Damage": ["a photo of a jujube leaf with insect damage.",
                      "a close-up photo of a jujube leaf damaged by insects.",
                      "a photo of a ziziphus leaf with insect damage.",
                      "a leaf with holes eaten by insects."],
    "Powdery Mildew": ["a photo of a jujube leaf with powdery mildew.",
                       "a close-up photo of a jujube leaf with powdery mildew disease.",
                       "a photo of a ziziphus leaf with powdery mildew.",
                       "a leaf infected with powdery mildew."],
    "Yellow Leaf": ["a photo of a jujube leaf with yellowing.",
                    "a close-up photo of a yellow jujube leaf.",
                    "a photo of a yellowing ziziphus leaf.",
                    "a yellow, discoloured leaf."],
}


def extract_vit(paths: list[str]) -> np.ndarray:
    f = FEAT / "vit_b16.npy"
    if f.exists():
        return np.load(f)
    model = timm.create_model(VIT_NAME, pretrained=True, num_classes=0).eval()
    cfg = timm.data.resolve_data_config({}, model=model)
    tf = timm.data.create_transform(**cfg)
    out = []
    with torch.no_grad():
        for i in range(0, len(paths), 32):
            x = torch.stack([tf(Image.open(ROOT / p).convert("RGB")) for p in paths[i:i + 32]])
            out.append(model(x).numpy())
    F = np.concatenate(out)
    np.save(f, F)
    return F


def clip_model():
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    return model.eval(), preprocess, open_clip.get_tokenizer("ViT-B-32")


def extract_clip(paths: list[str]) -> tuple[np.ndarray, np.ndarray, float]:
    fi, ft = FEAT / "clip_b32_image.npy", FEAT / "clip_b32_text_classes.npy"
    model, preprocess, tok = clip_model()
    if fi.exists():
        F = np.load(fi)
    else:
        out = []
        with torch.no_grad():
            for i in range(0, len(paths), 32):
                x = torch.stack([preprocess(Image.open(ROOT / p).convert("RGB")) for p in paths[i:i + 32]])
                e = model.encode_image(x)
                out.append((e / e.norm(dim=-1, keepdim=True)).numpy())
        F = np.concatenate(out)
        np.save(fi, F)
    with torch.no_grad():
        W = []
        for c in CLASSES:
            e = model.encode_text(tok(PROMPTS[c]))
            e = e / e.norm(dim=-1, keepdim=True)
            e = e.mean(0)
            W.append((e / e.norm()).numpy())
    W = np.stack(W)
    np.save(ft, W)
    return F, W, float(model.logit_scale.exp().item())


def fit_lr(F, y, tr, va):
    sc = StandardScaler().fit(F[tr])
    Xtr, Xva = sc.transform(F[tr]), sc.transform(F[va])
    best = None
    for C in C_GRID:
        lr = LogisticRegression(C=C, class_weight="balanced", max_iter=5000)
        lr.fit(Xtr, y[tr])
        f1 = f1_score(y[va], lr.predict(Xva), average="macro")
        if best is None or f1 > best[0]:
            best = (f1, C, lr)
    return best, sc


def save(tag, mode, va, te, val_logits, test_logits, y, extra):
    np.savez(OUT / f"{tag}.npz", val_idx=va, test_idx=te, val_logits=val_logits,
             test_logits=test_logits, y_val=y[va], y_test=y[te])
    (OUT / f"{tag}.json").write_text(json.dumps({"mode": mode, **extra}, indent=2), encoding="utf-8")


def main() -> None:
    torch.set_num_threads(4)
    seed_everything(0)
    OUT.mkdir(parents=True, exist_ok=True)
    FEAT.mkdir(parents=True, exist_ok=True)
    m_all = load_manifest()
    paths = list(m_all["path"])
    (FEAT / "feature_paths.json").write_text(json.dumps(paths), encoding="utf-8")
    t = time.time()
    Fv = extract_vit(paths)
    print(f"ViT features {Fv.shape} ({time.time() - t:.0f}s)", flush=True)
    t = time.time()
    Fc, W, scale = extract_clip(paths)
    print(f"CLIP features {Fc.shape} ({time.time() - t:.0f}s)", flush=True)

    for s in SEEDS:
        seed_everything(s)
        m = get_split(s)
        assert list(m["path"]) == paths
        y = labels_of(m)
        tr, va, te = (np.where(m.split == k)[0] for k in ("train", "val", "test"))
        for name, F, mode, extra in (
            ("vit_b16_frozen_lr", Fv, "frozen features + logistic regression (CPU fallback)", {"backbone": VIT_NAME}),
            ("clip_b32_linear", Fc, "linear probe (frozen CLIP image encoder)", {"backbone": "open_clip ViT-B-32 openai"}),
        ):
            (vf1, C, lr), sc = fit_lr(F, y, tr, va)
            vl = lr.predict_log_proba(sc.transform(F[va]))
            tl = lr.predict_log_proba(sc.transform(F[te]))
            save(f"{name}_seed{s}", mode, va, te, vl, tl, y,
                 {**extra, "model": name, "seed": s, "chosen_C": C, "best_val_macro_f1": vf1})
            print(f"{name} seed{s}: C={C} val F1 {vf1:.4f}", flush=True)
        logits = scale * Fc @ W.T
        vf1 = f1_score(y[va], logits[va].argmax(1), average="macro")
        save(f"clip_b32_zeroshot_seed{s}", "zero-shot (prompt ensemble)", va, te, logits[va], logits[te], y,
             {"model": "clip_b32_zeroshot", "seed": s, "prompts": PROMPTS, "best_val_macro_f1": vf1,
              "backbone": "open_clip ViT-B-32 openai"})
        print(f"clip_b32_zeroshot seed{s}: val F1 {vf1:.4f}", flush=True)


if __name__ == "__main__":
    main()
