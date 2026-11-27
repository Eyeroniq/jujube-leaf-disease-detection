"""Inference helpers shared by Part 4 and the Streamlit app.

5-class model  : Part 1 selected model, seed-0 checkpoint, temperature-scaled on VAL.
Unknown flag   : max calibrated softmax < tau, tau = 5th percentile on the seed-0 VAL split
                 (keeps 95 % of in-distribution val images). Never tuned on farm photos.
3-class heads  : built by build_app_artifacts() - image LR on frozen ImageNet backbone features
                 (Part 2 image-only), CLIP-text LR and early-fusion LR trained on SIMULATED
                 pairing (alpha = 1, pairing seed 0) for each weather site, + knowledge prior.
Farm/uploaded images: resize shorter side to 224, centre-crop 224 (training images are 224x224).
"""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

from common import CLASSES, RESULTS, ROOT

P1 = RESULTS / "part1"
ART = ROOT / "app" / "artifacts"
MM_CLASSES = ["Anthracnose", "Healthy", "Powdery Mildew"]


def to_224(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    s = 224 / min(w, h)
    img = img.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
    w, h = img.size
    l, t = (w - 224) // 2, (h - 224) // 2
    return img.crop((l, t, l + 224, t + 224))


def selected_name() -> str:
    return json.loads((P1 / "selection.json").read_text())["selected_model"]


def cam_layer(name: str, m: nn.Module):
    return {"densenet121": lambda: m.features.norm5, "resnet50": lambda: m.layer4[-1],
            "efficientnet_b0": lambda: m.conv_head, "mobilenetv3_large": lambda: m.blocks[-1]}[name]()


class FiveClass:
    def __init__(self, suffix: str = "", seed: int = 0):
        """suffix '' = the app's model; e.g. '_plusdhaka' = the run trained with extra Dhaka images
        (temperature and tau then come from that run's own seed-0 VAL logits, same rule)."""
        from part1_finetune import MODELS, build, eval_tf
        from part1_report import fit_temperature, softmax
        self.name = selected_name()
        if self.name not in MODELS:
            raise NotImplementedError(f"selected model {self.name} is not a fine-tuned CNN; app expects a CNN")
        tag = f"{self.name}_seed{seed}{suffix}"
        self.model = build(self.name, pretrained=False)
        self.model.load_state_dict(torch.load(P1 / "checkpoints" / f"{tag}.pt", weights_only=True))
        self.model.eval()
        self.tf = eval_tf
        if suffix or seed:
            r = np.load(P1 / "runs" / f"{tag}.npz")
            self.T = float(fit_temperature(r["val_logits"], r["y_val"]))
            self.tau = float(np.percentile(softmax(r["val_logits"] / self.T).max(1), 5))
        else:
            cal = json.loads((ART / "five_class_calibration.json").read_text())
            self.T, self.tau = cal["temperature"], cal["tau"]
        self.bias = np.zeros(len(CLASSES))  # per-class logit offset (0 = none)
        self.leafcrop = False               # crop the leaf from the background before resizing

    @classmethod
    def for_app(cls) -> "FiveClass":
        """The app's model, as named in app/artifacts/app_model.json (falls back to the original seed-0 model)."""
        f = ART / "app_model.json"
        if not f.exists():
            return cls()
        c = json.loads(f.read_text())
        m = cls(c.get("suffix", ""), seed=c.get("seed", 0))
        m.bias = np.array([c.get("class_bias", {}).get(k, 0.0) for k in CLASSES])
        m.leafcrop = bool(c.get("leafcrop", False))
        if "temperature" in c:
            m.T, m.tau = c["temperature"], c["tau"]
        m.config = c
        return m

    def tensor(self, img: Image.Image) -> torch.Tensor:
        arr = np.asarray(to_224(img), dtype=np.uint8).copy()
        return self.tf(torch.from_numpy(arr).permute(2, 0, 1))[None]

    def predict(self, img: Image.Image, cam: bool = True):
        if self.leafcrop:
            from leafcrop import crop_leaf
            img, _ = crop_leaf(img)
        x = self.tensor(img)
        with torch.no_grad():
            logits = self.model(x)[0].numpy() + self.bias
        p = np.exp((logits - logits.max()) / self.T)
        p = p / p.sum()
        out = {"probs": dict(zip(CLASSES, p.tolist())), "pred": CLASSES[int(p.argmax())],
               "max_prob": float(p.max()), "unknown": bool(p.max() < self.tau), "tau": self.tau}
        if cam:
            from pytorch_grad_cam import GradCAM
            g = GradCAM(model=self.model, target_layers=[cam_layer(self.name, self.model)])
            out["cam"] = g(input_tensor=x, targets=None)[0]
            out["rgb224"] = np.asarray(to_224(img), dtype=np.float32) / 255.0
        return out


def build_five_class_calibration() -> dict:
    """Temperature (fit on VAL) and tau (5th percentile of calibrated max-prob on VAL), seed 0."""
    from part1_report import fit_temperature, softmax
    name = selected_name()
    r = np.load(P1 / "runs" / f"{name}_seed0.npz")
    T = fit_temperature(r["val_logits"], r["y_val"])
    pv = softmax(r["val_logits"] / T).max(1)
    tau = float(np.percentile(pv, 5))
    pt = softmax(r["test_logits"] / T).max(1)
    cal = {"model": name, "temperature": T, "tau": tau, "val_kept": float((pv >= tau).mean()),
           "test_kept_in_distribution": float((pt >= tau).mean()),
           "rule": "tau = 5th percentile of temperature-scaled max softmax on the seed-0 VAL split"}
    ART.mkdir(parents=True, exist_ok=True)
    (ART / "five_class_calibration.json").write_text(json.dumps(cal, indent=2))
    return cal


def build_app_artifacts() -> None:
    """Fit final 3-class heads on ALL 522 multimodal images (for the app/Part 4 only)."""
    import pandas as pd
    from data import load_manifest, labels_of
    from part2_run import clip_text_embeddings, draw_windows, fit_predict, image_features
    m = load_manifest(MM_CLASSES)
    y = labels_of(m, MM_CLASSES)
    F, enc = image_features(list(m["path"]))
    meta = json.loads((RESULTS / "part2" / "runs" / "meta.json").read_text())
    C = float(np.median(meta["image_C_per_fold"]))
    _, img_head = fit_predict(F, y, F[:1], C)
    # Unknown threshold for the 3-class image head from out-of-fold predictions (condition A file).
    z = np.load(RESULTS / "part2" / "runs" / "A_diu_alpha0.00.npz")
    oof = z["image"][0]
    tau3 = float(np.percentile(oof.max(1), 5))
    art = {"encoder": enc, "image_C": C, "image_head": img_head, "tau3": tau3, "sites": {}}
    rng = np.random.default_rng(2026)
    for site in ("diu", "rahuri"):
        w = pd.read_csv(RESULTS / "part2" / "env" / f"{site}_windows.csv")
        idx = draw_windows(y, w, 1.0, rng)
        wp = w.iloc[idx]
        emb = clip_text_embeddings(list(wp.note_clip))
        T = np.stack([emb[t] for t in wp.note_clip])
        _, txt_head = fit_predict(T, y, T[:1], 1.0)
        _, fus_head = fit_predict(np.concatenate([F, T], 1), y, np.concatenate([F[:1], T[:1]], 1), C)
        zs = json.loads((RESULTS / "part2" / "env" / f"{site}_zstats.json").read_text())
        art["sites"][site] = {"text_head": txt_head, "fusion_head": fus_head, "zstats": zs,
                              "pairing": "SIMULATED alpha=1, beta=8, all 2015-2025 windows, seed 2026"}
    ART.mkdir(parents=True, exist_ok=True)
    with open(ART / "mm_heads_SIMULATED.pkl", "wb") as f:
        pickle.dump(art, f)


def load_three_class():
    """Return a callable for 3-class image / text / fused / knowledge-prior probabilities."""
    import timm
    import open_clip
    from part1_finetune import MODELS
    with open(ART / "mm_heads_SIMULATED.pkl", "rb") as f:
        art = pickle.load(f)
    name = selected_name()
    backbone = timm.create_model(MODELS[name], pretrained=True, num_classes=0).eval()
    cfg = timm.data.resolve_data_config({}, model=backbone)
    tf = timm.data.create_transform(**cfg)
    clip_model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    clip_model.eval()
    tok = open_clip.get_tokenizer("ViT-B-32")

    def img_feat(img):
        with torch.no_grad():
            return backbone(tf(to_224(img))[None]).numpy()

    def text_emb(note_clip):
        with torch.no_grad():
            e = clip_model.encode_text(tok([note_clip]))
            return (e / e.norm(dim=-1, keepdim=True)).numpy()

    def predict(img, note_clip, risk, site):
        f = img_feat(img)
        sc, lr = art["image_head"]
        p_img = lr.predict_proba(sc.transform(f))[0]
        t = text_emb(note_clip)
        s = art["sites"][site]
        sc_t, lr_t = s["text_head"]
        p_txt = lr_t.predict_proba(sc_t.transform(t))[0]
        sc_f, lr_f = s["fusion_head"]
        p_fus = lr_f.predict_proba(sc_f.transform(np.concatenate([f, t], 1)))[0]
        r = np.clip(np.array(risk, dtype=float), 1e-6, None)
        p_kp = p_img * r
        p_kp = p_kp / p_kp.sum()
        return {"image-only": p_img, "text-only (SIMULATED)": p_txt, "fused (SIMULATED)": p_fus,
                "knowledge-prior (literature, lambda=1)": p_kp, "image_unknown": bool(p_img.max() < art["tau3"]),
                "tau3": art["tau3"]}

    return predict


class WeatherFusion:
    """5-class image probabilities (v2 model) combined with the weather of the 14 days before the photo.

    Weather only carries evidence for Anthracnose / Healthy / Powdery Mildew; Insect Damage and Yellow Leaf get a
    neutral factor of 1. Two ways to turn weather into a factor per class (both multiply the image probabilities
    and renormalise - a product of experts):
      * "weather text"     : CLIP text tower on the weather note -> logistic-regression text head trained on
                             SIMULATED image-weather pairing (Part 2, alpha = 1). factor_c = 3 * P_text(c).
      * "literature risk"  : risk scores from published weather-disease studies, no training.
                             factor_c = risk_c / mean(risk).
    """

    def __init__(self):
        import open_clip
        with open(ART / "mm_heads_SIMULATED.pkl", "rb") as f:
            self.art = pickle.load(f)
        self.clip, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
        self.clip.eval()
        self.tok = open_clip.get_tokenizer("ViT-B-32")
        self.idx = [CLASSES.index(c) for c in MM_CLASSES]

    def text_probs(self, note_clip: str, site: str) -> np.ndarray:
        with torch.no_grad():
            e = self.clip.encode_text(self.tok([note_clip]))
            e = (e / e.norm(dim=-1, keepdim=True)).numpy()
        sc, lr = self.art["sites"][site]["text_head"]
        return lr.predict_proba(sc.transform(e))[0]  # order: MM_CLASSES

    def _apply(self, p5: np.ndarray, f3: np.ndarray) -> np.ndarray:
        f = np.ones(len(CLASSES))
        f[self.idx] = f3
        p = np.asarray(p5) * f
        return p / p.sum()

    def fuse(self, p5, note_clip: str, risk, site: str) -> dict:
        pt = self.text_probs(note_clip, site)
        r = np.clip(np.asarray(risk, dtype=float), 1e-6, None)
        out = {"image only": np.asarray(p5, dtype=float),
               "image + weather text (SIMULATED-trained)": self._apply(p5, 3 * pt),
               "image + literature weather risk": self._apply(p5, r / r.mean()),
               "weather text alone (3 classes)": pt}
        # Heads trained with the original photos assumed to be taken 1 Oct - 8 Dec 2025 (DIU only).
        for key, label in ((f"{site}_octdec_a1", "image + weather text (Oct-Dec 2025 dates, SIMULATED rule)"),
                           (f"{site}_octdec_a0", "image + weather text (Oct-Dec 2025 dates, uniform)")):
            if key in self.art["sites"]:
                out[label] = self._apply(p5, 3 * self.text_probs(note_clip, key))
        return out


def build_oct_dec_text_heads() -> dict:
    """Weather-text heads with the ORIGINAL dataset's photos assumed to be taken 1 Oct - 8 Dec 2025 (estimated
    collection window, low confidence; DIU weather). Each of the 522 multimodal images gets one date from that
    window: alpha = 0 -> date drawn uniformly (pure assumption, no class information); alpha = 1 -> date drawn by
    the literature rule (SIMULATED: disease images get dates whose weather favours that disease). Heads are added
    to app/artifacts/mm_heads_SIMULATED.pkl under sites 'diu_octdec_a0' and 'diu_octdec_a1'."""
    import pandas as pd
    from data import load_manifest, labels_of
    from part2_run import clip_text_embeddings, draw_windows, fit_predict
    m = load_manifest(MM_CLASSES)
    y = labels_of(m, MM_CLASSES)
    w = pd.read_csv(RESULTS / "part2" / "env" / "diu_conditionE_SIMULATED_dates_windows.csv")
    emb = clip_text_embeddings(list(w.note_clip))
    with open(ART / "mm_heads_SIMULATED.pkl", "rb") as f:
        art = pickle.load(f)
    zs = art["sites"]["diu"]["zstats"]
    info = {}
    for a in (0.0, 1.0):
        rng = np.random.default_rng(2026)
        wp = w.iloc[draw_windows(y, w, a, rng)]
        T = np.stack([emb[t] for t in wp.note_clip])
        _, head = fit_predict(T, y, T[:1], 1.0)
        key = f"diu_octdec_a{int(a)}"
        art["sites"][key] = {"text_head": head, "zstats": zs, "pairing":
                             f"dates in 1 Oct - 8 Dec 2025 (ESTIMATED window), alpha={a:g}"
                             + (" (SIMULATED rule-informed)" if a else " (uniform, no class information)")}
        info[key] = {"dates_per_class": {c: sorted(set(wp.sim_date[y == i]))[:3] for i, c in enumerate(MM_CLASSES)}}
    with open(ART / "mm_heads_SIMULATED.pkl", "wb") as f:
        pickle.dump(art, f)
    return info


class EnvMultimodal:
    """Multimodal 5-class model: v2 image log-probabilities (fixed) + environment (14-day NASA POWER weather
    before the photo date at the chosen place). Environment weights were trained with SIMULATED photo dates
    (literature rule, alpha = 1) - see src/part9_env_fusion.py."""

    def __init__(self):
        from part9_env_fusion import env_vector
        f = ART / "env_fusion_SIMULATED_yrule.pkl"  # with the ASSUMED yellow-leaf dryness rule, if built
        with open(f if f.exists() else ART / "env_fusion_SIMULATED.pkl", "rb") as fh:
            self.a = pickle.load(fh)
        self._env_vector = env_vector

    def predict(self, p5, env_features: dict) -> np.ndarray:
        e = (self._env_vector(env_features) - self.a["env_mean"]) / self.a["env_scale"]
        z = np.log(np.clip(np.asarray(p5, dtype=float), 1e-12, None)) + e @ self.a["W"] + self.a["b"]
        p = np.exp(z - z.max())
        return p / p.sum()
