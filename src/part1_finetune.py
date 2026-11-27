"""Part 1 - full fine-tuning of an ImageNet CNN on one seed (REAL results).

Recipe (survey Sec. V): ImageNet init; train aug RandomResizedCrop(224, 0.6-1),
H/V flips, +-30 deg rotation, +-20 % colour jitter (brightness/contrast/saturation);
ImageNet normalisation; AdamW lr 3e-4 wd 1e-4; cosine decay; batch 32;
class-weighted CE; max 15 epochs; early stopping on val macro-F1 (patience 4).
Augmentation is applied on the fly to the TRAIN split only (after splitting).
Test predictions are written once, from the val-selected checkpoint, and are
never used for any choice.

Run:  .venv\\Scripts\\python.exe -I src/part1_finetune.py --model efficientnet_b0 --seed 0
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np
import timm
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from torchvision.transforms import v2 as T

from common import CLASSES, RESULTS, seed_everything
from data import get_split, labels_of, load_uint8_tensor

MODELS = {
    "efficientnet_b0": "efficientnet_b0.ra_in1k",
    "mobilenetv3_large": "mobilenetv3_large_100.ra_in1k",
    "resnet50": "resnet50.tv_in1k",
    "densenet121": "densenet121.tv_in1k",
}
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
OUT = RESULTS / "part1" / "runs"
CKPT = RESULTS / "part1" / "checkpoints"

train_tf = T.Compose([
    T.RandomResizedCrop(224, scale=(0.6, 1.0), antialias=True),
    T.RandomHorizontalFlip(),
    T.RandomVerticalFlip(),
    T.RandomRotation(30),
    T.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
    T.ToDtype(torch.float32, scale=True),
    T.Normalize(MEAN, STD),
])
eval_tf = T.Compose([T.ToDtype(torch.float32, scale=True), T.Normalize(MEAN, STD)])


def build(name: str, pretrained: bool = True) -> nn.Module:
    return timm.create_model(MODELS[name], pretrained=pretrained, num_classes=len(CLASSES))


@torch.no_grad()
def predict(model: nn.Module, paths: list[str], bs: int = 64) -> np.ndarray:
    model.eval()
    out = []
    for i in range(0, len(paths), bs):
        x = torch.stack([eval_tf(load_uint8_tensor(p)) for p in paths[i:i + bs]])
        out.append(model(x).float())
    return torch.cat(out).numpy()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=list(MODELS))
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--max-batches", type=int, default=0, help="debug: limit batches/epoch")
    ap.add_argument("--extra-train", default="",
                    help="name of data/clean/extra_train_<name>.csv; its images are appended to TRAIN only "
                         "(val/test unchanged); outputs get the suffix _plus<name>")
    ap.add_argument("--extra-val-frac", type=float, default=0.0,
                    help="hold out this fraction of the extra images' leaf groups (stratified by class) as a second "
                         "validation set; checkpoint selection then uses the mean of original-val and extra-val "
                         "macro-F1. Outputs get the suffix _v2.")
    args = ap.parse_args()

    torch.set_num_threads(8)
    seed_everything(args.seed)
    OUT.mkdir(parents=True, exist_ok=True)
    CKPT.mkdir(parents=True, exist_ok=True)
    tag = f"{args.model}_seed{args.seed}" + (f"_plus{args.extra_train}" if args.extra_train else "") +         ("_v2" if args.extra_val_frac > 0 else "")

    m = get_split(args.seed)
    if args.extra_train:
        import pandas as pd
        from common import CLEAN
        ex = pd.read_csv(CLEAN / f"extra_train_{args.extra_train}.csv")
        assert not (set(ex.path) & set(m.path)), "extra images overlap the manifest"
        ex["split"] = "train"
        if args.extra_val_frac > 0:
            from sklearn.model_selection import train_test_split
            grp = ex.groupby("leaf_group")["class"].first()
            _, g_val = train_test_split(grp.index, test_size=args.extra_val_frac, stratify=grp.values,
                                        random_state=args.seed)
            ex.loc[ex.leaf_group.isin(set(g_val)), "split"] = "xval"
        ex = ex[["path", "class", "split"]]
        m = pd.concat([m, ex], ignore_index=True)
        for sp in ("train", "xval"):
            e = ex[ex.split == sp]
            if len(e):
                print(f"[{tag}] +{len(e)} extra {sp.upper()} images: {e['class'].value_counts().to_dict()}", flush=True)
    y = labels_of(m)
    tr = np.where(m.split == "train")[0]
    va = np.where(m.split == "val")[0]
    te = np.where(m.split == "test")[0]
    xv = np.where(m.split == "xval")[0]
    paths = list(m["path"])

    counts = np.bincount(y[tr], minlength=len(CLASSES))
    w = torch.tensor(len(tr) / (len(CLASSES) * counts), dtype=torch.float32)
    model = build(args.model)
    crit = nn.CrossEntropyLoss(weight=w)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    steps_per_epoch = int(np.ceil(len(tr) / 32))
    if args.max_batches:
        steps_per_epoch = min(steps_per_epoch, args.max_batches)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)
    g = torch.Generator().manual_seed(args.seed)

    best_f1, best_ep, bad, hist = -1.0, -1, 0, []
    t0 = time.time()
    for ep in range(1, args.epochs + 1):
        model.train()
        perm = tr[torch.randperm(len(tr), generator=g).numpy()]
        losses = []
        te0 = time.time()
        for b in range(steps_per_epoch):
            idx = perm[b * 32:(b + 1) * 32]
            if len(idx) == 0:
                break
            x = torch.stack([train_tf(load_uint8_tensor(paths[i])) for i in idx])
            loss = crit(model(x), torch.as_tensor(y[idx]))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
            losses.append(loss.item())
        val_logits = predict(model, [paths[i] for i in va])
        vf1 = f1_score(y[va], val_logits.argmax(1), average="macro")
        vacc = float((val_logits.argmax(1) == y[va]).mean())
        xf1 = None
        if len(xv):
            xl = predict(model, [paths[i] for i in xv])
            xf1 = f1_score(y[xv], xl.argmax(1), average="macro")
        score = vf1 if xf1 is None else (vf1 + xf1) / 2
        hist.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_macro_f1": vf1,
                     "extra_val_macro_f1": xf1, "selection_score": score,
                     "val_acc": vacc, "epoch_sec": time.time() - te0})
        print(f"[{tag}] ep{ep:02d} loss {np.mean(losses):.4f} val F1 {vf1:.4f} acc {vacc:.4f}"
              + ("" if xf1 is None else f" | dhaka-val F1 {xf1:.4f} | score {score:.4f}")
              + f" ({time.time() - te0:.0f}s)", flush=True)
        if score > best_f1:
            best_f1, best_ep, bad = score, ep, 0
            torch.save(model.state_dict(), CKPT / f"{tag}.pt")
        else:
            bad += 1
            if bad >= args.patience:
                print(f"[{tag}] early stop at epoch {ep}", flush=True)
                break

    model.load_state_dict(torch.load(CKPT / f"{tag}.pt", weights_only=True))
    val_logits = predict(model, [paths[i] for i in va])
    test_logits = predict(model, [paths[i] for i in te])
    np.savez(OUT / f"{tag}.npz", val_idx=va, test_idx=te, val_logits=val_logits,
             test_logits=test_logits, y_val=y[va], y_test=y[te])
    (OUT / f"{tag}.json").write_text(json.dumps({
        "model": args.model, "timm_name": MODELS[args.model], "seed": args.seed, "mode": "full fine-tune",
        "extra_train": args.extra_train or None, "n_train": int(len(tr)), "n_extra_val": int(len(xv)),
        "selection": "mean(original-val, extra-val) macro-F1" if len(xv) else "original-val macro-F1",
        "best_epoch": best_ep, "best_val_macro_f1": best_f1, "history": hist,
        "train_minutes": (time.time() - t0) / 60, "class_weights": w.tolist(),
    }, indent=2), encoding="utf-8")
    print(f"[{tag}] done: best val F1 {best_f1:.4f} @ep{best_ep}, {(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
