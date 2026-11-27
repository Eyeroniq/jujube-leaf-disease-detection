"""Crop a single leaf photographed on plain paper so the leaf fills the frame.

The training images (Mendeley yxmf3cd865) are 224x224 tight crops of one leaf. Photos where the leaf is small
on a large sheet of paper (e.g. the Dhaka dataset, Mendeley 58py9f3nsy) are cropped the same way before
training or testing:
  1. downscale to 512 px on the long side;
  2. background colour = median of a 4 % border; foreground = colour distance from it (Lab) above an Otsu
     threshold, together with a saturation term so faint green or yellow leaves are kept;
  3. morphological clean-up, keep the largest connected component (the leaf; shadows and specks dropped);
  4. square box around it with 6 % padding, clipped to the image, mapped back to full resolution;
  5. resize to 224x224.
Returns (crop, info). If no plausible leaf is found (area < 0.5 % or > 90 % of the image), falls back to a
centre crop and sets info["fallback"] = True.
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image, ImageOps


def leaf_box(img: Image.Image, pad: float = 0.06) -> tuple[tuple[int, int, int, int], dict]:
    W, H = img.size
    s = 512 / max(W, H)
    small = np.asarray(img.convert("RGB").resize((max(1, round(W * s)), max(1, round(H * s))), Image.BILINEAR))
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    hsv = cv2.cvtColor(small, cv2.COLOR_RGB2HSV).astype(np.float32)
    h, w = lab.shape[:2]
    b = max(2, int(0.04 * min(h, w)))
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    bg = np.median(border, 0)
    dist = np.linalg.norm(lab - bg, axis=2)
    score = dist + 0.35 * hsv[..., 1]
    score8 = cv2.normalize(score, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    score8 = cv2.GaussianBlur(score8, (5, 5), 0)
    _, mask = cv2.threshold(score8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k, iterations=2)
    n, lab_cc, stats, _ = cv2.connectedComponentsWithStats(mask)
    info = {"fallback": False}
    if n <= 1:
        info["fallback"] = True
    else:
        i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, bw, bh, area = stats[i]
        frac = area / (h * w)
        info["leaf_area_frac"] = float(frac)
        if frac < 0.005 or frac > 0.9:
            info["fallback"] = True
    if info["fallback"]:
        side = min(W, H)
        l, t = (W - side) // 2, (H - side) // 2
        return (l, t, l + side, t + side), info
    cx, cy = (x + bw / 2) / s, (y + bh / 2) / s
    side = max(bw, bh) / s * (1 + 2 * pad)
    side = min(side, min(W, H))
    l = int(round(min(max(cx - side / 2, 0), W - side)))
    t = int(round(min(max(cy - side / 2, 0), H - side)))
    return (l, t, l + int(side), t + int(side)), info


def crop_leaf(img: Image.Image, size: int = 224) -> tuple[Image.Image, dict]:
    img = ImageOps.exif_transpose(img).convert("RGB")
    box, info = leaf_box(img)
    info["box"] = box
    return img.crop(box).resize((size, size), Image.BICUBIC), info
