"""Same-leaf verification between two leaf crops (SIFT + RANSAC similarity transform).

Feature cosine and pHash only say two images look alike; two different anthracnose leaves can score cosine 0.95.
Here we match SIFT keypoints (Lowe ratio 0.75) and fit a partial-affine transform (rotation, scale,
translation) with RANSAC. Photos of the same leaf (re-shot, re-cropped or resized) share vein and lesion
geometry and give many inliers; different leaves give few. Flips are tried too (a leaf may be turned over
or mirrored).
"""
from __future__ import annotations

import cv2
import numpy as np
from PIL import Image

_SIFT = cv2.SIFT_create(nfeatures=1000)
SAME_LEAF_INLIERS = 12  # different leaves: <= 4 (60 random same-class pairs); same leaf: 170-700; 12 is a conservative cut-off


def _gray(img: Image.Image, size: int = 448) -> np.ndarray:
    g = np.asarray(img.convert("L").resize((size, size), Image.BICUBIC))
    return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(g)


def kp(img: Image.Image):
    g = _gray(img)
    out = []
    for flip in (None, 1):  # original, mirrored
        gg = g if flip is None else cv2.flip(g, flip)
        k, d = _SIFT.detectAndCompute(gg, None)
        # descriptors stored as uint8 (SIFT values are 0-255) to keep thousands of images in memory
        out.append((np.float32([p.pt for p in k]) if k else np.zeros((0, 2), np.float32),
                    None if d is None else np.clip(np.rint(d), 0, 255).astype(np.uint8)))
    return out


_BF = cv2.BFMatcher(cv2.NORM_L2)


def inliers(ka, kb) -> int:
    """Max RANSAC inliers between image a (unflipped) and b (both orientations)."""
    pa, da = ka[0]
    best = 0
    if da is None or len(pa) < 8:
        return 0
    for pb, db in kb:
        if db is None or len(pb) < 8:
            continue
        m = _BF.knnMatch(da.astype(np.float32), db.astype(np.float32), k=2)
        good = [x[0] for x in m if len(x) == 2 and x[0].distance < 0.75 * x[1].distance]
        if len(good) < 8:
            continue
        src = pa[[g.queryIdx for g in good]]
        dst = pb[[g.trainIdx for g in good]]
        _, mask = cv2.estimateAffinePartial2D(src, dst, method=cv2.RANSAC, ransacReprojThreshold=6.0)
        if mask is not None:
            best = max(best, int(mask.sum()))
    return best
