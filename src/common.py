"""Shared paths, constants and seeding for the jujube demo."""
from __future__ import annotations

import os
import random
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW_IMAGES = DATA / "raw" / "extracted" / "Jujubi Dataset verification" / "Jujubi dataset"
CERTS_DIR = DATA / "raw" / "extracted" / "Jujubi Dataset verification" / "Validation papers"
CLEAN = DATA / "clean"
WEATHER = DATA / "weather"
FARM = DATA / "farm"
RESULTS = ROOT / "results"

# Dataset authors' class names (folder names), in a fixed order.
CLASSES = ["Anthracnose", "Healthy", "Insect Damage", "Powdery Mildew", "Yellow Leaf"]

DATASET_ZIP_SHA256 = "06b65b46937d96f5970933dc5ca1656f25a6fa00caaedd9a6d41cbd30bf9eda5"
PHASH_MAX_HAMMING = 6


def seed_everything(seed: int = 0) -> None:
    random.seed(seed)
    np.random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import torch

        torch.manual_seed(seed)
        torch.use_deterministic_algorithms(True, warn_only=True)
    except ImportError:
        pass
