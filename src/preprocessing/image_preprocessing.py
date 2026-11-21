"""Torch-ready image preprocessing (optional dependency).

``src/data/preprocess_images.py`` contains the Pillow-only helpers used by data
inspection.  This module adds tensor conversion / ImageNet normalisation for
the CNN baseline.  Importing it without torch is safe; calling ``to_tensor``
raises a clear ImportError.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image

from src.data.preprocess_images import letterbox, load_image

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def to_tensor(image: Image.Image, size: int | None = None):
    """Convert a PIL image to a normalised ``torch.Tensor`` of shape ``(3, H, W)``."""
    try:
        import numpy as np
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError("torch is required for tensor conversion. Install it on Colab/Kaggle.") from exc
    if size:
        image = image.resize((size, size), Image.BILINEAR)
    arr = np.asarray(image.convert("RGB"), dtype="float32") / 255.0
    arr = (arr - np.asarray(IMAGENET_MEAN, dtype="float32")) / np.asarray(IMAGENET_STD, dtype="float32")
    return torch.from_numpy(arr.transpose(2, 0, 1)).contiguous()


def load_for_cnn(path: Path, size: int = 224):
    """Load + resize + normalise one image for the CNN."""
    return to_tensor(load_image(path), size=size)


def load_for_detector(path: Path, size: int = 640):
    """Load + letterbox one image for YOLO inference (returns image + mapping meta)."""
    return letterbox(load_image(path), size=size)
