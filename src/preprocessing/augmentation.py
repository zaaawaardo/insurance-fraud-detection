"""Training-time image augmentation.

Uses torchvision when available (Colab/Kaggle).  The Pillow-only fallback is
intentionally small: horizontal flip and brightness/contrast jitter, no
dependency on torch.  Augmentation is never applied to validation/test data.
"""
from __future__ import annotations

from PIL import Image, ImageEnhance

from src import config


def pil_augment(image: Image.Image, seed: int | None = None) -> Image.Image:
    """Deterministic-per-seed light augmentation for CPU experiments."""
    import random
    rng = random.Random(config.RANDOM_SEED if seed is None else seed)
    if rng.random() < 0.5:
        image = image.transpose(Image.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.85, 1.15))
    if rng.random() < 0.5:
        image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.85, 1.15))
    return image


def torchvision_transforms(size: int = 224, train: bool = True):
    """Return a torchvision transform pipeline (raises if torchvision is missing)."""
    try:
        from torchvision import transforms
    except ImportError as exc:  # pragma: no cover
        raise ImportError("torchvision is required. Install it on Colab/Kaggle.") from exc
    ops = [transforms.Resize((size, size))]
    if train:
        ops += [transforms.RandomHorizontalFlip(), transforms.ColorJitter(brightness=0.15, contrast=0.15)]
    ops += [transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]
    return transforms.Compose(ops)
