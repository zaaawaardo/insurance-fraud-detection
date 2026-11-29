"""CNN baseline for multi-label damage classification on CarDD.

Two options:
* ``resnet18`` - torchvision ResNet-18 with a 6-output head (recommended);
* ``small``    - a small from-scratch CNN that needs no pretrained download.

Training must run on Google Colab / Kaggle GPU.  No weights are shipped.
"""
from __future__ import annotations

from pathlib import Path

from src import config

NUM_CLASSES = len(config.CARDD_CLASSES)


def build_model(backbone: str = "resnet18", num_classes: int = NUM_CLASSES, pretrained: bool = False):
    """Create a model. Requires torch (and torchvision for ``resnet18``)."""
    try:
        import torch
        import torch.nn as nn
    except ImportError as exc:  # pragma: no cover
        raise ImportError("PyTorch is required. Install it on Colab/Kaggle: pip install torch torchvision") from exc

    if backbone == "resnet18":
        try:
            from torchvision import models
        except ImportError as exc:  # pragma: no cover
            raise ImportError("torchvision is required for the ResNet-18 backbone.") from exc
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        return model

    if backbone == "small":
        return nn.Sequential(
            nn.Conv2d(3, 32, 3, stride=2, padding=1), nn.BatchNorm2d(32), nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, 3, stride=2, padding=1), nn.BatchNorm2d(64), nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, 3, stride=2, padding=1), nn.BatchNorm2d(128), nn.ReLU(inplace=True),
            nn.Conv2d(128, 256, 3, stride=2, padding=1), nn.BatchNorm2d(256), nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Dropout(0.2), nn.Linear(256, num_classes),
        )
    raise ValueError(f"Unknown backbone '{backbone}'. Use 'resnet18' or 'small'.")

    # note: torch imported above for its side effect only
    _ = torch


def save_checkpoint(model, path: Path = config.CNN_CHECKPOINT, meta: dict | None = None) -> Path:
    """Save ``state_dict`` + metadata. Creates the models/cnn directory."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError("PyTorch is required to save a checkpoint.") from exc
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "classes": config.CARDD_CLASSES, "meta": meta or {}}, path)
    return path


def load_checkpoint(path: Path = config.CNN_CHECKPOINT, backbone: str = "resnet18", map_location="cpu"):
    """Rebuild a model and load its weights. Raises ``FileNotFoundError`` if no checkpoint."""
    try:
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError("PyTorch is required to load a checkpoint.") from exc
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"No CNN checkpoint at '{path}'. Train it on Colab/Kaggle first "
            f"(notebooks/04_image_training_colab.ipynb) or use the YOLO detector.")
    payload = torch.load(path, map_location=map_location)
    model = build_model(backbone=backbone, pretrained=False)
    model.load_state_dict(payload["state_dict"])
    model.eval()
    return model, payload
