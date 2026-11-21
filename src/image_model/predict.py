"""Predict damage types for one image with the CNN baseline.

This is a *classification* baseline: it lists damage types and confidences but
cannot localise them (bbox stays ``None``) and cannot identify the car part
(part stays ``None``).  The detection pipeline in ``src/detection`` is the
primary path for part + location + severity-aware output.
"""
from __future__ import annotations

from pathlib import Path

from src import config


def predict_image(image_path: Path, checkpoint: Path = config.CNN_CHECKPOINT,
                  threshold: float = 0.5, size: int = 224, backbone: str = "resnet18",
                  device: str | None = None) -> dict:
    """Return ``{"damage_type": ..., "confidence": ...}`` entries above threshold."""
    try:
        import torch
        from PIL import Image
    except ImportError as exc:  # pragma: no cover
        raise ImportError("PyTorch and Pillow are required for prediction.") from exc
    from src.image_model.dataset import build_transform
    from src.image_model.model import load_checkpoint

    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(checkpoint, backbone=backbone, map_location=device)
    model.to(device).eval()
    image = Image.open(image_path).convert("RGB")
    tensor = build_transform(size, train=False)(image).unsqueeze(0).to(device)
    with torch.no_grad():
        probs = torch.sigmoid(model(tensor))[0].cpu().tolist()
    detections = [
        {"damage_type": name, "confidence": round(float(p), 4)}
        for name, p in zip(config.CARDD_CLASSES, probs) if float(p) >= threshold
    ]
    detections.sort(key=lambda d: d["confidence"], reverse=True)
    return {
        "image": image_path.name,
        "source": "cnn_classifier",
        "detections": detections,
        "part": None,
        "severity": "unknown",
        "bbox": None,
        "note": "CNN classification has no localisation; bbox/part/severity are unknown.",
    }
