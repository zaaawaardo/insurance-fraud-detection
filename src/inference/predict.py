"""Public image-inference interface: ``analyze_image(path) -> dict``.

Priority:
1. YOLO11n damage detector (+ optional part detector + association);
2. CNN damage-classification baseline if only its checkpoint exists;
3. otherwise raise ``ModelsUnavailableError`` - never return invented output.

Severity is always ``"unknown"`` because no severity labels/model exist.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src import config
from src.detection.associate import associate_damage_to_part
from src.detection.damage_detector import DamageDetector, DetectorUnavailableError
from src.detection.part_detector import PartDetector
from src.inference.output_formatter import build_result


class ModelsUnavailableError(RuntimeError):
    """Raised when neither a detector nor a classifier checkpoint is available."""


def _detect_with_yolo(image_path: Path, damage_weights: Path | None, part_weights: Path | None,
                      conf: float, iou: float, device: str | None) -> tuple[list[dict], list[str]] | None:
    damage = DamageDetector(damage_weights, device=device)
    if not damage.is_available():
        return None
    try:
        raw = damage.detect(image_path, conf=conf, iou=iou)
    except DetectorUnavailableError:
        return None
    notes = [f"damage detector: {damage.weights}"]
    detections = [{"damage_type": d["category"], "confidence": d["confidence"], "bbox": d["bbox"],
                   "part": None, "severity": "unknown"} for d in raw]

    part = PartDetector(part_weights, device=device)
    if part.is_available():
        try:
            parts = part.detect(image_path, conf=conf, iou=iou)
            detections = associate_damage_to_part(detections, parts)
            notes.append(f"part detector: {part.weights} (containment-based association)")
        except DetectorUnavailableError:
            pass
    else:
        notes.append("no part-detector weights: 'part' is null")
    return detections, notes


def _detect_with_cnn(image_path: Path, conf: float) -> tuple[list[dict], list[str]] | None:
    if not config.CNN_CHECKPOINT.exists():
        return None
    from src.image_model.predict import predict_image
    result = predict_image(image_path, checkpoint=config.CNN_CHECKPOINT, threshold=conf)
    detections = [{"damage_type": d["damage_type"], "confidence": d["confidence"], "bbox": None,
                   "part": None, "severity": "unknown"} for d in result["detections"]]
    notes = [f"CNN classification fallback: {config.CNN_CHECKPOINT}",
             "classification only: no bbox, no part"]
    return detections, notes


def analyze_image(image_path: str | Path, damage_weights: Path | None = None,
                  part_weights: Path | None = None, conf: float = config.DEFAULT_CONFIDENCE,
                  iou: float = config.DEFAULT_IOU, device: str | None = None) -> dict:
    """Analyse one vehicle photo and return the public JSON-compatible result."""
    image_path = Path(image_path)
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")
    if image_path.suffix.lower() not in config.IMAGE_EXTENSIONS:
        raise ValueError(f"Unsupported image extension '{image_path.suffix}'")

    result = _detect_with_yolo(image_path, damage_weights, part_weights, conf, iou, device)
    source = "yolo11n"
    if result is None:
        result = _detect_with_cnn(image_path, conf)
        source = "cnn_classifier"
    if result is None:
        raise ModelsUnavailableError(
            "No image model weights found. Train on Google Colab / Kaggle first "
            "(notebooks/04_image_training_colab.ipynb) and place the checkpoint in "
            f"'{config.DAMAGE_CHECKPOINT}' (YOLO) or '{config.CNN_CHECKPOINT}' (CNN). "
            "This project does not train models locally.")

    detections, notes = result
    notes.append("severity is 'unknown': no severity labels exist in the datasets")
    return build_result(image_path, detections, source=source, notes=notes)


def analyze_images(paths: list[str | Path], **kwargs) -> list[dict]:
    return [analyze_image(p, **kwargs) for p in paths]


def main() -> None:
    ap = argparse.ArgumentParser(description="Analyse one vehicle image and print JSON.")
    ap.add_argument("image", type=Path)
    ap.add_argument("--damage-weights", type=Path, default=None)
    ap.add_argument("--part-weights", type=Path, default=None)
    ap.add_argument("--conf", type=float, default=config.DEFAULT_CONFIDENCE)
    ap.add_argument("--iou", type=float, default=config.DEFAULT_IOU)
    ap.add_argument("--device", default=None)
    a = ap.parse_args()
    try:
        result = analyze_image(a.image, a.damage_weights, a.part_weights, a.conf, a.iou, a.device)
    except (ModelsUnavailableError, DetectorUnavailableError) as exc:
        sys.exit(f"ERROR: {exc}")
    json.dump(result, sys.stdout, indent=2)
    print()


if __name__ == "__main__":
    main()
