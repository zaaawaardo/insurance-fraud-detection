"""Vehicle-part detector/segmenter wrapper.

Uses the same Ultralytics wrapper as the damage detector, trained on the
21-class part package (``data/processed/images/car_parts``).  A detection is
returned only when weights exist; otherwise the caller gets a clear error.
"""
from __future__ import annotations

from src.detection.damage_detector import DetectorUnavailableError, YoloDetector
from src import config


class PartDetector(YoloDetector):
    kind = "part_detection"
    default_weights = config.PART_CHECKPOINT


__all__ = ["PartDetector", "DetectorUnavailableError"]
