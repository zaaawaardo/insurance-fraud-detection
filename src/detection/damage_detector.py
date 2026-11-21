"""YOLO11n damage detector wrapper (train on Colab/Kaggle, infer locally).

The Ultralytics package is an *optional* dependency.  Importing this module is
cheap on a CPU-only laptop; constructing a detector without weights or without
Ultralytics raises a clear error instead of returning fake detections.
"""
from __future__ import annotations

from pathlib import Path

from src import config


class DetectorUnavailableError(RuntimeError):
    """Raised when weights or the Ultralytics package are missing."""


class YoloDetector:
    """Thin wrapper around ``ultralytics.YOLO`` for inference and training."""

    kind = "detector"
    default_weights = config.DAMAGE_CHECKPOINT

    def __init__(self, weights: Path | str | None = None, device: str | None = None):
        self.weights = Path(weights or self.default_weights)
        self.device = device
        self._model = None

    def is_available(self) -> bool:
        return self.weights.exists()

    def _load(self):
        if not self.weights.exists():
            raise DetectorUnavailableError(
                f"No weights at '{self.weights}'. Train on Colab/Kaggle "
                f"(notebooks/04_image_training_colab.ipynb) and copy the .pt file there.")
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise DetectorUnavailableError("ultralytics is not installed. pip install ultralytics") from exc
        if self._model is None:
            self._model = YOLO(str(self.weights))
        return self._model

    def detect(self, image_path: Path | str, conf: float = config.DEFAULT_CONFIDENCE,
               iou: float = config.DEFAULT_IOU) -> list[dict]:
        """Return detections with pixel ``bbox`` and ``confidence``."""
        model = self._load()
        kwargs = {"conf": conf, "iou": iou, "verbose": False}
        if self.device:
            kwargs["device"] = self.device
        results = model.predict(str(image_path), **kwargs)
        out: list[dict] = []
        for result in results:
            names = result.names
            if result.boxes is None:
                continue
            for box in result.boxes:
                cls_id = int(box.cls.item())
                xyxy = [round(float(v), 2) for v in box.xyxy[0].tolist()]
                out.append({
                    "category": names.get(cls_id, str(cls_id)),
                    "confidence": round(float(box.conf.item()), 4),
                    "bbox": xyxy,
                })
        out.sort(key=lambda d: d["confidence"], reverse=True)
        return out

    def train(self, data_yaml: Path | str, epochs: int = 100, imgsz: int = 640,
              batch: int = 16, device: str | None = None, project: Path | None = None,
              name: str | None = None, **kwargs) -> object:
        """Train from a YOLO data.yaml. Intended for Colab/Kaggle only."""
        try:
            from ultralytics import YOLO
        except ImportError as exc:  # pragma: no cover
            raise DetectorUnavailableError("ultralytics is not installed. pip install ultralytics") from exc
        model = YOLO("yolo11n.pt")  # pretrained nano checkpoint
        return model.train(data=str(data_yaml), epochs=epochs, imgsz=imgsz, batch=batch,
                           device=device or (0 if self._cuda() else "cpu"),
                           project=str(project or config.MODELS_DIR), name=name or self.kind, **kwargs)

    @staticmethod
    def _cuda() -> bool:
        try:
            import torch
            return torch.cuda.is_available()
        except ImportError:
            return False


class DamageDetector(YoloDetector):
    kind = "damage_detection"
    default_weights = config.DAMAGE_CHECKPOINT
