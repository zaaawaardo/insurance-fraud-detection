"""PyTorch dataset for the CarDD damage-classification baseline.

The primary image pipeline in this project is object detection (YOLO11n, see
``src/detection``).  ``src/image_model`` is the CNN baseline required by the
root README.  It treats CarDD as a **multi-label** problem: one image may show
several damage types, so the target is a 6-value multi-hot vector.

PyTorch/torchvision are optional imports: data inspection and tests must still
work on a laptop without them.  Install them on Colab/Kaggle before training.
"""
from __future__ import annotations

import json
from pathlib import Path

from src import config

try:  # optional dependency
    from torch.utils.data import Dataset as _TorchDataset
except ImportError:  # pragma: no cover - exercised on machines without torch
    _TorchDataset = object

CARDD_CLASSES = list(config.CARDD_CLASSES)


def build_cardd_index(cardd_root: Path | None = None, split: str = "train") -> list[dict]:
    """Return ``[{"image": Path, "labels": [0/1,...], "classes": [...]}, ...]``.

    Uses the official CarDD COCO split.  This function needs no PyTorch.
    """
    if split not in ("train", "val", "test"):
        raise ValueError("split must be train, val or test")
    cardd_root = Path(cardd_root or config.RAW_CARDD)
    ann_path = cardd_root / "annotations" / f"instances_{split}2017.json"
    if not ann_path.exists():
        raise FileNotFoundError(f"Missing CarDD annotations: {ann_path}")
    data = json.loads(ann_path.read_text())
    cat_name = {c["id"]: c["name"] for c in data.get("categories", [])}
    anns_by_image: dict[int, set[str]] = {}
    for a in data.get("annotations", []):
        anns_by_image.setdefault(a["image_id"], set()).add(cat_name.get(a["category_id"], ""))

    index = []
    for im in data.get("images", []):
        name = Path(im["file_name"]).name
        path = cardd_root / f"{split}2017" / name
        if not path.exists():
            # fall back to a recursive lookup (layout differences are common)
            matches = list(cardd_root.rglob(name))
            if not matches:
                continue
            path = matches[0]
        present = anns_by_image.get(im["id"], set())
        vector = [1.0 if c in present else 0.0 for c in CARDD_CLASSES]
        index.append({"image": path, "labels": vector,
                      "classes": [c for c in CARDD_CLASSES if c in present]})
    return index


class DamageClassificationDataset(_TorchDataset):
    """Multi-label image dataset (requires torch + torchvision)."""

    def __init__(self, samples: list[dict], transform=None):
        self.samples = samples
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        from PIL import Image
        sample = self.samples[idx]
        image = Image.open(sample["image"]).convert("RGB")
        if self.transform is not None:
            image = self.transform(image)
        import torch
        return image, torch.tensor(sample["labels"], dtype=torch.float32)


def build_transform(size: int = 224, train: bool = False):
    """Torchvision transform pipeline (raises a clear error if torchvision is missing)."""
    try:
        from torchvision import transforms
    except ImportError as exc:  # pragma: no cover
        raise ImportError("torchvision is required for the CNN baseline. "
                          "Install it on Colab/Kaggle: pip install torch torchvision") from exc
    ops = [transforms.Resize((size, size))]
    if train:
        ops += [transforms.RandomHorizontalFlip(), transforms.ColorJitter(brightness=0.15, contrast=0.15)]
    ops += [transforms.ToTensor(), transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])]
    return transforms.Compose(ops)


def make_dataloaders(cardd_root: Path | None = None, size: int = 224, batch_size: int = 32,
                     num_workers: int = 2, splits: tuple[str, ...] = ("train", "val")) -> dict:
    """Build DataLoaders for the requested splits. Requires torch."""
    try:
        from torch.utils.data import DataLoader
    except ImportError as exc:  # pragma: no cover
        raise ImportError("PyTorch is required for the CNN baseline. Install on Colab/Kaggle.") from exc
    out = {}
    for split in splits:
        samples = build_cardd_index(cardd_root, split)
        ds = DamageClassificationDataset(samples, build_transform(size, train=(split == "train")))
        out[split] = DataLoader(ds, batch_size=batch_size, shuffle=(split == "train"),
                                num_workers=num_workers, pin_memory=True)
    return out
