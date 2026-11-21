"""Image loading / resizing / letterboxing helpers.

This is the file named in the root README (``src/data/preprocess_images.py``).
It intentionally uses Pillow only so it runs on a CPU-only laptop and in the
Phase 2 inspection environment.  The PyTorch-specific tensor conversion lives
in ``src/preprocessing/image_preprocessing.py`` / ``src/image_model/dataset.py``.

Letterboxing keeps the aspect ratio and records how to map predicted boxes
back to the original image - important for the final JSON output.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from PIL import Image

from src.config import IMAGE_EXTENSIONS


@dataclass
class LetterboxMeta:
    """How a letterboxed image maps back to the original pixels."""
    original_width: int
    original_height: int
    new_width: int
    new_height: int
    scale: float
    pad_x: int
    pad_y: int

    def box_to_original(self, box: list[float]) -> list[float]:
        """Map ``[x1, y1, x2, y2]`` from letterboxed pixels back to the original image."""
        x1, y1, x2, y2 = box
        return [
            max(0.0, (x1 - self.pad_x) / self.scale),
            max(0.0, (y1 - self.pad_y) / self.scale),
            min(float(self.original_width), (x2 - self.pad_x) / self.scale),
            min(float(self.original_height), (y2 - self.pad_y) / self.scale),
        ]


def iter_image_paths(root: Path) -> list[Path]:
    """All image files under ``root`` with a supported extension."""
    return sorted(p for p in Path(root).rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)


def load_image(path: Path, mode: str = "RGB") -> Image.Image:
    """Open an image and fully load it (so the file handle is released)."""
    with Image.open(path) as im:
        im.load()
        return im.convert(mode)


def letterbox(image: Image.Image, size: int | tuple[int, int] = 640) -> tuple[Image.Image, LetterboxMeta]:
    """Resize keeping aspect ratio and pad with grey to a square (YOLO convention)."""
    target_w, target_h = (size, size) if isinstance(size, int) else size
    w, h = image.size
    scale = min(target_w / w, target_h / h)
    new_w, new_h = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = image.resize((new_w, new_h), Image.BILINEAR)
    pad_x, pad_y = (target_w - new_w) // 2, (target_h - new_h) // 2
    canvas = Image.new("RGB", (target_w, target_h), (114, 114, 114))
    canvas.paste(resized, (pad_x, pad_y))
    return canvas, LetterboxMeta(w, h, new_w, new_h, scale, pad_x, pad_y)


def resize_image(image: Image.Image, size: int | tuple[int, int] = 640) -> Image.Image:
    """Plain resize (distorts aspect ratio) - use ``letterbox`` for detectors."""
    target = (size, size) if isinstance(size, int) else size
    return image.resize(target, Image.BILINEAR)


def crop_bbox(image: Image.Image, bbox: list[float], padding: float = 0.0) -> Image.Image:
    """Crop ``[x1, y1, x2, y2]`` with optional relative padding, clamped to the image."""
    x1, y1, x2, y2 = bbox
    w, h = image.size
    pad_w, pad_h = (x2 - x1) * padding, (y2 - y1) * padding
    box = (max(0, int(x1 - pad_w)), max(0, int(y1 - pad_h)),
           min(w, int(x2 + pad_w)), min(h, int(y2 + pad_h)))
    if box[2] <= box[0] or box[3] <= box[1]:
        raise ValueError(f"Empty crop for bbox={bbox} in image of size {image.size}")
    return image.crop(box)


def preprocess_image(path: Path, size: int = 640, mode: str = "RGB") -> tuple[Image.Image, LetterboxMeta]:
    """Convenience: load + letterbox a file for detector inference."""
    return letterbox(load_image(path, mode=mode), size=size)
