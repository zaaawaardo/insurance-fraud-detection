"""Draw annotations on images and plot class counts (ADDED FILE).

WHY: Phase 2 requires "display sample images with their annotations" and class counts.
Uses only Pillow + matplotlib (no OpenCV) to keep dependencies small.
"""
from __future__ import annotations

import random
from pathlib import Path

from PIL import Image, ImageDraw

PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45",
           "#fabed4", "#469990", "#dcbeff", "#9a6324", "#800000", "#aaffc3", "#808000", "#000075"]


def draw_annotations(img_path: Path, anns: list, categories: list, max_side: int = 900) -> Image.Image:
    im = Image.open(img_path).convert("RGB")
    scale = min(1.0, max_side / max(im.size))
    if scale < 1:
        im = im.resize((int(im.width * scale), int(im.height * scale)))
    d = ImageDraw.Draw(im)
    for a in anns:
        col = PALETTE[categories.index(a.category) % len(PALETTE)] if a.category in categories else "#ffffff"
        for poly in a.polygons:
            pts = [(poly[i] * scale, poly[i + 1] * scale) for i in range(0, len(poly) - 1, 2)]
            d.line(pts + [pts[0]], fill=col, width=2)
        if a.bbox:
            x1, y1, x2, y2 = [v * scale for v in a.bbox]
            d.rectangle([x1, y1, x2, y2], outline=col, width=2)
            d.text((x1 + 3, max(0, y1 - 11)), a.category, fill=col)
    return im


def save_samples(annotation_set, img_index: dict, out_dir: Path, n: int = 12, seed: int = 42) -> list:
    """Save n randomly chosen annotated images (fixed seed -> reproducible). Returns saved paths."""
    by_img = {}
    for a in annotation_set.anns:
        by_img.setdefault(a.image, []).append(a)
    names = [k for k in sorted(by_img) if k in img_index]
    random.Random(seed).shuffle(names)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    for nm in names[:n]:
        im = draw_annotations(img_index[nm][0], by_img[nm], annotation_set.categories)
        p = out_dir / f"{Path(nm).stem}_annotated.png"
        im.save(p)
        saved.append(p)
    return saved


def plot_class_distribution(stats: dict, out_path: Path) -> Path | None:
    """Horizontal bar chart of annotations per class for one annotation set (stats = set_statistics output)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    data = stats["annotations_per_class"]
    if not data:
        return None
    fig, ax = plt.subplots(figsize=(8, max(3, 0.35 * len(data))))
    ax.barh(list(data)[::-1], list(data.values())[::-1])
    ax.set_xlabel("number of annotations")
    ax.set_title(f"Class distribution - {stats['source']}")
    fig.tight_layout()
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return Path(out_path)
