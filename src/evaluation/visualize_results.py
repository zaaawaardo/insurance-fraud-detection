"""Draw predicted boxes and save result figures (Pillow + matplotlib)."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

PALETTE = ["#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4", "#42d4f4", "#f032e6", "#bfef45"]


def draw_predictions(image_path: Path, detections: list[dict], out_path: Path,
                     max_side: int = 1200) -> Path:
    """Draw ``[{"damage_type"|"part"|"category", "bbox", "confidence"}]`` boxes on an image."""
    im = Image.open(image_path).convert("RGB")
    scale = min(1.0, max_side / max(im.size))
    if scale < 1:
        im = im.resize((int(im.width * scale), int(im.height * scale)))
    draw = ImageDraw.Draw(im)
    for i, d in enumerate(detections):
        bbox = d.get("bbox")
        if not bbox:
            continue
        colour = PALETTE[i % len(PALETTE)]
        box = [v * scale for v in bbox]
        draw.rectangle(box, outline=colour, width=3)
        label = d.get("damage_type") or d.get("part") or d.get("category") or "object"
        conf = d.get("confidence")
        text = f"{label} {conf:.2f}" if isinstance(conf, (int, float)) else label
        draw.text((box[0] + 4, max(0, box[1] - 12)), text, fill=colour)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path)
    return out_path


def plot_pr_curve(recalls: list[float], precisions: list[float], out_path: Path, title: str = "Precision-Recall") -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(recalls, precisions)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.05)
    ax.set_title(title)
    fig.tight_layout()
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
