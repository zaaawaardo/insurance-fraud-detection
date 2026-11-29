"""Evaluate the CNN damage-classification baseline.

Run on Colab / Kaggle after training (CPU is enough for evaluation, but torch
must be installed).  Writes measured metrics only; if there is no checkpoint it
raises a clear error instead of printing fake numbers.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from src import config
from src.evaluation.classification_metrics import multilabel_report


def _plot_confusion(report: dict, out_dir: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, m in report["classes"].items():
        fig, ax = plt.subplots(figsize=(3, 3))
        ax.imshow([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], cmap="Blues")
        for (i, j), v in {(0, 0): m["tn"], (0, 1): m["fp"], (1, 0): m["fn"], (1, 1): m["tp"]}.items():
            ax.text(j, i, str(v), ha="center", va="center")
        ax.set_xticks([0, 1], ["pred 0", "pred 1"])
        ax.set_yticks([0, 1], ["true 0", "true 1"])
        ax.set_title(name)
        fig.tight_layout()
        safe = name.replace(" ", "_")
        p = out_dir / f"cnn_confusion_{safe}.png"
        fig.savefig(p, dpi=120)
        plt.close(fig)
        paths.append(p)
    return paths


def write_predictions_csv(samples: list, y_score, y_true, out_path: Path,
                          threshold: float = 0.5) -> Path:
    """Export one row per test image: image id, true/predicted damage types and scores."""
    classes = list(config.CARDD_CLASSES)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["image_id", "true_damage_types", "predicted_damage_types", "exact_match"]
    for name in classes:
        key = name.replace(" ", "_")
        header += [f"{key}_true", f"{key}_score"]
    with out_path.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(header)
        for i, sample in enumerate(samples):
            true = [int(float(v) > 0.5) for v in y_true[i]]
            pred = [int(float(v) >= threshold) for v in y_score[i]]
            row = [
                Path(sample["image"]).name,
                ";".join(c for c, t in zip(classes, true) if t) or "none",
                ";".join(c for c, p in zip(classes, pred) if p) or "none",
                int(true == pred),
            ]
            for t, score in zip(true, y_score[i]):
                row += [t, round(float(score), 4)]
            writer.writerow(row)
    return out_path


def evaluate_checkpoint(checkpoint: Path = config.CNN_CHECKPOINT, split: str = "test",
                        batch_size: int = 32, size: int = 224, backbone: str = "resnet18",
                        threshold: float = 0.5, device: str | None = None,
                        make_figures: bool = True,
                        predictions_csv: Path | None = None) -> dict:
    try:
        import numpy as np
        import torch
    except ImportError as exc:  # pragma: no cover
        raise ImportError("PyTorch is required for evaluation. Install it on Colab/Kaggle.") from exc

    from src.image_model.dataset import build_cardd_index, build_transform, DamageClassificationDataset
    from src.image_model.model import load_checkpoint

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model, payload = load_checkpoint(checkpoint, backbone=backbone, map_location=device)
    model.to(device).eval()
    samples = build_cardd_index(split=split)
    if not samples:
        raise RuntimeError(f"No samples found for split '{split}'.")
    ds = DamageClassificationDataset(samples, build_transform(size, train=False))
    dl = torch.utils.data.DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)

    scores, truths = [], []
    with torch.no_grad():
        for images, targets in dl:
            logits = model(images.to(device))
            scores.append(torch.sigmoid(logits).cpu().numpy())
            truths.append(targets.numpy())
    y_score = np.concatenate(scores)
    y_true = np.concatenate(truths)
    report = multilabel_report(y_true, (y_score >= threshold).astype(int), config.CARDD_CLASSES)
    report.update({"split": split, "threshold": threshold, "checkpoint": str(checkpoint),
                   "checkpoint_meta": payload.get("meta", {})})
    if predictions_csv is not None:
        p = write_predictions_csv(samples, y_score, y_true, predictions_csv, threshold)
        print(f"Per-image predictions: {p}")

    out_dir = config.RESULTS_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / f"cnn_eval_{split}.json").write_text(json.dumps(report, indent=2))
    if make_figures:
        report["confusion_matrix_figures"] = [str(p) for p in _plot_confusion(report, config.FIGURES_CNN)]
    (out_dir / f"cnn_eval_{split}.json").write_text(json.dumps(report, indent=2))
    print(f"{split}: macro-F1={report['macro_f1']:.4f} exact-match={report['exact_match_accuracy']:.4f} "
          f"n={report['n_samples']}")
    return report


def render_markdown(report: dict) -> str:
    lines = [
        f"# CNN evaluation ({report['split']})",
        "",
        f"- Checkpoint: `{report['checkpoint']}`",
        f"- Threshold: {report['threshold']}",
        f"- Samples: {report['n_samples']}",
        f"- Macro-F1: **{report['macro_f1']}**",
        f"- Exact-match accuracy: **{report['exact_match_accuracy']}**",
        "",
        "| Class | Precision | Recall | F1 | Support |",
        "|---|---:|---:|---:|---:|",
    ]
    for name, m in report["classes"].items():
        lines.append(f"| {name} | {m['precision']} | {m['recall']} | {m['f1']} | {m['support']} |")
    return "\n".join(lines) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", type=Path, default=config.CNN_CHECKPOINT)
    ap.add_argument("--split", choices=["val", "test"], default="test")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--backbone", choices=["resnet18", "small"], default="resnet18")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--predictions-csv", type=Path, default=None,
                    help="write one row per test image with image id, true/predicted classes and scores")
    a = ap.parse_args()
    report = evaluate_checkpoint(a.checkpoint, a.split, a.batch_size, a.size, a.backbone,
                                 a.threshold, make_figures=not a.no_figures,
                                 predictions_csv=a.predictions_csv)
    print(render_markdown(report))


if __name__ == "__main__":
    main()
