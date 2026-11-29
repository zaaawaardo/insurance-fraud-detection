"""Train the CNN damage-classification baseline (run on Colab / Kaggle GPU only).

Usage:
    python -m src.image_model.train --epochs 20 --batch-size 32 --backbone resnet18 --pretrained

The dataset comes from ``src.image_model.dataset`` (CarDD, multi-label).
The best checkpoint is written to ``models/cnn/cardd_cnn.pt`` and the training
history to ``reports/results/cnn_history.json``.  No metrics are fabricated:
only what this script measures is written.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from src import config
from src.evaluation.classification_metrics import multilabel_report


def train(epochs: int = 20, batch_size: int = 32, lr: float = 3e-4, size: int = 224,
          backbone: str = "resnet18", pretrained: bool = False, num_workers: int = 2,
          patience: int = 5, device: str | None = None) -> dict:
    try:
        import numpy as np
        import torch
        import torch.nn as nn
    except ImportError as exc:  # pragma: no cover
        raise ImportError("PyTorch is required for training. Use Google Colab / Kaggle.") from exc

    from src.image_model.dataset import make_dataloaders
    from src.image_model.model import build_model, save_checkpoint

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(config.RANDOM_SEED)
    loaders = make_dataloaders(size=size, batch_size=batch_size, num_workers=num_workers,
                               splits=("train", "val"))
    train_dl, val_dl = loaders["train"], loaders["val"]
    if len(train_dl) == 0 or len(val_dl) == 0:
        raise RuntimeError("Empty train/val loader - check that the CarDD dataset is present.")

    model = build_model(backbone=backbone, pretrained=pretrained).to(device)
    criterion = nn.BCEWithLogitsLoss()
    optim = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=max(1, epochs))
    scaler = torch.cuda.amp.GradScaler(enabled=(device == "cuda"))

    history = {"device": device, "backbone": backbone, "epochs": [], "best_val_macro_f1": -1.0}
    best_path = config.CNN_CHECKPOINT
    best_f1, epochs_without_improvement = -1.0, 0

    for epoch in range(1, epochs + 1):
        started = time.time()
        model.train()
        train_loss = 0.0
        for images, targets in train_dl:
            images, targets = images.to(device), targets.to(device)
            optim.zero_grad(set_to_none=True)
            with torch.cuda.amp.autocast(enabled=(device == "cuda")):
                logits = model(images)
                loss = criterion(logits, targets)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            train_loss += float(loss.item()) * images.size(0)
        train_loss /= max(1, len(train_dl.dataset))

        model.eval()
        val_loss, scores, truths = 0.0, [], []
        with torch.no_grad():
            for images, targets in val_dl:
                images, targets = images.to(device), targets.to(device)
                logits = model(images)
                val_loss += float(criterion(logits, targets).item()) * images.size(0)
                scores.append(torch.sigmoid(logits).cpu().numpy())
                truths.append(targets.cpu().numpy())
        val_loss /= max(1, len(val_dl.dataset))
        y_score = np.concatenate(scores) if scores else np.zeros((0, len(config.CARDD_CLASSES)))
        y_true = np.concatenate(truths) if truths else np.zeros((0, len(config.CARDD_CLASSES)))
        report = multilabel_report(y_true, (y_score >= 0.5).astype(int), config.CARDD_CLASSES)

        entry = {"epoch": epoch, "train_loss": round(train_loss, 5), "val_loss": round(val_loss, 5),
                 "val_macro_f1": report["macro_f1"], "val_exact_match_accuracy": report["exact_match_accuracy"],
                 "seconds": round(time.time() - started, 2)}
        history["epochs"].append(entry)
        print(f"epoch {epoch:02d} | train_loss {train_loss:.4f} | val_loss {val_loss:.4f} "
              f"| val_macro_f1 {report['macro_f1']:.4f} | {entry['seconds']}s")

        if report["macro_f1"] > best_f1:
            best_f1 = report["macro_f1"]
            epochs_without_improvement = 0
            history["best_val_macro_f1"] = best_f1
            history["best_epoch"] = epoch
            save_checkpoint(model, best_path, meta={"epoch": epoch, "val_macro_f1": best_f1,
                                                    "backbone": backbone, "size": size})
        else:
            epochs_without_improvement += 1
        scheduler.step()
        if epochs_without_improvement >= patience:
            print(f"Early stopping after {patience} epochs without improvement.")
            break

    history["checkpoint"] = str(best_path)
    out = config.RESULTS_DIR / "cnn_history.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(history, indent=2))
    print(f"Best val macro-F1: {best_f1:.4f} | checkpoint: {best_path}")
    print(f"History written to {out}")
    return history


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--backbone", choices=["resnet18", "small"], default="resnet18")
    ap.add_argument("--pretrained", action="store_true", help="use ImageNet weights (downloads once)")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--patience", type=int, default=5)
    ap.add_argument("--device", choices=["cpu", "cuda"], default=None)
    a = ap.parse_args()
    train(epochs=a.epochs, batch_size=a.batch_size, lr=a.lr, size=a.size, backbone=a.backbone,
          pretrained=a.pretrained, num_workers=a.workers, patience=a.patience, device=a.device)


if __name__ == "__main__":
    main()
