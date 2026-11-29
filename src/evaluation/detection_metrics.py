"""Object-detection metrics: IoU matching, precision, recall, AP and mAP.

Implemented with plain Python/NumPy so evaluation does not require
pycocotools.  Inputs are dictionaries keyed by image name:

    gt[image]  = [{"category": str, "bbox": [x1, y1, x2, y2]}, ...]
    pred[image] = [{"category": str, "bbox": [...], "confidence": float}, ...]

Only metrics that can be computed from these lists are returned.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np


def iou(a: list[float], b: list[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / (area_a + area_b - inter) if (area_a + area_b - inter) > 0 else 0.0


def average_precision(recalls: list[float], precisions: list[float]) -> float:
    """All-point interpolated AP (matches the common COCO-style definition)."""
    if not recalls:
        return 0.0
    mrec = np.concatenate(([0.0], np.asarray(recalls), [1.0]))
    mpre = np.concatenate(([1.0], np.asarray(precisions), [0.0]))
    mpre = np.maximum.accumulate(mpre[::-1])[::-1]
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def evaluate_detections(gt: dict, pred: dict, classes: list[str],
                        iou_thresholds: tuple[float, ...] = (0.5, 0.75)) -> dict:
    """Compute per-class AP at each IoU plus P/R at 0.5 and mAP values."""
    results = {"classes": {}, "iou_thresholds": list(iou_thresholds)}
    ap_by_iou: dict[float, list[float]] = defaultdict(list)

    for cls in classes:
        per_threshold = {}
        for thr in iou_thresholds:
            scores, matches = [], []
            n_gt = 0
            for image, gts in gt.items():
                g = [x for x in gts if x.get("category") == cls and x.get("bbox")]
                n_gt += len(g)
                used = [False] * len(g)
                preds = sorted((p for p in pred.get(image, [])
                                if p.get("category") == cls and p.get("bbox")),
                               key=lambda p: p.get("confidence", 0.0), reverse=True)
                for p in preds:
                    best_i, best_iou = -1, 0.0
                    for i, box in enumerate(g):
                        if used[i]:
                            continue
                        v = iou(p["bbox"], box["bbox"])
                        if v > best_iou:
                            best_i, best_iou = i, v
                    scores.append(float(p.get("confidence", 0.0)))
                    if best_iou >= thr and best_i >= 0:
                        used[best_i] = True
                        matches.append(1)
                    else:
                        matches.append(0)
            order = np.argsort(scores)[::-1] if scores else []
            tp = np.cumsum(np.asarray(matches, dtype=float)[order]) if len(order) else np.array([])
            fp = np.cumsum(1 - np.asarray(matches, dtype=float)[order]) if len(order) else np.array([])
            recalls = (tp / n_gt).tolist() if n_gt else []
            precisions = (tp / np.maximum(tp + fp, 1e-9)).tolist() if len(tp) else []
            ap = average_precision(recalls, precisions) if n_gt else 0.0
            per_threshold[f"ap@{thr:.2f}"] = round(ap, 4)
            per_threshold[f"n_gt@{thr:.2f}"] = n_gt
            if thr == 0.5:
                per_threshold["precision@0.50"] = round(float(precisions[-1]) if precisions else 0.0, 4)
                per_threshold["recall@0.50"] = round(float(recalls[-1]) if recalls else 0.0, 4)
            ap_by_iou[thr].append(ap)

        per_threshold["ap@0.50"] = per_threshold.get("ap@0.50", 0.0)
        results["classes"][cls] = per_threshold

    # mAP@0.5 and mAP@0.75 from the thresholds actually evaluated
    for thr in iou_thresholds:
        if ap_by_iou.get(thr):
            results[f"mAP@{thr:.2f}"] = round(float(np.mean(ap_by_iou[thr])), 4)
    results["n_classes"] = len(classes)
    return results
