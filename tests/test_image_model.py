"""Tests for the image-model code: conversion, splits, metrics, formatting, CNN.

All fixtures are tiny synthetic files in ``tmp_path``. They are not datasets
and produce no project results.
"""
import csv
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import CARDD_CLASSES
from src.data.annotation_converter import bbox_to_yolo, build_cardd, build_car_parts_and_damages, labels_for_image
from src.data.annotation_reader import Ann
from src.data.dataset_splitter import assert_disjoint, grouped_split, split_lookup
from src.evaluation.classification_metrics import multilabel_report
from src.evaluation.detection_metrics import evaluate_detections, iou
from src.image_model.dataset import build_cardd_index
from src.inference.output_formatter import build_result, format_detection, normalize_bbox


def _img(path: Path, size=(100, 80)):
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, (20, 30, 40)).save(path)


def _coco_file(path: Path, images, categories, annotations):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"images": images, "categories": categories, "annotations": annotations}))


def _supervisely(pkg: Path, class_titles, image_names):
    (pkg / "File1" / "ann").mkdir(parents=True, exist_ok=True)
    (pkg / "File1" / "img").mkdir(parents=True, exist_ok=True)
    (pkg / "meta.json").write_text(json.dumps({"classes": [{"title": t} for t in class_titles], "tags": []}))
    for name in image_names:
        _img(pkg / "File1" / "img" / name)
        data = {"tags": [], "description": "", "size": {"width": 100, "height": 80},
                "objects": [{"id": 1, "classId": 1, "classTitle": class_titles[0], "description": "",
                             "geometryType": "polygon", "labelerLogin": "t", "createdAt": "", "updatedAt": "",
                             "tags": [], "points": {"exterior": [[10, 10], [30, 10], [30, 30], [10, 30]],
                                                    "interior": []}}]}
        (pkg / "File1" / "ann" / f"{name}.json").write_text(json.dumps(data))


def test_bbox_and_labels():
    assert bbox_to_yolo([0, 0, 50, 40], 100, 80) == pytest.approx((0.25, 0.25, 0.5, 0.5))
    anns = [Ann("x.jpg", "dent", [0, 0, 50, 40])]
    assert labels_for_image(anns, ["dent", "scratch"], (100, 80)) == ["0 0.250000 0.250000 0.500000 0.500000"]
    with pytest.raises(ValueError):
        bbox_to_yolo([0, 0, 0, 0], 100, 80)


def test_grouped_split_keeps_pairs_together():
    names = ["a.png", "b.png", "c.png", "d.png", "e.png", "f.png"]
    splits = grouped_split(names, seed=42)
    assert sum(len(v) for v in splits.values()) == len(names)
    assert_disjoint(splits)
    # the same canonical name in two packages can only appear once after set()
    lookup = split_lookup(grouped_split(names + ["A.PNG"], seed=42))
    assert lookup["a.png"] == lookup["A.PNG"]


def test_grouped_split_rejects_too_few_groups():
    with pytest.raises(ValueError):
        grouped_split(["a.png", "A.png"])


def _fake_cardd(root: Path):
    cats = [{"id": i + 1, "name": c} for i, c in enumerate(CARDD_CLASSES)]
    for split, count in (("train", 2), ("val", 1), ("test", 1)):
        images, annotations = [], []
        for i in range(count):
            name = f"{split}_{i}.jpg"
            _img(root / f"{split}2017" / name)
            images.append({"id": i + 1, "file_name": name, "width": 100, "height": 80})
            annotations.append({"id": i + 1, "image_id": i + 1, "category_id": 1,
                                "bbox": [10, 10, 20, 20], "segmentation": [], "area": 400})
        _coco_file(root / "annotations" / f"instances_{split}2017.json", images, cats, annotations)


def test_build_cardd_dataset(tmp_path):
    raw = tmp_path / "raw"
    _fake_cardd(raw)
    out = tmp_path / "out"
    build = build_cardd(out, cardd_root=raw, copy=True)
    assert build.name == "cardd"
    assert build.splits == {"train": 2, "val": 1, "test": 1}
    assert (out / "cardd" / "data.yaml").exists()
    label = (out / "cardd" / "train" / "labels" / "train_0.txt").read_text().strip()
    assert label == "0 0.200000 0.250000 0.200000 0.250000"
    index = build_cardd_index(raw, "train")
    assert len(index) == 2 and index[0]["labels"][0] == 1.0


def test_build_car_parts_and_damages(tmp_path):
    raw = tmp_path / "raw"
    _supervisely(raw / "Car parts dataset", ["Dent", "Scratch"], ["same.png", "d1.png", "d2.png"])
    _supervisely(raw / "Car damages dataset", ["Front-bumper"], ["same.png", "p1.png", "p2.png"])
    parts, damages, paired = build_car_parts_and_damages(tmp_path / "out", parts_root=raw, copy=True)
    assert parts.role == "part" and damages.role == "damage"
    assert parts.n_images == 3 and damages.n_images == 3
    assert paired["n_paired_images"] == 1
    entry = paired["images"][0]
    assert entry["image"] == "same.png" and entry["damage_classes"] == ["Dent"]
    # same split for the paired image in both datasets
    split = entry["split"]
    assert (tmp_path / "out" / "car_parts" / split / "labels" / "same.txt").exists()
    assert (tmp_path / "out" / "car_damages_extra" / split / "labels" / "same.txt").exists()


def test_classification_metrics():
    y_true = [[1, 0], [0, 1], [1, 1]]
    y_pred = [[1, 0], [0, 0], [1, 1]]
    report = multilabel_report(y_true, y_pred, ["dent", "scratch"])
    assert report["classes"]["dent"]["tp"] == 2
    assert report["classes"]["scratch"]["fn"] == 1
    assert report["exact_match_accuracy"] == pytest.approx(2 / 3, abs=1e-4)
    assert 0 <= report["macro_f1"] <= 1


def test_detection_metrics():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1.0
    gt = {"a.jpg": [{"category": "dent", "bbox": [0, 0, 10, 10]}]}
    pred = {"a.jpg": [{"category": "dent", "bbox": [0, 0, 10, 10], "confidence": 0.9}]}
    report = evaluate_detections(gt, pred, ["dent"])
    assert report["mAP@0.50"] == 1.0
    assert report["classes"]["dent"]["recall@0.50"] == 1.0


def test_output_formatter_contract():
    result = build_result("path/to/car.jpg", [
        {"category": "dent", "confidence": 0.81234, "bbox": [1, 2, 30, 40], "part": None},
        {"damage_type": "scratch", "confidence": 0.5, "bbox": [5, 5, 5, 5]},
        {"damage_type": "crack", "confidence": 0.4, "bbox": None},
    ])
    assert result["image"] == "car.jpg"
    assert [d["damage_type"] for d in result["detections"]] == ["dent", "scratch", "crack"]
    assert result["detections"][0]["confidence"] == 0.8123
    assert result["detections"][1]["bbox"] is None          # degenerate box rejected
    assert "severity" not in result["detections"][2]
    assert result["detections"][0]["part"] is None


def test_normalize_bbox():
    assert normalize_bbox([1, 2, 3, 4]) == [1.0, 2.0, 3.0, 4.0]
    assert normalize_bbox([3, 2, 1, 4]) is None
    assert normalize_bbox(None) is None


def test_prediction_csv_export(tmp_path):
    from src.image_model.evaluate import write_predictions_csv

    samples = [{"image": tmp_path / "a.jpg"}, {"image": tmp_path / "b.jpg"}]
    y_true = [[1, 0, 0, 0, 0, 0], [0, 0, 1, 0, 0, 0]]
    y_score = [[0.9, 0.1, 0.2, 0.0, 0.0, 0.0], [0.1, 0.0, 0.7, 0.0, 0.0, 0.0]]
    out = write_predictions_csv(samples, y_score, y_true, tmp_path / "preds.csv", threshold=0.5)
    rows = list(csv.DictReader(out.open()))
    assert len(rows) == 2
    assert rows[0]["image_id"] == "a.jpg"
    assert rows[0]["true_damage_types"] == "dent"
    assert rows[0]["predicted_damage_types"] == "dent"
    assert rows[0]["exact_match"] == "1"
    assert rows[1]["predicted_damage_types"] == "crack"
    assert float(rows[1]["crack_score"]) == 0.7


def test_model_build_if_torch_available():
    torch = pytest.importorskip("torch")
    pytest.importorskip("torchvision")
    from src.image_model.model import build_model
    model = build_model("resnet18", num_classes=6, pretrained=False)
    assert model.fc.out_features == 6
