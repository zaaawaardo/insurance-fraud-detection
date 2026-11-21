"""Tests for the annotation readers and inspection tools.

IMPORTANT: these tests build TINY SYNTHETIC fixtures in a temporary folder to
check that the code runs correctly. They are NOT datasets, are never saved in
data/, and produce NO project results.
"""
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data.annotation_reader import discover_annotation_sets, index_images
from src.data.dataset_inspector import classify_category, inspect_dataset


def _img(p, color=(10, 20, 30), size=(100, 80)):
    p.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", size, color).save(p)


def _supervisely(root: Path, package: str, class_title: str, image_name: str = "img1.png",
                 tags=None):
    pkg = root / package
    ann_dir = pkg / "File1" / "ann"
    img_dir = pkg / "File1" / "img"
    ann_dir.mkdir(parents=True, exist_ok=True)
    img_dir.mkdir(parents=True, exist_ok=True)
    _img(img_dir / image_name)
    (pkg / "meta.json").write_text(json.dumps({"classes": [{"title": class_title}], "tags": []}))
    data = {
        "tags": tags or [],
        "description": "",
        "size": {"width": 100, "height": 80},
        "objects": [{
            "id": 1, "classId": 1, "classTitle": class_title, "description": "",
            "geometryType": "polygon", "labelerLogin": "test",
            "createdAt": "", "updatedAt": "", "tags": tags or [],
            "points": {"exterior": [[10, 10], [30, 10], [30, 30], [10, 30]], "interior": []},
        }],
    }
    (ann_dir / f"{image_name}.json").write_text(json.dumps(data))
    return pkg


@pytest.fixture
def coco_root(tmp_path):
    _img(tmp_path / "images/a.jpg", (255, 0, 0))
    _img(tmp_path / "images/b.jpg", (0, 255, 0))
    _img(tmp_path / "images/a_copy.jpg", (255, 0, 0))         # exact duplicate of a.jpg
    (tmp_path / "images/broken.jpg").write_bytes(b"not an image")
    coco = {"images": [{"id": 1, "file_name": "a.jpg", "width": 100, "height": 80},
                       {"id": 2, "file_name": "b.jpg", "width": 100, "height": 80}],
            "categories": [{"id": 1, "name": "dent"}, {"id": 2, "name": "front_bumper"}, {"id": 3, "name": "unused"}],
            "annotations": [{"id": 1, "image_id": 1, "category_id": 1, "bbox": [10, 10, 20, 20],
                             "segmentation": [[10, 10, 30, 10, 30, 30]], "area": 400, "severity": "minor"},
                            {"id": 2, "image_id": 1, "category_id": 2, "bbox": [0, 0, 50, 50], "area": 2500},
                            {"id": 3, "image_id": 2, "category_id": 1, "bbox": [5, 5, 10, 10], "area": 100}]}
    (tmp_path / "ann.json").write_text(json.dumps(coco))
    return tmp_path


def test_coco_discovery(coco_root):
    sets, unrec = discover_annotation_sets(coco_root, index_images(coco_root))
    assert len(sets) == 1 and sets[0].fmt == "coco"
    assert len(sets[0].anns) == 3
    assert sets[0].anns[0].bbox == [10, 10, 30, 30]      # [x,y,w,h] -> [x1,y1,x2,y2]
    assert sets[0].role == "mixed"


def test_report(coco_root, tmp_path):
    rep = inspect_dataset(coco_root, "unit_test", tmp_path / "out")
    assert rep["n_image_files_on_disk"] == 4
    assert rep["image_quality"]["n_corrupted"] == 1
    assert rep["image_quality"]["n_exact_duplicate_groups"] == 1
    st = rep["annotation_sets"][0]
    assert st["annotations_per_class"] == {"dent": 2, "front_bumper": 1}
    assert st["unused_declared_categories"] == ["unused"]
    assert rep["severity_scan"]["hits"], "extra 'severity' field should be flagged"
    assert rep["pairing_scan"]["images_with_both_part_and_damage"] == 1   # a.jpg has dent + front_bumper
    assert (tmp_path / "out/unit_test_inspection.md").exists()


def test_supervisely_discovery(tmp_path):
    _supervisely(tmp_path, "Car parts dataset", "Dent")
    sets, unrec = discover_annotation_sets(tmp_path, index_images(tmp_path))
    assert len(sets) == 1 and sets[0].fmt == "supervisely"
    assert sets[0].role == "damage"
    assert sets[0].categories == ["Dent"]
    ann = sets[0].anns[0]
    assert ann.image == "img1.png"
    assert ann.bbox == [10.0, 10.0, 30.0, 30.0]
    assert ann.polygons == [[10.0, 10.0, 30.0, 10.0, 30.0, 30.0, 10.0, 30.0]]
    assert not unrec


def test_supervisely_pairing_and_roles(tmp_path):
    _supervisely(tmp_path, "Car parts dataset", "Dent", image_name="same.png")
    _supervisely(tmp_path, "Car damages dataset", "Front-bumper", image_name="same.png")
    rep = inspect_dataset(tmp_path, "pair_unit", tmp_path / "out")
    roles = sorted(s["role"] for s in rep["annotation_sets"])
    assert roles == ["damage", "part"]
    assert rep["pairing_scan"]["images_with_both_part_and_damage"] == 1
    # folder-name vs content mismatch must be surfaced, not hidden
    assert any("Folder name suggests" in n for s in rep["annotation_sets"] for n in s["notes"])


def test_severity_tag_flagged(tmp_path):
    _supervisely(tmp_path, "pkg", "Dent", tags=[{"name": "severity", "value": "minor"}])
    rep = inspect_dataset(tmp_path, "tag_unit", tmp_path / "out")
    assert any(h["where"] == "annotation tag" for h in rep["severity_scan"]["hits"])


def test_yolo_discovery(tmp_path):
    _img(tmp_path / "images/x.jpg", size=(200, 100))
    (tmp_path / "labels").mkdir()
    (tmp_path / "labels/x.txt").write_text("0 0.5 0.5 0.2 0.4\n1 0.1 0.1 0.2 0.1 0.3 0.3\n")
    (tmp_path / "data.yaml").write_text("names: [scratch, dent]\n")
    sets, _ = discover_annotation_sets(tmp_path, index_images(tmp_path))
    assert sets[0].fmt == "yolo" and {a.category for a in sets[0].anns} == {"scratch", "dent"}
    assert sets[0].anns[0].bbox == pytest.approx([80, 30, 120, 70])


def test_empty_folder_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        inspect_dataset(tmp_path, "x", tmp_path / "o")


def test_hints():
    assert classify_category("front_bumper") == "part"
    assert classify_category("scratch") == "damage"
    assert classify_category("zzz") == "unknown"


def test_gitkeep_only_folder_is_treated_as_empty(tmp_path):
    (tmp_path / ".gitkeep").touch()
    with pytest.raises(FileNotFoundError):
        inspect_dataset(tmp_path, "x", tmp_path / "o")
