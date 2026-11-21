"""Tests for the end-to-end image prediction pipeline (no model weights needed).

The detector is monkeypatched so the JSON contract and error paths are tested
without downloading or training anything.
"""
import json
import sys
from pathlib import Path

import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.detection.associate import associate_damage_to_part, containment
from src.inference import predict as predict_module
from src.inference.output_formatter import build_result


@pytest.fixture
def image(tmp_path):
    p = tmp_path / "car.jpg"
    Image.new("RGB", (200, 150), (90, 90, 90)).save(p)
    return p


def test_association():
    assert containment([10, 10, 20, 20], [0, 0, 100, 100]) == 1.0
    damages = [{"damage_type": "dent", "confidence": 0.9, "bbox": [10, 10, 20, 20], "part": None}]
    parts = [{"category": "Front-door", "confidence": 0.8, "bbox": [0, 0, 100, 100]}]
    out = associate_damage_to_part(damages, parts)
    assert out[0]["part"] == "Front-door"
    assert out[0]["part_overlap"] == 1.0


def test_analyze_image_with_fake_detector(monkeypatch, image):
    def fake(image_path, damage_weights, part_weights, conf, iou, device):
        return ([{"damage_type": "dent", "confidence": 0.77, "bbox": [1, 2, 30, 40],
                  "part": "Front-door", "severity": "unknown"}],
                ["fake detector"])

    monkeypatch.setattr(predict_module, "_detect_with_yolo", fake)
    result = predict_module.analyze_image(image)
    assert result["image"] == "car.jpg"
    assert result["n_detections"] == 1
    detection = result["detections"][0]
    assert set(detection) >= {"part", "damage_type", "severity", "confidence", "bbox"}
    assert detection["damage_type"] == "dent"
    assert detection["severity"] == "unknown"
    assert result["notes"]


def test_analyze_image_no_models_raises(monkeypatch, image):
    monkeypatch.setattr(predict_module, "_detect_with_yolo", lambda *a, **k: None)
    monkeypatch.setattr(predict_module, "_detect_with_cnn", lambda *a, **k: None)
    with pytest.raises(predict_module.ModelsUnavailableError):
        predict_module.analyze_image(image)


def test_analyze_image_missing_file():
    with pytest.raises(FileNotFoundError):
        predict_module.analyze_image("/definitely/not/here.jpg")


def test_cli_contract_is_json(monkeypatch, image, capsys):
    monkeypatch.setattr(predict_module, "_detect_with_yolo",
                        lambda *a, **k: ([{"damage_type": "scratch", "confidence": 0.6,
                                           "bbox": [1, 1, 5, 5]}], []))
    monkeypatch.setattr(sys, "argv", ["predict", str(image)])
    predict_module.main()
    out = json.loads(capsys.readouterr().out)
    assert out["image"] == "car.jpg"
    assert out["detections"][0]["damage_type"] == "scratch"
