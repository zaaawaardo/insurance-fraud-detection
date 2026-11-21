"""Central configuration for the vehicle image module.

Every image-module script imports paths from here so nothing is hard-coded.
Other team members may add their own sections; the image-specific values live
under clearly marked headings.

The datasets are NOT shipped with the repository.  This module resolves their
location from the layouts that are actually present on disk and falls back to
the conventional paths documented in ``data/README.md``.
"""
from __future__ import annotations

from pathlib import Path

# --- Repository paths -------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DIR = DATA_DIR / "raw"
RAW_VEHICLE_IMAGES = RAW_DIR / "vehicle_images"

PROCESSED_DIR = DATA_DIR / "processed"
PROCESSED_IMAGES = PROCESSED_DIR / "images"
SPLITS_DIR = DATA_DIR / "splits"

MODELS_DIR = PROJECT_ROOT / "models"
MODELS_CNN = MODELS_DIR / "cnn"
MODELS_DAMAGE = MODELS_DIR / "damage_detection"
MODELS_PART = MODELS_DIR / "part_detection"
MODELS_SEVERITY = MODELS_DIR / "severity"

REPORTS_DIR = PROJECT_ROOT / "reports"
RESULTS_DIR = REPORTS_DIR / "results"
METRICS_DIR = RESULTS_DIR / "metrics"
PREDICTIONS_DIR = RESULTS_DIR / "predictions"
FIGURES_DIR = REPORTS_DIR / "figures"
FIGURES_CNN = FIGURES_DIR / "cnn"

# --- Reproducibility ---------------------------------------------------------
RANDOM_SEED = 42
SPLIT_RATIOS = (0.70, 0.15, 0.15)  # train / val / test

# --- Files -------------------------------------------------------------------
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}

# Auxiliary mask folders shipped with the Car Parts/Damages dataset; excluded
# from "image on disk" counts because they are not photographs.
MASK_DIR_NAMES = {"masks", "masks_human", "masks_machine"}

# --- Dataset discovery -------------------------------------------------------
# Candidates are tried in order.  The first existing directory wins, so the
# same code works whether the user keeps the original download folders or the
# conventional data/raw/<dataset> layout.
CARDD_CANDIDATES = [
    RAW_VEHICLE_IMAGES / "CarDD_release" / "CarDD_COCO",
    RAW_VEHICLE_IMAGES / "CarDD",
    RAW_DIR / "cardd",
]
CAR_PARTS_CANDIDATES = [
    RAW_VEHICLE_IMAGES / "Car parts and car damages dataset",
    RAW_DIR / "car_parts_and_damages",
    RAW_VEHICLE_IMAGES / "car_parts_and_damages",
]


def _first_existing(candidates: list[Path]) -> Path:
    for p in candidates:
        if p.exists():
            return p
    return candidates[0]


RAW_CARDD = _first_existing(CARDD_CANDIDATES)
RAW_CAR_PARTS = _first_existing(CAR_PARTS_CANDIDATES)

DATASET_ROOTS = {
    "cardd": RAW_CARDD,
    "car_parts_and_damages": RAW_CAR_PARTS,
}


def resolve_dataset_root(name: str) -> Path:
    """Return the on-disk root for a dataset id, with a helpful error if missing."""
    try:
        root = DATASET_ROOTS[name]
    except KeyError as exc:
        raise KeyError(f"Unknown dataset '{name}'. Known: {sorted(DATASET_ROOTS)}") from exc
    if not root.exists():
        raise FileNotFoundError(
            f"Dataset '{name}' not found. Expected one of:\n"
            + "\n".join(f"  - {p}" for p in (CARDD_CANDIDATES if name == "cardd" else CAR_PARTS_CANDIDATES))
            + "\nDownload instructions: data/README.md"
        )
    return root


# --- Documented dataset claims (to COMPARE against measurements, never trusted) ---
DOCUMENTED_CLAIMS = {
    "cardd": {
        "source": "https://cardd-ustc.github.io/",
        "images_approx": 4000,
        "instances_min": 9000,
        "n_damage_classes": 6,
    },
    "car_parts_and_damages": {
        "source": "https://humansintheloop.org/resources/datasets/car-parts-and-car-damages-dataset/",
        "part_images": 998,
        "damage_images": 814,
        "polygons_total": 24851,
        "n_part_classes": 21,
        "n_damage_classes": 8,
    },
}

# --- Heuristic name hints (ONLY used to *suggest* whether a class is a part or a damage).
# The inspection report prints every decision so a human can confirm it.
# If a hint is wrong, fix it with CATEGORY_KIND_OVERRIDES (exact lowercase class name -> kind).
PART_NAME_HINTS = [
    "bumper", "door", "hood", "bonnet", "trunk", "boot", "headlight", "head_light", "head light",
    "taillight", "tail_light", "tail light", "windshield", "windscreen", "mirror", "fender",
    "grille", "grill", "wheel", "tire", "tyre", "roof", "quarter", "rocker", "pillar", "license",
    "plate", "wiper", "window", "glass", "panel", "lamp", "light", "body",
]
DAMAGE_NAME_HINTS = [
    "dent", "scratch", "crack", "broken", "shatter", "paint", "chip", "missing", "corrosion",
    "rust", "flat", "damage", "tear", "deform", "flaking", "lamp broken", "glass shatter", "tire flat",
]
SEVERITY_NAME_HINTS = ["severity", "severe", "moderate", "minor", "mild", "slight", "major", "grade", "level"]
CATEGORY_KIND_OVERRIDES: dict[str, str] = {}  # e.g. {"lamp broken": "damage"}

# --- Canonical class lists (verified from the real annotation files) ----------
# CarDD damage classes (COCO category ids 1..6).
CARDD_CLASSES = ["dent", "scratch", "crack", "glass shatter", "lamp broken", "tire flat"]

# The "Car parts dataset" folder actually contains damage annotations; the
# "Car damages dataset" folder contains part annotations (verified 2026-11-13).
CAR_PARTS_DAMAGE_CLASSES = [
    "Missing part", "Broken part", "Scratch", "Cracked", "Dent", "Flaking", "Paint chip", "Corrosion",
]
CAR_PARTS_PART_CLASSES = [
    "Quarter-panel", "Front-wheel", "Back-window", "Trunk", "Front-door", "Rocker-panel", "Grille",
    "Windshield", "Front-window", "Back-door", "Headlight", "Back-wheel", "Back-windshield", "Hood",
    "Fender", "Tail-light", "License-plate", "Front-bumper", "Back-bumper", "Mirror", "Roof",
]

# --- Model checkpoints -------------------------------------------------------
CNN_CHECKPOINT = MODELS_CNN / "cardd_cnn.pt"
DAMAGE_CHECKPOINT = MODELS_DAMAGE / "yolo11n_cardd.pt"
PART_CHECKPOINT = MODELS_PART / "yolo11n_parts.pt"

# --- Inference defaults ------------------------------------------------------
DEFAULT_CONFIDENCE = 0.25
DEFAULT_IOU = 0.45
