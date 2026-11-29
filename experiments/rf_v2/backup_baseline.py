"""Create and verify the immutable baseline backup for the RF v2 experiment.

This script never overwrites an existing backup file. It only copies missing
files, verifies SHA-256 hashes, and writes a manifest describing the baseline.
"""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import platform
import shutil
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = PROJECT_ROOT / "models"
BACKUP_DIR = MODELS_DIR / "baseline"
ARTIFACT_NAMES = (
    "random_forest_model.pkl",
    "preprocessor.pkl",
    "threshold.pkl",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.generic):
        return jsonable(value.item())
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    return str(value)


def main() -> None:
    BACKUP_DIR.mkdir(parents=True, exist_ok=True)

    existing_manifest_path = PROJECT_ROOT / "config" / "artifact_hashes.json"
    existing_hashes = (
        json.loads(existing_manifest_path.read_text(encoding="utf-8"))
        if existing_manifest_path.exists()
        else {}
    )

    artifacts: dict[str, Any] = {}
    for name in ARTIFACT_NAMES:
        source = MODELS_DIR / name
        destination = BACKUP_DIR / name
        if not source.exists():
            raise FileNotFoundError(f"Missing baseline source artifact: {source}")

        if destination.exists():
            print(f"Existing backup found, not overwriting: {destination}")
        else:
            shutil.copy2(source, destination)
            print(f"Copied: {source.name}")

        source_hash = sha256(source)
        backup_hash = sha256(destination)
        match = source_hash == backup_hash
        artifacts[name] = {
            "source_path": str(source.relative_to(PROJECT_ROOT)),
            "backup_path": str(destination.relative_to(PROJECT_ROOT)),
            "source_sha256": source_hash,
            "backup_sha256": backup_hash,
            "hashes_match": match,
            "size_bytes": source.stat().st_size,
            "matches_existing_config_manifest": existing_hashes.get(
                str(source.relative_to(PROJECT_ROOT)).replace("\\", "/")
            )
            == source_hash,
        }
        if not match:
            raise RuntimeError(f"Hash mismatch for {name}; stopping.")

    model = joblib.load(MODELS_DIR / "random_forest_model.pkl")
    preprocessor = joblib.load(MODELS_DIR / "preprocessor.pkl")
    threshold = joblib.load(MODELS_DIR / "threshold.pkl")

    transformer_summary = []
    for transformer_name, transformer, columns in preprocessor.transformers:
        entry: dict[str, Any] = {
            "name": transformer_name,
            "type": type(transformer).__name__,
            "columns": list(columns),
        }
        if transformer_name == "num":
            imputer = transformer.named_steps["imputer"]
            entry["imputer_strategy"] = imputer.strategy
            entry["fitted_statistics_available"] = hasattr(imputer, "statistics_")
            entry["fitted_statistics"] = jsonable(getattr(imputer, "statistics_", None))
        if transformer_name == "cat":
            imputer = transformer.named_steps["imputer"]
            encoder = transformer.named_steps["encoder"]
            entry["imputer_strategy"] = imputer.strategy
            entry["encoder_params"] = jsonable(encoder.get_params())
            entry["fitted_categories_available"] = hasattr(encoder, "categories_")
            if hasattr(encoder, "categories_"):
                entry["fitted_categories"] = {
                    str(column): jsonable(categories)
                    for column, categories in zip(columns, encoder.categories_)
                }
        transformer_summary.append(entry)

    manifest = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Immutable baseline backup for RF v2 experiment; never overwrite.",
        "project_root": str(PROJECT_ROOT),
        "artifacts": artifacts,
        "baseline_configuration": {
            "model_class": type(model).__name__,
            "model_params": jsonable(model.get_params()),
            "model_n_features_in_": int(model.n_features_in_),
            "model_classes_": jsonable(model.classes_),
            "threshold": float(threshold),
            "threshold_type": type(threshold).__name__,
            "preprocessor_class": type(preprocessor).__name__,
            "preprocessor_params": {
                "remainder": preprocessor.remainder,
                "sparse_threshold": preprocessor.sparse_threshold,
                "verbose_feature_names_out": preprocessor.verbose_feature_names_out,
            },
            "raw_feature_names": list(preprocessor.feature_names_in_),
            "raw_feature_count": len(preprocessor.feature_names_in_),
            "transformer_summary": transformer_summary,
        },
        "environment": {
            "python_executable": sys.executable,
            "python_version": platform.python_version(),
            "sklearn": importlib.metadata.version("scikit-learn"),
            "pandas": importlib.metadata.version("pandas"),
            "numpy": importlib.metadata.version("numpy"),
            "scipy": importlib.metadata.version("scipy"),
            "joblib": importlib.metadata.version("joblib"),
        },
    }

    manifest_path = BACKUP_DIR / "baseline_manifest.json"
    if manifest_path.exists():
        print(f"Manifest already exists, not overwriting: {manifest_path}")
    else:
        manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
        print(f"Wrote: {manifest_path.relative_to(PROJECT_ROOT)}")

    print("\nVerification summary:")
    for name, info in artifacts.items():
        print(
            f"  {name}: source={info['source_sha256'][:16]}... "
            f"backup={info['backup_sha256'][:16]}... match={info['hashes_match']} "
            f"config_match={info['matches_existing_config_manifest']}"
        )
    print(f"Baseline threshold: {float(threshold)}")
    print(f"Baseline raw feature count: {len(preprocessor.feature_names_in_)}")


if __name__ == "__main__":
    main()
