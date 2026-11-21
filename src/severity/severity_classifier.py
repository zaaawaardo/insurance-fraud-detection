"""Severity classifier placeholder with an explicit "unavailable" contract.

No severity-labelled data exists, so this module never guesses.  ``predict``
returns ``"unknown"`` (the value required by the JSON contract) and
``train`` raises ``SeverityUnavailableError`` with the reason.
"""
from __future__ import annotations

from pathlib import Path

from src.severity.severity_labels import SEVERITY_LEVELS, UNKNOWN, SeverityUnavailableError


class SeverityClassifier:
    """A severity model can only be used after a reviewed labelled subset exists."""

    def __init__(self, checkpoint: Path | None = None):
        self.checkpoint = Path(checkpoint) if checkpoint else None

    def is_available(self) -> bool:
        return bool(self.checkpoint and self.checkpoint.exists())

    def predict(self, image_path: Path | str, bbox: list[float] | None = None) -> str:
        """Always ``"unknown"`` until verified labels + a trained model exist."""
        return UNKNOWN

    def train(self, labels_csv: Path, **kwargs):
        raise SeverityUnavailableError(
            "Severity training is blocked: no severity labels exist in CarDD or the Car Parts/"
            "Car Damages dataset. Create a human-labelled CSV first "
            "(src/severity/severity_labels.py defines the protocol).")
