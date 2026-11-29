"""Command-line demo of the additive multi-agent fusion layer.

Example::

    python demo/fusion_cli.py --claim-id C001 \\
      --description "Rear-ended at a red light, police report filed" \\
      --features '{"Month": "Jan", ...}' \\
      --image path/to/car.jpg --reported-damage dent,scratch

This is separate from Ikram's evidence dashboard (``python run_app.py``).
Only arguments actually supplied are used. Missing inputs are reported as
missing evidence rather than filled with invented values.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.integration.prediction_pipeline import ClaimInput, analyze_claim  # noqa: E402


def _load_features(value: str | None) -> dict:
    if not value:
        return {}
    path = Path(value)
    if path.exists() and path.is_file():
        return json.loads(path.read_text())
    return json.loads(value)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyse one claim with three agents")
    parser.add_argument("--claim-id", default=None)
    parser.add_argument("--description", default=None)
    parser.add_argument(
        "--features", default=None,
        help="JSON object of the 23 RF v2 features, or a path to a JSON file",
    )
    parser.add_argument(
        "--image", default=None,
        help="vehicle photo path (only supply when the claim-to-image link exists)",
    )
    parser.add_argument(
        "--reported-damage", default=None,
        help="comma-separated damage types stated in the claim",
    )
    args = parser.parse_args()

    claim = ClaimInput(
        claim_id=args.claim_id,
        description=args.description,
        tabular_features=_load_features(args.features),
        image_path=args.image,
        reported_damage_types=(
            [d.strip() for d in args.reported_damage.split(",") if d.strip()]
            if args.reported_damage else None
        ),
    )
    print(json.dumps(analyze_claim(claim), indent=2))


if __name__ == "__main__":
    main()
