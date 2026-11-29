"""End-to-end claim analysis: three model agents plus rule-based fusion.

Usage::

    from src.integration.prediction_pipeline import ClaimInput, analyze_claim

    decision = analyze_claim(ClaimInput(
        claim_id="C001",
        description="Rear-ended at a red light, police report filed",
        tabular_features={...},          # the 23 frozen RF v2 contract features
        image_path="path/to/car.jpg",    # only if a claim-to-image link exists
        reported_damage_types=["dent"],  # optional, enables the consistency check
    ))

The image datasets contain no ClaimID/PolicyID, so ``image_path`` must be
supplied by the caller. If it is absent, the image agent reports ``unavailable``
and fusion records the missing evidence; no image result is invented.

This module is additive: it does not change Ikram's top-level ``integration/``
evidence dashboard.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from src.integration.agents import ImageAgent, TabularAgent, TextAgent
from src.integration.blackboard import Blackboard
from src.integration.feature_fusion import FusionAgent


@dataclass
class ClaimInput:
    claim_id: str | None = None
    description: str | None = None
    tabular_features: dict[str, Any] | None = None
    image_path: str | Path | None = None
    reported_damage_types: list[str] | None = None


def analyze_claim(claim: ClaimInput) -> dict:
    """Run every agent once, then fuse their messages into a decision."""
    board = Blackboard(claim.claim_id)
    # Resolve names at call time so tests and future plugins can replace an agent.
    for agent_cls in (ImageAgent, TextAgent, TabularAgent):
        board.write(agent_cls().run(claim))
    return FusionAgent().decide(board, claim_id=claim.claim_id)
