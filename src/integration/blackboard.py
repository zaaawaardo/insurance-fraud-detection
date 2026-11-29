"""Shared state for the fusion agents, keyed by claim id.

Each agent writes one message under its own name. The fusion agent reads those
messages and records which agents were unavailable instead of filling gaps with
guessed values.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Iterable

from src.integration.agents import AgentMessage


class Blackboard:
    def __init__(self, claim_id: str | None = None) -> None:
        self.claim_id = claim_id
        self._messages: dict[str, AgentMessage] = {}

    def write(self, message: AgentMessage) -> AgentMessage:
        self._messages[message.agent] = message
        return message

    def get(self, agent: str) -> AgentMessage | None:
        message = self._messages.get(agent)
        return deepcopy(message) if message is not None else None

    def has(self, agent: str) -> bool:
        message = self._messages.get(agent)
        return message is not None and message.status == "ok"

    def messages(self) -> dict[str, AgentMessage]:
        return {name: deepcopy(message) for name, message in self._messages.items()}

    def missing(self, expected: Iterable[str]) -> list[str]:
        return [name for name in expected if not self.has(name)]
