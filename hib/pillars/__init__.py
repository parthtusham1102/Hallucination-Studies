"""HIB Pillar base class and pillar registry."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hib.models import ChallengeMaterial, TestResult


class BasePillar(ABC):
    """Abstract base class for all HIB evaluation pillars.

    Each pillar subclass implements challenge generation (via the Auditor)
    and response evaluation (scoring a Technician's answer against ground truth).
    """

    name: str

    @abstractmethod
    def generate_challenge(self, manager, difficulty: str) -> "ChallengeMaterial":
        """Use the Auditor to produce challenge material + ground truth."""
        ...

    @abstractmethod
    def evaluate_response(
        self, manager, challenge: "ChallengeMaterial", response: str
    ) -> "TestResult":
        """Use the Auditor to audit a Technician response. Returns scored result."""
        ...
