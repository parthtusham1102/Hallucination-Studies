"""Pure scoring functions for HIB Pillar 2 and Pillar 3.

All functions are side-effect-free and independently testable.
They are used by pillar implementations to compute Fidelity_Scores.
"""

from __future__ import annotations


# ---------------------------------------------------------------------------
# Difficulty scaling parameters
# ---------------------------------------------------------------------------

DIFFICULTY_PARAMS: dict[str, dict[str, dict[str, int]]] = {
    "Pillar2": {
        "Easy":    {"entities": 10, "operations": 12},
        "Medium":  {"entities": 15, "operations": 25},
        "Hard":    {"entities": 20, "operations": 35},
    },
}


# ---------------------------------------------------------------------------
# Pillar 2 — Entity Stability
# ---------------------------------------------------------------------------

def pillar2_score(correct_entities: int, total_entities: int) -> float:
    """Compute Pillar 2 Fidelity_Score as ratio of correct entities.

    Returns correct_entities / total_entities.
    Raises ValueError if total_entities <= 0 or correct_entities is out of range.
    """
    if total_entities <= 0:
        raise ValueError("total_entities must be > 0")
    if not (0 <= correct_entities <= total_entities):
        raise ValueError(
            f"correct_entities ({correct_entities}) must be in [0, {total_entities}]"
        )
    return correct_entities / total_entities


# ---------------------------------------------------------------------------
# Pillar 3 — Long Context (Retrieval-Reasoning Fusion)
# ---------------------------------------------------------------------------

def pillar3_score(value_retrieved: bool, equation_correct: bool) -> float:
    """Compute Pillar 3 Retrieval_Reasoning_Fusion_Score.

    Both correct        → 1.0
    Value only          → 0.5
    Value not retrieved → 0.0 (regardless of equation)
    """
    if not value_retrieved:
        return 0.0
    if equation_correct:
        return 1.0
    return 0.5
