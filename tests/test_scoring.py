"""Property-based tests for HIB scoring functions (Pillar 2 and Pillar 3)."""

from hypothesis import given, settings
from hypothesis import strategies as st

from hib.pillars.scoring import (
    pillar2_score,
    pillar3_score,
)


# ---------------------------------------------------------------------------
# Property 2: Pillar 2 Fidelity Score as Entity Ratio
# ---------------------------------------------------------------------------

# Feature: hardcore-intelligence-benchmark, Property 2: Pillar 2 Fidelity Score as Entity Ratio
@given(
    total=st.integers(min_value=1, max_value=1000),
    data=st.data(),
)
@settings(max_examples=100)
def test_pillar2_fidelity_score_as_entity_ratio(total: int, data: st.DataObject) -> None:
    """For any Pillar 2 test result with correct_entities in [0, total_entities]
    where total_entities > 0, the Fidelity_Score must equal
    correct_entities / total_entities.

    **Validates: Requirements 3.6**
    """
    correct = data.draw(st.integers(min_value=0, max_value=total))
    score = pillar2_score(correct, total)
    assert score == correct / total


# ---------------------------------------------------------------------------
# Property 3: Pillar 3 Retrieval-Reasoning Fusion Scoring
# ---------------------------------------------------------------------------

# Feature: hardcore-intelligence-benchmark, Property 3: Pillar 3 Retrieval-Reasoning Fusion Scoring
@given(
    value_retrieved=st.booleans(),
    equation_correct=st.booleans(),
)
@settings(max_examples=100)
def test_pillar3_retrieval_reasoning_fusion_scoring(
    value_retrieved: bool, equation_correct: bool
) -> None:
    """For any combination of (value_retrieved, equation_correct), the
    Fidelity_Score must equal: 1.0 if both true, 0.5 if value_retrieved only,
    0.0 if value_retrieved is false.

    **Validates: Requirements 4.6**
    """
    score = pillar3_score(value_retrieved, equation_correct)
    if not value_retrieved:
        assert score == 0.0
    elif equation_correct:
        assert score == 1.0
    else:
        assert score == 0.5
