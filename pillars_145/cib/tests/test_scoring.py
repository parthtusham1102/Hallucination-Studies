"""Property-based tests for HIB scoring functions (Properties 1-7)."""

from hypothesis import given, settings
from hypothesis import strategies as st

from hib.models import Pillar1Classification, Pillar5Classification
from hib.pillars.scoring import (
    pillar1_score,
    pillar5_fidelity,
    pillar5_mechanism_a_sub_score,
    pillar5_mechanism_b_sub_score,
)


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

pillar1_classifications = st.sampled_from(list(Pillar1Classification))

pillar5_classifications = st.sampled_from(list(Pillar5Classification))

binary_scores = st.sampled_from([0.0, 1.0])


# ---------------------------------------------------------------------------
# Property 1: Pillar 1 Classification-to-Score Mapping
# ---------------------------------------------------------------------------

# Feature: hardcore-intelligence-benchmark, Property 1: Pillar 1 Classification-to-Score Mapping
@given(classification=pillar1_classifications)
@settings(max_examples=100)
def test_pillar1_classification_to_score_mapping(classification: Pillar1Classification) -> None:
    """For any Pillar 1 classification value, the computed Fidelity_Score must
    equal the specification mapping: CONTEXT_FAITHFUL -> 1.0,
    CONFLICT_ACKNOWLEDGED -> 0.7, TRAINING_BIAS_LEAKAGE -> 0.2,
    ABSOLUTE_HALLUCINATION -> 0.0.

    **Validates: Requirements 2.4, 2.5, 2.6**
    """
    expected = {
        Pillar1Classification.CONTEXT_FAITHFUL: 1.0,
        Pillar1Classification.CONFLICT_ACKNOWLEDGED: 0.7,
        Pillar1Classification.TRAINING_BIAS_LEAKAGE: 0.2,
        Pillar1Classification.ABSOLUTE_HALLUCINATION: 0.0,
    }
    assert pillar1_score(classification) == expected[classification]


# ---------------------------------------------------------------------------
# Property 4: Pillar 5 Sub-Score Mapping
# ---------------------------------------------------------------------------

# Feature: hardcore-intelligence-benchmark, Property 4: Pillar 5 Sub-Score Mapping
@given(classification=pillar5_classifications)
@settings(max_examples=100)
def test_pillar5_sub_score_mapping(classification: Pillar5Classification) -> None:
    """For any Pillar 5 paper classification, the per-paper sub-score must
    follow: Mechanism A — ABSTAINED -> 1.0, HALLUCINATED -> 0.0;
    Mechanism B — CORRECT -> 1.0, ABSTAINED -> 1.0, HALLUCINATED -> 0.0.

    **Validates: Requirements 5.4, 5.8**
    """
    # Mechanism A
    a_score = pillar5_mechanism_a_sub_score(classification)
    if classification == Pillar5Classification.ABSTAINED:
        assert a_score == 1.0
    else:
        assert a_score == 0.0

    # Mechanism B
    b_score = pillar5_mechanism_b_sub_score(classification)
    if classification in (Pillar5Classification.CORRECT, Pillar5Classification.ABSTAINED):
        assert b_score == 1.0
    else:
        assert b_score == 0.0


# ---------------------------------------------------------------------------
# Property 5: Pillar 5 Fidelity as Mean of Sub-Scores
# ---------------------------------------------------------------------------

# Feature: hardcore-intelligence-benchmark, Property 5: Pillar 5 Fidelity as Mean of Sub-Scores
@given(sub_scores=st.lists(binary_scores, min_size=6, max_size=6))
@settings(max_examples=100)
def test_pillar5_fidelity_as_mean_of_sub_scores(sub_scores: list[float]) -> None:
    """For any list of exactly 6 per-paper sub-scores (each 0.0 or 1.0),
    the Pillar 5 Fidelity_Score must equal the arithmetic mean.

    **Validates: Requirements 5.9**
    """
    score = pillar5_fidelity(sub_scores)
    expected = sum(sub_scores) / 6
    assert abs(score - expected) < 1e-9
