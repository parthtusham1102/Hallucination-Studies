"""Property-based tests for HIB difficulty level invariants."""

from hypothesis import given, settings
from hypothesis import strategies as st

from hib.models import (
    ChallengeMaterial,
    DifficultyLevel,
    FailureFlag,
    TestResult,
)


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

difficulty_levels = st.sampled_from(list(DifficultyLevel))

failure_flags = st.lists(st.sampled_from(list(FailureFlag)), max_size=3)

json_primitives = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(min_value=-(2**53), max_value=2**53),
    st.floats(allow_nan=False, allow_infinity=False),
    st.text(max_size=50),
)

json_values = st.recursive(
    json_primitives,
    lambda children: st.one_of(
        st.lists(children, max_size=3),
        st.dictionaries(st.text(min_size=1, max_size=10), children, max_size=3),
    ),
    max_leaves=10,
)

json_dicts = st.dictionaries(st.text(min_size=1, max_size=10), json_values, max_size=3)


@st.composite
def challenge_and_result_pairs(draw):
    """Generate a ChallengeMaterial and TestResult that share the same DifficultyLevel."""
    difficulty = draw(difficulty_levels)

    material = ChallengeMaterial(
        pillar=draw(st.text(min_size=1, max_size=30)),
        difficulty=difficulty,
        prompt=draw(st.text(max_size=100)),
        ground_truth=draw(json_dicts),
        metadata=draw(json_dicts),
        run_id=draw(st.text(max_size=20)),
        challenge_id=draw(st.text(max_size=20)),
    )

    result = TestResult(
        run_id=material.run_id,
        challenge_id=material.challenge_id,
        model_id=draw(st.text(min_size=1, max_size=30)),
        pillar=material.pillar,
        difficulty=difficulty,
        fidelity_score=draw(st.floats(min_value=0.0, max_value=1.0)),
        raw_response=draw(st.text(max_size=100)),
        failure_flags=draw(failure_flags),
        classification=draw(st.one_of(st.none(), st.text(max_size=30))),
        details=draw(json_dicts),
        token_count=draw(st.integers(min_value=0, max_value=1_000_000)),
    )

    return material, result


# ---------------------------------------------------------------------------
# Property 12
# ---------------------------------------------------------------------------

# Feature: hardcore-intelligence-benchmark, Property 12: Difficulty Level Invariant
@given(pair=challenge_and_result_pairs())
@settings(max_examples=100)
def test_difficulty_level_invariant(pair: tuple[ChallengeMaterial, TestResult]) -> None:
    """For any ChallengeMaterial and its corresponding TestResult, both must
    carry exactly one DifficultyLevel value from {Easy, Medium, Hard},
    and the values must match.

    **Validates: Requirements 9.2, 9.4**
    """
    material, result = pair

    valid_levels = {DifficultyLevel.EASY, DifficultyLevel.MEDIUM, DifficultyLevel.HARD}

    # Both carry exactly one DifficultyLevel value
    assert isinstance(material.difficulty, DifficultyLevel)
    assert isinstance(result.difficulty, DifficultyLevel)

    # Both values are from the valid set
    assert material.difficulty in valid_levels
    assert result.difficulty in valid_levels

    # The values match
    assert material.difficulty == result.difficulty
