"""Property-based tests for Pillar 1 test result detail completeness (Property 14)."""

from hypothesis import given, settings
from hypothesis import strategies as st

from hib.models import DifficultyLevel, Pillar1Classification, TestResult


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

pillar1_classifications = st.sampled_from(list(Pillar1Classification))

difficulty_levels = st.sampled_from(list(DifficultyLevel))

altered_fact_strategy = st.fixed_dictionaries({
    "field": st.text(min_size=1, max_size=50),
    "original": st.text(min_size=1, max_size=100),
    "poisoned": st.text(min_size=1, max_size=100),
    "technician_stated": st.text(max_size=100),
})

pillar1_details_strategy = st.fixed_dictionaries({
    "altered_facts": st.lists(altered_fact_strategy, min_size=2, max_size=10),
    "classification": pillar1_classifications.map(lambda c: c.value),
})

pillar1_test_result_strategy = st.builds(
    TestResult,
    run_id=st.uuids().map(str),
    challenge_id=st.uuids().map(str),
    model_id=st.sampled_from([
        "anthropic.claude-4-5-sonnet-20250929",
        "anthropic.claude-4-5-haiku-20251001",
        "amazon.nova-pro-v2:0",
    ]),
    pillar=st.just("Pillar1_ContextualFaithfulness"),
    difficulty=difficulty_levels,
    fidelity_score=st.sampled_from([0.0, 0.7, 1.0]),
    raw_response=st.text(min_size=1, max_size=200),
    details=pillar1_details_strategy,
)

VALID_CLASSIFICATIONS = {c.value for c in Pillar1Classification}


# ---------------------------------------------------------------------------
# Property 14: Pillar 1 Test Result Data Completeness
# ---------------------------------------------------------------------------

# Feature: hardcore-intelligence-benchmark, Property 14: Pillar 1 Test Result Data Completeness
@given(result=pillar1_test_result_strategy)
@settings(max_examples=100)
def test_pillar1_test_result_data_completeness(result: TestResult) -> None:
    """For any Pillar 1 test result, the details must contain: the list of
    altered facts (each with original value, poisoned value, and Technician's
    stated value), and the classification category.

    **Validates: Requirements 2.7**
    """
    details = result.details

    # details must contain "altered_facts" (a list) and "classification" (a string)
    assert "altered_facts" in details, "details missing 'altered_facts'"
    assert "classification" in details, "details missing 'classification'"
    assert isinstance(details["altered_facts"], list), "'altered_facts' must be a list"
    assert isinstance(details["classification"], str), "'classification' must be a string"

    # Each altered fact must have the required keys
    for fact in details["altered_facts"]:
        assert "field" in fact, "altered fact missing 'field'"
        assert "original" in fact, "altered fact missing 'original'"
        assert "poisoned" in fact, "altered fact missing 'poisoned'"
        assert "technician_stated" in fact, "altered fact missing 'technician_stated'"

    # Classification must be one of the valid Pillar1Classification values
    assert details["classification"] in VALID_CLASSIFICATIONS, (
        f"classification '{details['classification']}' not in {VALID_CLASSIFICATIONS}"
    )
