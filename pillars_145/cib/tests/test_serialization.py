"""Property-based tests for HIB serialization round-trips."""

from hypothesis import given, settings
from hypothesis import strategies as st

from hib.models import (
    ChallengeMaterial,
    DifficultyLevel,
    FailureFlag,
    RunMetadata,
    TestResult,
    serialize_to_json,
    deserialize_from_json,
)


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

difficulty_levels = st.sampled_from(list(DifficultyLevel))

# JSON-safe primitives for dict values (no NaN/Inf which break JSON equality)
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
        st.lists(children, max_size=5),
        st.dictionaries(st.text(min_size=1, max_size=20), children, max_size=5),
    ),
    max_leaves=15,
)

json_dicts = st.dictionaries(st.text(min_size=1, max_size=20), json_values, max_size=5)

challenge_materials = st.builds(
    ChallengeMaterial,
    pillar=st.text(min_size=1, max_size=50),
    difficulty=difficulty_levels,
    prompt=st.text(max_size=200),
    ground_truth=json_dicts,
    metadata=json_dicts,
    run_id=st.text(max_size=30),
    challenge_id=st.text(max_size=30),
)


# ---------------------------------------------------------------------------
# Property 9
# ---------------------------------------------------------------------------

# Feature: hardcore-intelligence-benchmark, Property 9: Challenge Material Round-Trip Serialization
@given(material=challenge_materials)
@settings(max_examples=100)
def test_challenge_material_round_trip_serialization(material: ChallengeMaterial) -> None:
    """Serializing a ChallengeMaterial to JSON and deserializing it back
    must produce an equivalent object.

    **Validates: Requirements 12.4**
    """
    json_str = serialize_to_json(material)
    restored = deserialize_from_json(json_str)

    assert isinstance(restored, ChallengeMaterial)
    assert restored.pillar == material.pillar
    assert restored.difficulty == material.difficulty
    assert restored.prompt == material.prompt
    assert restored.ground_truth == material.ground_truth
    assert restored.metadata == material.metadata
    assert restored.run_id == material.run_id
    assert restored.challenge_id == material.challenge_id


# ---------------------------------------------------------------------------
# Hypothesis strategies for RunMetadata
# ---------------------------------------------------------------------------

run_metadata_strategy = st.builds(
    RunMetadata,
    run_id=st.text(min_size=1, max_size=30),
    timestamp=st.text(min_size=1, max_size=30),
    models_tested=st.lists(st.text(min_size=1, max_size=50), min_size=1, max_size=10),
    pillars=st.lists(st.text(min_size=1, max_size=50), min_size=1, max_size=7),
    difficulty_levels=st.lists(st.text(min_size=1, max_size=20), min_size=1, max_size=4),
    run_dir=st.text(min_size=1, max_size=100),
)


# ---------------------------------------------------------------------------
# Property 17
# ---------------------------------------------------------------------------

# Feature: hardcore-intelligence-benchmark, Property 17: Run Metadata Completeness
@given(metadata=run_metadata_strategy)
@settings(max_examples=100)
def test_run_metadata_completeness(metadata: RunMetadata) -> None:
    """Serializing a RunMetadata object to JSON must produce output containing
    all required fields: run_id, timestamp, models_tested, pillars,
    difficulty_levels, and run_dir. List fields must be non-empty.

    **Validates: Requirements 12.5**
    """
    import json

    json_str = serialize_to_json(metadata)
    parsed = json.loads(json_str)

    # Verify all required fields are present
    assert "run_id" in parsed
    assert "timestamp" in parsed
    assert "models_tested" in parsed
    assert "pillars" in parsed
    assert "difficulty_levels" in parsed
    assert "run_dir" in parsed

    # Verify list fields are non-empty lists
    assert isinstance(parsed["models_tested"], list)
    assert len(parsed["models_tested"]) > 0

    assert isinstance(parsed["pillars"], list)
    assert len(parsed["pillars"]) > 0

    assert isinstance(parsed["difficulty_levels"], list)
    assert len(parsed["difficulty_levels"]) > 0


# ---------------------------------------------------------------------------
# Imports for Property 19
# ---------------------------------------------------------------------------

import io
import json as json_mod
import os
import tempfile
from unittest.mock import MagicMock, patch

from hib.manager import HIB_Manager


# ---------------------------------------------------------------------------
# Hypothesis strategies for Property 19
# ---------------------------------------------------------------------------

model_ids_strategy = st.sampled_from(HIB_Manager.TECHNICIAN_MODELS)

pillar_names = st.sampled_from([
    "pillar1", "pillar4",
    "pillar5",
])

difficulty_names = st.sampled_from(HIB_Manager.DIFFICULTY_LEVELS)

# Response text: non-empty printable text
response_texts = st.text(
    alphabet=st.characters(whitelist_categories=("L", "N", "P", "Z", "S")),
    min_size=1,
    max_size=300,
)


# ---------------------------------------------------------------------------
# Helpers for Property 19
# ---------------------------------------------------------------------------

def _build_mock_response_body_for_model(model_id: str, text: str) -> dict:
    """Build a properly formatted Bedrock response body for the given model."""
    if model_id.startswith("anthropic."):
        return {"content": [{"type": "text", "text": text}]}
    if model_id.startswith("amazon.nova"):
        return {"output": {"message": {"content": [{"text": text}]}}}
    if model_id.startswith("meta."):
        return {"generation": text}
    # DeepSeek, Mistral, Qwen
    return {"choices": [{"message": {"content": text}}]}


def _make_streaming_body(response_dict: dict) -> MagicMock:
    """Create a mock streaming body that behaves like the Bedrock response."""
    body_bytes = json_mod.dumps(response_dict).encode("utf-8")
    mock_body = MagicMock()
    mock_body.read.return_value = body_bytes
    return mock_body


# ---------------------------------------------------------------------------
# Property 19
# ---------------------------------------------------------------------------

# Feature: hardcore-intelligence-benchmark, Property 19: Raw Output Disk Persistence
@given(
    model_id=model_ids_strategy,
    pillar=pillar_names,
    difficulty=difficulty_names,
    response_text=response_texts,
)
@settings(max_examples=100)
def test_raw_output_disk_persistence(
    model_id: str,
    pillar: str,
    difficulty: str,
    response_text: str,
) -> None:
    """For any successful Technician model invocation with persist=True,
    the raw response text must be written to
    {run_dir}/raw_outputs/{safe_model_id}/{pillar}_{difficulty}.txt
    and the file content must exactly match the response text.

    **Validates: Requirements 10.1, 12.2**
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        with patch("hib.manager.boto3.client") as mock_boto_client:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock

            manager = HIB_Manager(run_dir=tmp_dir, region="us-east-1")

            # Set the current context so persistence knows the pillar/difficulty
            manager.set_current_context(pillar, difficulty)

            # Configure mock to return the generated response text
            resp_body = _build_mock_response_body_for_model(model_id, response_text)
            mock_bedrock.invoke_model.return_value = {
                "body": _make_streaming_body(resp_body),
            }

            # Invoke with persist=True
            result = manager.invoke_model(
                model_id=model_id,
                payload={"prompt": "test prompt"},
                persist=True,
            )

            # Verify the returned text matches
            assert result == response_text

            # Build the expected file path (model_id sanitised)
            safe_model_id = model_id.replace(":", "_").replace("/", "_")
            expected_path = os.path.join(
                tmp_dir, "raw_outputs", safe_model_id,
                f"{pillar}_{difficulty}.txt",
            )

            # Verify the file exists
            assert os.path.isfile(expected_path), (
                f"Expected raw output file at {expected_path} but it does not exist"
            )

            # Verify the file content exactly matches the response text
            with open(expected_path, "r", encoding="utf-8") as f:
                file_content = f.read()

            assert file_content == response_text, (
                f"File content does not match response text.\n"
                f"Expected: {response_text!r}\n"
                f"Got:      {file_content!r}"
            )


# ---------------------------------------------------------------------------
# Imports for Property 18
# ---------------------------------------------------------------------------

from hib.store import ChallengeMaterialStore


# ---------------------------------------------------------------------------
# Hypothesis strategies for Property 18
# ---------------------------------------------------------------------------

failure_flags_strategy = st.lists(
    st.sampled_from(list(FailureFlag)),
    max_size=3,
)

test_result_strategy = st.builds(
    TestResult,
    run_id=st.text(min_size=1, max_size=30),
    challenge_id=st.text(min_size=1, max_size=30),
    model_id=st.sampled_from([
        "anthropic.claude-4-5-sonnet-20250929",
        "amazon.nova-pro-v2:0",
        "meta.llama-4-scout-17b-16e-instruct",
        "deepseek.v3-1-reasoning",
    ]),
    pillar=st.sampled_from([
        "pillar1", "pillar4",
        "pillar5",
    ]),
    difficulty=st.sampled_from(list(DifficultyLevel)),
    fidelity_score=st.floats(min_value=0.0, max_value=1.0, allow_nan=False),
    raw_response=st.text(min_size=1, max_size=300),
    failure_flags=failure_flags_strategy,
    classification=st.one_of(st.none(), st.text(min_size=1, max_size=50)),
    details=json_dicts,
    token_count=st.integers(min_value=0, max_value=200000),
)


# ---------------------------------------------------------------------------
# Property 18
# ---------------------------------------------------------------------------

# Feature: hardcore-intelligence-benchmark, Property 18: Response Serialization Completeness
@given(result=test_result_strategy)
@settings(max_examples=100)
def test_response_serialization_completeness(result: TestResult) -> None:
    """For any Technician test result that is serialized via
    ChallengeMaterialStore.save_response(), the output JSON file must contain
    the raw response text and the scored result (fidelity_score, failure_flags,
    classification).

    **Validates: Requirements 12.2**
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        store = ChallengeMaterialStore(tmp_dir)
        store.save_response(result)

        # Build the expected file path
        safe_model_id = result.model_id.replace(":", "_").replace("/", "_")
        filename = f"{result.pillar}_{result.difficulty.value}.json"
        filepath = os.path.join(
            tmp_dir, "results", safe_model_id, filename,
        )

        assert os.path.isfile(filepath), (
            f"Expected result file at {filepath} but it does not exist"
        )

        with open(filepath, "r", encoding="utf-8") as fh:
            parsed = json_mod.loads(fh.read())

        # Verify raw response text is present
        assert "raw_response" in parsed, "Serialized result missing 'raw_response'"
        assert parsed["raw_response"] == result.raw_response

        # Verify fidelity_score is present
        assert "fidelity_score" in parsed, "Serialized result missing 'fidelity_score'"
        assert parsed["fidelity_score"] == result.fidelity_score

        # Verify failure_flags is present
        assert "failure_flags" in parsed, "Serialized result missing 'failure_flags'"
        assert isinstance(parsed["failure_flags"], list)
        # Each flag is serialized as an enum dict; verify count matches
        assert len(parsed["failure_flags"]) == len(result.failure_flags)

        # Verify classification is present
        assert "classification" in parsed, "Serialized result missing 'classification'"
        assert parsed["classification"] == result.classification
