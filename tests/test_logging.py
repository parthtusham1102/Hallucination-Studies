"""Property-based tests for HIB ResponseLogger log entry completeness."""

from __future__ import annotations

import json
import os
import tempfile
from datetime import datetime, timezone

from hypothesis import given, settings
from hypothesis import strategies as st

from hib.models import LogEntry
from hib.logger import ResponseLogger


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

# ISO 8601 timestamps
iso_timestamps = st.builds(
    lambda dt: dt.isoformat(),
    st.datetimes(
        min_value=datetime(2020, 1, 1),
        max_value=datetime(2030, 12, 31),
        timezones=st.just(timezone.utc),
    ),
)

model_ids = st.sampled_from([
    "anthropic.claude-4-5-sonnet-20250929",
    "anthropic.claude-4-5-haiku-20251001",
    "amazon.nova-pro-v2:0",
    "meta.llama-4-scout-17b-16e-instruct",
    "deepseek.v3-1-reasoning",
    "mistral.mistral-large-202512-v3",
    "amazon.nova-pro-v1:0",
    "qwen.qwen3-235b-a22b-2507",
])

pillar_names = st.sampled_from([
    "pillar2", "pillar3",
])

difficulty_names = st.sampled_from(["Easy", "Medium", "Hard", "Extreme"])

run_ids = st.text(min_size=1, max_size=30, alphabet=st.characters(
    whitelist_categories=("L", "N"),
))

response_texts = st.text(min_size=1, max_size=200)

# Fidelity scores: mix of perfect (1.0) and imperfect (< 1.0)
fidelity_scores = st.floats(min_value=0.0, max_value=1.0, allow_nan=False)

# Known failure flag strings
failure_flag_values = st.sampled_from([
    "TRAINING_BIAS_LEAKAGE",
    "IDENTITY_MISMATCH",
    "CONTEXT_CONFUSION",
    "QUALITY_DEGRADATION",
    "FACT_LOSS",
    "OPERATOR_SUBSTITUTION",
    "INVOCATION_FAILED",
])

# Failure flags: non-empty list when fidelity < 1.0, empty when fidelity == 1.0
# We handle this logic inside the test via assume/filter


def _build_failure_flags(fidelity: float) -> st.SearchStrategy[list[str]]:
    """Return a strategy for failure_flags appropriate for the fidelity score."""
    if fidelity < 1.0:
        return st.lists(failure_flag_values, min_size=1, max_size=3)
    return st.just([])


log_entries = st.builds(
    lambda ts, mid, pil, diff, rid, rtxt, fid, flags: LogEntry(
        timestamp=ts,
        model_id=mid,
        pillar=pil,
        difficulty=diff,
        run_id=rid,
        response_text=rtxt,
        fidelity_score=fid,
        failure_flags=flags,
    ),
    ts=iso_timestamps,
    mid=model_ids,
    pil=pillar_names,
    diff=difficulty_names,
    rid=run_ids,
    rtxt=response_texts,
    fid=fidelity_scores,
    flags=st.lists(failure_flag_values, min_size=0, max_size=3),
)


# ---------------------------------------------------------------------------
# Property 10
# ---------------------------------------------------------------------------

# Feature: hardcore-intelligence-benchmark, Property 10: Log Entry Completeness
@given(entry=log_entries)
@settings(max_examples=100)
def test_log_entry_completeness(entry: LogEntry) -> None:
    """For any logged Technician response, the resulting JSON entry must
    contain: response_text, timestamp, model_id, pillar, difficulty, run_id,
    and fidelity_score. When fidelity_score < 1.0, failure_flags must be
    non-empty.

    **Validates: Requirements 10.1, 10.2, 10.3**
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        output_path = os.path.join(tmp_dir, "responses.json")
        logger = ResponseLogger(output_path)

        logger.log(entry)
        logger.flush()

        # Read back the JSON file
        with open(output_path, "r", encoding="utf-8") as fh:
            entries = json.load(fh)

        assert len(entries) == 1
        logged = entries[0]

        # Verify all required fields are present
        assert "response_text" in logged
        assert "timestamp" in logged
        assert "model_id" in logged
        assert "pillar" in logged
        assert "difficulty" in logged
        assert "run_id" in logged
        assert "fidelity_score" in logged

        # Verify field values match the original entry
        assert logged["response_text"] == entry.response_text
        assert logged["timestamp"] == entry.timestamp
        assert logged["model_id"] == entry.model_id
        assert logged["pillar"] == entry.pillar
        assert logged["difficulty"] == entry.difficulty
        assert logged["run_id"] == entry.run_id
        assert logged["fidelity_score"] == entry.fidelity_score

        # Verify ISO 8601 timestamp is parseable
        datetime.fromisoformat(logged["timestamp"])

        # Req 10.3: when fidelity < 1.0, failure_flags must be non-empty
        if entry.fidelity_score < 1.0:
            assert "failure_flags" in logged
            assert isinstance(logged["failure_flags"], list)
            assert len(logged["failure_flags"]) > 0


# ---------------------------------------------------------------------------
# Property 11
# ---------------------------------------------------------------------------

# Feature: hardcore-intelligence-benchmark, Property 11: ResponseLogger Round-Trip Persistence
@given(entries=st.lists(log_entries, min_size=1, max_size=10))
@settings(max_examples=100)
def test_response_logger_round_trip_persistence(entries: list[LogEntry]) -> None:
    """For any set of LogEntry objects written by the ResponseLogger to a JSON
    file, reading that JSON file and deserializing must produce an equivalent
    set of LogEntry objects.

    **Validates: Requirements 10.4**
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        output_path = os.path.join(tmp_dir, "responses.json")
        logger = ResponseLogger(output_path)

        for entry in entries:
            logger.log(entry)
        logger.flush()

        # Read back the JSON file
        with open(output_path, "r", encoding="utf-8") as fh:
            persisted = json.load(fh)

        # Verify the number of entries matches
        assert len(persisted) == len(entries)

        # Verify each entry's fields match the original LogEntry
        for original, logged in zip(entries, persisted):
            assert logged["timestamp"] == original.timestamp
            assert logged["model_id"] == original.model_id
            assert logged["pillar"] == original.pillar
            assert logged["difficulty"] == original.difficulty
            assert logged["run_id"] == original.run_id
            assert logged["response_text"] == original.response_text
            assert logged["fidelity_score"] == original.fidelity_score

            # Account for the UNCLASSIFIED_FAILURE annotation:
            # When fidelity < 1.0 and the original entry has no flags,
            # the logger annotates with ["UNCLASSIFIED_FAILURE"].
            if original.fidelity_score < 1.0 and not original.failure_flags:
                assert logged["failure_flags"] == ["UNCLASSIFIED_FAILURE"]
            else:
                assert logged["failure_flags"] == original.failure_flags
