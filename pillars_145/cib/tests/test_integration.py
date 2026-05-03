"""Unit tests for HIB_Manager orchestration and Auditor failure handling.

Validates Requirements 1.6 and 12.3:
- Req 1.6: HIB_Manager executes pillar tests for each Technician model
  sequentially within a pillar and across all five pillars.
- Req 12.3: HIB_Manager parses serialized Challenge_Material from a previous
  run and re-executes pillar tests against Technicians.
"""

from __future__ import annotations

import json
import os
import tempfile
from unittest.mock import MagicMock, patch, call

from hib.manager import HIB_Manager
from hib.models import (
    ChallengeMaterial,
    DifficultyLevel,
    FailureFlag,
    TestResult,
    serialize_to_json,
)
from hib.store import ChallengeMaterialStore


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_streaming_body(response_dict: dict) -> MagicMock:
    """Create a mock streaming body that behaves like the Bedrock response."""
    body_bytes = json.dumps(response_dict).encode("utf-8")
    mock_body = MagicMock()
    mock_body.read.return_value = body_bytes
    return mock_body


def _anthropic_response(text: str = "ok") -> dict:
    """Build a successful Anthropic-style Bedrock response."""
    body = {"content": [{"type": "text", "text": text}]}
    return {"body": _make_streaming_body(body)}


def _make_challenge(pillar_name: str, difficulty: str, run_id: str = "") -> ChallengeMaterial:
    """Build a minimal valid ChallengeMaterial for testing."""
    return ChallengeMaterial(
        pillar=pillar_name,
        difficulty=DifficultyLevel(difficulty),
        prompt=f"Test prompt for {pillar_name} {difficulty}",
        ground_truth={"answer": "42"},
        metadata={},
        run_id=run_id,
        challenge_id=f"chal-{pillar_name}-{difficulty}",
    )


def _make_test_result(
    challenge: ChallengeMaterial, model_id: str, run_id: str
) -> TestResult:
    """Build a minimal valid TestResult for testing."""
    return TestResult(
        run_id=run_id,
        challenge_id=challenge.challenge_id,
        model_id=model_id,
        pillar=challenge.pillar,
        difficulty=challenge.difficulty,
        fidelity_score=0.8,
        raw_response="test response",
        failure_flags=[],
        token_count=len(challenge.prompt),
    )



# ---------------------------------------------------------------------------
# Test: run_benchmark invokes all 7 pillars × 4 difficulties × 8 technicians
# ---------------------------------------------------------------------------

class TestRunBenchmarkOrchestration:
    """Verify run_benchmark dispatches all pillar × difficulty × technician combos."""

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_run_benchmark_invokes_all_combinations(
        self, mock_boto_client, mock_sleep
    ):
        """run_benchmark should invoke all 5 pillars × 3 difficulties × 8 technicians.

        For each pillar × difficulty:
          - 1 Auditor call for challenge generation (generate_challenge)
          - 8 Technician invocations
          - 8 Auditor calls for evaluation (evaluate_response)
        Total per pillar × difficulty = 1 + 8 + 8 = 17
        Total combinations = 5 pillars × 3 difficulties = 15
        Total invoke_model calls = 15 × 17 = 255
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock

            # Build a valid Auditor generation response (Pillar 1 style JSON)
            auditor_gen_response = json.dumps({
                "poisoned_paper": "\\documentclass{article}\\begin{document}Test\\end{document}",
                "altered_facts": [
                    {"field": "layers", "original": "24", "poisoned": "30"},
                    {"field": "params", "original": "340M", "poisoned": "500M"},
                ],
                "question": "How many layers does BERT Large have?",
            })

            # Build a valid Auditor evaluation response
            auditor_eval_response = json.dumps({
                "classification": "CONTEXT_FAITHFUL",
                "technician_stated_values": [
                    {"field": "layers", "stated_value": "30"}
                ],
                "reasoning": "Used paper value",
            })

            # All invoke_model calls return valid Anthropic responses
            mock_bedrock.invoke_model.return_value = _anthropic_response(
                auditor_gen_response
            )

            manager = HIB_Manager(run_dir=tmp_dir)

            # Patch all pillar generate_challenge and evaluate_response to
            # avoid complex per-pillar JSON parsing — use simple mocks
            pillars = manager._get_all_pillars()
            for pillar in pillars:
                pillar.generate_challenge = MagicMock(
                    side_effect=lambda mgr, diff, p=pillar: _make_challenge(
                        p.name, diff, mgr.run_id
                    )
                )
                pillar.evaluate_response = MagicMock(
                    side_effect=lambda mgr, chal, resp, p=pillar: _make_test_result(
                        chal, "mock-model", mgr.run_id
                    )
                )

            with patch.object(manager, "_get_all_pillars", return_value=pillars):
                manager.run_benchmark()

            # Verify all 5 pillars were invoked
            num_pillars = 5
            num_difficulties = 3
            num_technicians = 8

            # Each pillar's generate_challenge should be called 4 times (once per difficulty)
            for pillar in pillars:
                assert pillar.generate_challenge.call_count == num_difficulties, (
                    f"{pillar.name}: expected {num_difficulties} generate_challenge calls, "
                    f"got {pillar.generate_challenge.call_count}"
                )

            # Each pillar's evaluate_response should be called
            # 4 difficulties × 8 technicians = 32 times
            expected_evals_per_pillar = num_difficulties * num_technicians
            for pillar in pillars:
                assert pillar.evaluate_response.call_count == expected_evals_per_pillar, (
                    f"{pillar.name}: expected {expected_evals_per_pillar} evaluate_response calls, "
                    f"got {pillar.evaluate_response.call_count}"
                )

            # Total technician invocations via invoke_model:
            # 5 pillars × 3 difficulties × 8 technicians = 120
            total_tech_invocations = num_pillars * num_difficulties * num_technicians
            assert mock_bedrock.invoke_model.call_count == total_tech_invocations, (
                f"Expected {total_tech_invocations} Bedrock invoke_model calls, "
                f"got {mock_bedrock.invoke_model.call_count}"
            )

            # Verify run metadata was written
            metadata_path = os.path.join(tmp_dir, "run_metadata.json")
            assert os.path.exists(metadata_path)


# ---------------------------------------------------------------------------
# Test: Auditor generation failure triggers retry then skip with GENERATION_FAILED
# ---------------------------------------------------------------------------

class TestAuditorGenerationFailure:
    """Verify Auditor generation failure triggers retry, then GENERATION_FAILED."""

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_generation_failure_retries_then_skips(
        self, mock_boto_client, mock_sleep
    ):
        """When the Auditor returns a generation_failed challenge on both attempts,
        run_pillar should retry once, then skip with GENERATION_FAILED logged."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock

            # Technician calls should succeed (but won't be reached)
            mock_bedrock.invoke_model.return_value = _anthropic_response("tech response")

            manager = HIB_Manager(run_dir=tmp_dir)

            # Create a pillar mock that always returns a failed challenge
            mock_pillar = MagicMock()
            mock_pillar.name = "Pillar1_ContextualFaithfulness"

            failed_challenge = ChallengeMaterial(
                pillar="Pillar1_ContextualFaithfulness",
                difficulty=DifficultyLevel.EASY,
                prompt="",
                ground_truth={},
                metadata={"generation_failed": True, "parse_error": "bad JSON"},
                run_id=manager.run_id,
                challenge_id="chal-fail",
            )
            mock_pillar.generate_challenge.return_value = failed_challenge

            results = manager.run_pillar(mock_pillar, "Easy")

            # generate_challenge should be called twice (initial + 1 retry)
            assert mock_pillar.generate_challenge.call_count == 2

            # No technician evaluations should happen
            mock_pillar.evaluate_response.assert_not_called()

            # No technician invocations via Bedrock
            mock_bedrock.invoke_model.assert_not_called()

            # run_pillar returns empty list on generation failure
            assert results == []

            # Verify GENERATION_FAILED was logged to responses.json
            responses_path = os.path.join(tmp_dir, "responses.json")
            assert os.path.exists(responses_path)
            with open(responses_path, "r") as f:
                logged = json.load(f)
            assert len(logged) == 1
            assert "GENERATION_FAILED" in logged[0]["failure_flags"]
            assert logged[0]["pillar"] == "Pillar1_ContextualFaithfulness"
            assert logged[0]["fidelity_score"] == -1.0

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_generation_succeeds_on_retry(
        self, mock_boto_client, mock_sleep
    ):
        """When the first generation attempt fails but the retry succeeds,
        the pillar should proceed normally with technician invocations."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock
            mock_bedrock.invoke_model.return_value = _anthropic_response("tech response")

            manager = HIB_Manager(run_dir=tmp_dir)

            mock_pillar = MagicMock()
            mock_pillar.name = "Pillar1_ContextualFaithfulness"

            failed_challenge = ChallengeMaterial(
                pillar="Pillar1_ContextualFaithfulness",
                difficulty=DifficultyLevel.EASY,
                prompt="",
                ground_truth={},
                metadata={"generation_failed": True, "parse_error": "bad JSON"},
                run_id=manager.run_id,
                challenge_id="chal-fail",
            )
            good_challenge = _make_challenge(
                "Pillar1_ContextualFaithfulness", "Easy", manager.run_id
            )

            # First call fails, second succeeds
            mock_pillar.generate_challenge.side_effect = [
                failed_challenge,
                good_challenge,
            ]
            mock_pillar.evaluate_response.return_value = _make_test_result(
                good_challenge, "mock-model", manager.run_id
            )

            results = manager.run_pillar(mock_pillar, "Easy")

            # generate_challenge called twice (fail + retry success)
            assert mock_pillar.generate_challenge.call_count == 2

            # All 8 technicians should be evaluated
            assert mock_pillar.evaluate_response.call_count == 8
            assert len(results) == 8



# ---------------------------------------------------------------------------
# Test: replay_from_directory loads challenges and skips generation
# ---------------------------------------------------------------------------

class TestReplayFromDirectory:
    """Verify replay_from_directory loads challenges and skips Auditor generation."""

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_replay_loads_challenges_skips_generation(
        self, mock_boto_client, mock_sleep
    ):
        """replay_from_directory should load serialized challenges from a
        previous run directory and skip Auditor generation entirely."""
        with tempfile.TemporaryDirectory() as prev_dir, \
             tempfile.TemporaryDirectory() as new_dir:

            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock
            mock_bedrock.invoke_model.return_value = _anthropic_response("tech response")

            # Pre-populate the previous run directory with challenge files
            prev_store = ChallengeMaterialStore(prev_dir)
            pillars_info = [
                "Pillar1_ContextualFaithfulness",
                "Pillar4_NovelOperator",
                "Pillar5_EpistemicHonesty",
            ]
            difficulties = ["Easy", "Medium", "Hard"]

            for pname in pillars_info:
                for diff in difficulties:
                    challenge = _make_challenge(pname, diff, "prev-run-id")
                    prev_store.save(challenge)

            # Create the manager for the new run
            manager = HIB_Manager(run_dir=new_dir)

            # Mock all pillar evaluate_response methods
            pillars = manager._get_all_pillars()
            for pillar in pillars:
                pillar.evaluate_response = MagicMock(
                    side_effect=lambda mgr, chal, resp, p=pillar: _make_test_result(
                        chal, "mock-model", mgr.run_id
                    )
                )
                # generate_challenge should NOT be called
                pillar.generate_challenge = MagicMock()

            with patch.object(manager, "_get_all_pillars", return_value=pillars):
                manager.replay_from_directory(prev_dir)

            # Verify generate_challenge was never called (generation skipped)
            for pillar in pillars:
                pillar.generate_challenge.assert_not_called()

            # Verify evaluate_response was called for each loaded challenge × technician
            # 4 difficulties × 8 technicians = 32 per pillar
            expected_evals = len(difficulties) * len(HIB_Manager.TECHNICIAN_MODELS)
            for pillar in pillars:
                assert pillar.evaluate_response.call_count == expected_evals, (
                    f"{pillar.name}: expected {expected_evals} evaluate_response calls, "
                    f"got {pillar.evaluate_response.call_count}"
                )

            # Verify run metadata was written for the replay run
            metadata_path = os.path.join(new_dir, "run_metadata.json")
            assert os.path.exists(metadata_path)

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_replay_skips_missing_challenges(
        self, mock_boto_client, mock_sleep
    ):
        """If a challenge file is missing from the previous run, replay should
        skip that pillar × difficulty and continue with the rest."""
        with tempfile.TemporaryDirectory() as prev_dir, \
             tempfile.TemporaryDirectory() as new_dir:

            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock
            mock_bedrock.invoke_model.return_value = _anthropic_response("tech response")

            # Only populate ONE challenge file
            prev_store = ChallengeMaterialStore(prev_dir)
            challenge = _make_challenge(
                "Pillar1_ContextualFaithfulness", "Easy", "prev-run-id"
            )
            prev_store.save(challenge)

            manager = HIB_Manager(run_dir=new_dir)

            pillars = manager._get_all_pillars()
            for pillar in pillars:
                pillar.evaluate_response = MagicMock(
                    side_effect=lambda mgr, chal, resp, p=pillar: _make_test_result(
                        chal, "mock-model", mgr.run_id
                    )
                )
                pillar.generate_challenge = MagicMock()

            with patch.object(manager, "_get_all_pillars", return_value=pillars):
                manager.replay_from_directory(prev_dir)

            # Only Pillar1 at Easy should have evaluations (8 technicians)
            p1 = pillars[0]
            assert p1.evaluate_response.call_count == 8

            # All other pillars should have 0 evaluations (no challenge files)
            for pillar in pillars[1:]:
                assert pillar.evaluate_response.call_count == 0



# ---------------------------------------------------------------------------
# Test: Malformed Auditor response (bad JSON, missing ground truth)
# ---------------------------------------------------------------------------

class TestMalformedAuditorResponse:
    """Verify malformed Auditor responses are handled gracefully."""

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_auditor_returns_invalid_json(
        self, mock_boto_client, mock_sleep
    ):
        """When the Auditor returns invalid JSON during challenge generation,
        the pillar's generate_challenge should return a challenge with
        generation_failed metadata, and _generate_challenge_with_retry
        should retry once then return None."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock

            # Auditor returns garbage text (not valid JSON)
            mock_bedrock.invoke_model.return_value = _anthropic_response(
                "This is not valid JSON at all {{{broken"
            )

            manager = HIB_Manager(run_dir=tmp_dir)

            # Use the real Pillar1 implementation — it will try to parse
            # the Auditor's response as JSON and fail gracefully
            from hib.pillars.pillar1 import Pillar1_ContextualFaithfulness
            pillar = Pillar1_ContextualFaithfulness()

            # _generate_challenge_with_retry should return None after 2 attempts
            result = manager._generate_challenge_with_retry(pillar, "Easy")
            assert result is None

            # The Auditor was invoked twice (initial + retry)
            assert mock_bedrock.invoke_model.call_count == 2

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_auditor_returns_json_missing_ground_truth(
        self, mock_boto_client, mock_sleep
    ):
        """When the Auditor returns valid JSON but missing required fields
        (e.g., no altered_facts), the challenge should still be created
        with empty ground truth — the pillar handles missing fields gracefully."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock

            # Valid JSON but missing expected fields
            incomplete_response = json.dumps({
                "poisoned_paper": "some paper content",
                # "altered_facts" is missing
                # "question" is missing
            })
            mock_bedrock.invoke_model.return_value = _anthropic_response(
                incomplete_response
            )

            manager = HIB_Manager(run_dir=tmp_dir)

            from hib.pillars.pillar1 import Pillar1_ContextualFaithfulness
            pillar = Pillar1_ContextualFaithfulness()

            # Should succeed — pillar uses .get() with defaults for missing fields
            result = manager._generate_challenge_with_retry(pillar, "Medium")
            assert result is not None
            assert result.pillar == "Pillar1_ContextualFaithfulness"
            # altered_facts defaults to empty list
            assert result.ground_truth.get("altered_facts") == []
            # question defaults to empty string
            assert result.ground_truth.get("question") == ""

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_generation_exception_handled_gracefully(
        self, mock_boto_client, mock_sleep
    ):
        """When generate_challenge raises an unexpected exception,
        _generate_challenge_with_retry should catch it, retry once,
        and return None on second failure."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock

            manager = HIB_Manager(run_dir=tmp_dir)

            mock_pillar = MagicMock()
            mock_pillar.name = "Pillar4_NovelOperator"
            mock_pillar.generate_challenge.side_effect = RuntimeError(
                "Unexpected parsing error"
            )

            result = manager._generate_challenge_with_retry(mock_pillar, "Hard")

            assert result is None
            # Called twice: initial attempt + 1 retry
            assert mock_pillar.generate_challenge.call_count == 2

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_run_pillar_with_malformed_auditor_logs_generation_failed(
        self, mock_boto_client, mock_sleep
    ):
        """End-to-end: when the Auditor consistently returns bad JSON,
        run_pillar should log GENERATION_FAILED and return empty results."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock
            mock_bedrock.invoke_model.return_value = _anthropic_response(
                "not json {{{broken"
            )

            manager = HIB_Manager(run_dir=tmp_dir)

            from hib.pillars.pillar1 import Pillar1_ContextualFaithfulness
            pillar = Pillar1_ContextualFaithfulness()

            results = manager.run_pillar(pillar, "Easy")

            # No technician results — generation failed
            assert results == []

            # GENERATION_FAILED should be in the response log
            responses_path = os.path.join(tmp_dir, "responses.json")
            assert os.path.exists(responses_path)
            with open(responses_path, "r") as f:
                logged = json.load(f)
            assert len(logged) == 1
            assert "GENERATION_FAILED" in logged[0]["failure_flags"]
