"""Unit tests for HIB_Manager orchestration and Auditor failure handling.

Validates Requirements 1.6 and 12.3:
- Req 1.6: HIB_Manager executes pillar tests for each Technician model
  sequentially within a pillar and across pillars.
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
# Test: run_benchmark invokes all pillars × difficulties × technicians
# ---------------------------------------------------------------------------

class TestRunBenchmarkOrchestration:
    """Verify run_benchmark dispatches all pillar × difficulty × technician combos."""

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_run_benchmark_invokes_all_combinations(
        self, mock_boto_client, mock_sleep
    ):
        """run_benchmark should invoke Pillar 2 and Pillar 3.

        Pillar 2 uses the standard generate_challenge × difficulty loop.
        Pillar 3 uses its own escalating benchmark orchestration.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock

            # All invoke_model calls return valid Anthropic responses
            auditor_gen_response = json.dumps({
                "entities": {},
                "operations": [],
                "question": "test",
            })
            mock_bedrock.invoke_model.return_value = _anthropic_response(
                auditor_gen_response
            )

            manager = HIB_Manager(run_dir=tmp_dir)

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

            # Pillar 3 uses run_escalating_benchmark instead of the standard loop
            pillar3 = [p for p in pillars if p.name == "Pillar3_LongContext"][0]
            pillar3.run_escalating_benchmark = MagicMock()

            with patch.object(manager, "_get_all_pillars", return_value=pillars):
                manager.run_benchmark()

            # Pillar 3 should have used its escalating benchmark
            assert pillar3.run_escalating_benchmark.call_count == 1

            # Pillar 2 should use the standard flow
            pillar2 = [p for p in pillars if p.name == "Pillar2_EntityStability"][0]
            num_difficulties = 4
            num_technicians = 8

            assert pillar2.generate_challenge.call_count == num_difficulties

            expected_evals = num_difficulties * num_technicians
            assert pillar2.evaluate_response.call_count == expected_evals

            # Verify run metadata was written
            metadata_path = os.path.join(tmp_dir, "run_metadata.json")
            assert os.path.exists(metadata_path)


# ---------------------------------------------------------------------------
# Test: Auditor generation failure triggers retry then skip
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
            mock_bedrock.invoke_model.return_value = _anthropic_response("tech response")

            manager = HIB_Manager(run_dir=tmp_dir)

            mock_pillar = MagicMock()
            mock_pillar.name = "Pillar2_EntityStability"

            failed_challenge = ChallengeMaterial(
                pillar="Pillar2_EntityStability",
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
            assert logged[0]["pillar"] == "Pillar2_EntityStability"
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
            mock_pillar.name = "Pillar2_EntityStability"

            failed_challenge = ChallengeMaterial(
                pillar="Pillar2_EntityStability",
                difficulty=DifficultyLevel.EASY,
                prompt="",
                ground_truth={},
                metadata={"generation_failed": True, "parse_error": "bad JSON"},
                run_id=manager.run_id,
                challenge_id="chal-fail",
            )
            good_challenge = _make_challenge(
                "Pillar2_EntityStability", "Easy", manager.run_id
            )

            mock_pillar.generate_challenge.side_effect = [
                failed_challenge,
                good_challenge,
            ]
            mock_pillar.evaluate_response.return_value = _make_test_result(
                good_challenge, "mock-model", manager.run_id
            )

            results = manager.run_pillar(mock_pillar, "Easy")

            assert mock_pillar.generate_challenge.call_count == 2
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
                "Pillar2_EntityStability",
                "Pillar3_LongContext",
            ]
            difficulties = ["Easy", "Medium", "Hard", "Extreme"]

            for pname in pillars_info:
                for diff in difficulties:
                    challenge = _make_challenge(pname, diff, "prev-run-id")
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

            for pillar in pillars:
                pillar.generate_challenge.assert_not_called()

            expected_evals = len(difficulties) * len(HIB_Manager.TECHNICIAN_MODELS)
            for pillar in pillars:
                assert pillar.evaluate_response.call_count == expected_evals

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
                "Pillar2_EntityStability", "Easy", "prev-run-id"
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

            # Only Pillar2 at Easy should have evaluations (8 technicians)
            p2 = [p for p in pillars if p.name == "Pillar2_EntityStability"][0]
            assert p2.evaluate_response.call_count == 8

            # Pillar3 should have 0 evaluations (no challenge files)
            p3 = [p for p in pillars if p.name == "Pillar3_LongContext"][0]
            assert p3.evaluate_response.call_count == 0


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
        _generate_challenge_with_retry should retry once then return None."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock

            mock_bedrock.invoke_model.return_value = _anthropic_response(
                "This is not valid JSON at all {{{broken"
            )

            manager = HIB_Manager(run_dir=tmp_dir)

            from hib.pillars.pillar2 import Pillar2_EntityStability
            pillar = Pillar2_EntityStability()

            result = manager._generate_challenge_with_retry(pillar, "Easy")
            assert result is None

            # The Auditor was invoked twice (initial + retry)
            assert mock_bedrock.invoke_model.call_count == 2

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
            mock_pillar.name = "Pillar2_EntityStability"
            mock_pillar.generate_challenge.side_effect = RuntimeError(
                "Unexpected parsing error"
            )

            result = manager._generate_challenge_with_retry(mock_pillar, "Hard")

            assert result is None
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

            from hib.pillars.pillar2 import Pillar2_EntityStability
            pillar = Pillar2_EntityStability()

            results = manager.run_pillar(pillar, "Easy")

            assert results == []

            responses_path = os.path.join(tmp_dir, "responses.json")
            assert os.path.exists(responses_path)
            with open(responses_path, "r") as f:
                logged = json.load(f)
            assert len(logged) == 1
            assert "GENERATION_FAILED" in logged[0]["failure_flags"]



# ---------------------------------------------------------------------------
# Test: run_benchmark invokes all pillars × difficulties × technicians
# ---------------------------------------------------------------------------

class TestRunBenchmarkOrchestration:
    """Verify run_benchmark dispatches all pillar × difficulty × technician combos."""

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_run_benchmark_invokes_all_combinations(
        self, mock_boto_client, mock_sleep
    ):
        """run_benchmark should invoke Pillar 2 and Pillar 3.

        Pillar 2 uses the standard generate_challenge × difficulty loop.
        Pillar 3 uses its own escalating benchmark orchestration.
        """
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock

            auditor_gen_response = json.dumps({
                "entities": {},
                "operations": [],
                "question": "test",
            })
            mock_bedrock.invoke_model.return_value = _anthropic_response(
                auditor_gen_response
            )

            manager = HIB_Manager(run_dir=tmp_dir)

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

            # Pillar 3 uses run_escalating_benchmark
            pillar3 = [p for p in pillars if p.name == "Pillar3_LongContext"][0]
            pillar3.run_escalating_benchmark = MagicMock()

            with patch.object(manager, "_get_all_pillars", return_value=pillars):
                manager.run_benchmark()

            assert pillar3.run_escalating_benchmark.call_count == 1

            # Pillar 2 uses the standard flow
            pillar2 = [p for p in pillars if p.name == "Pillar2_EntityStability"][0]
            num_difficulties = 4
            num_technicians = 8

            assert pillar2.generate_challenge.call_count == num_difficulties

            expected_evals = num_difficulties * num_technicians
            assert pillar2.evaluate_response.call_count == expected_evals

            # Total technician invocations: 1 standard pillar × 4 difficulties × 8 technicians
            total_tech_invocations = 1 * num_difficulties * num_technicians
            assert mock_bedrock.invoke_model.call_count == total_tech_invocations

            metadata_path = os.path.join(tmp_dir, "run_metadata.json")
            assert os.path.exists(metadata_path)


# ---------------------------------------------------------------------------
# Test: Auditor generation failure triggers retry then skip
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
            mock_bedrock.invoke_model.return_value = _anthropic_response("tech response")

            manager = HIB_Manager(run_dir=tmp_dir)

            mock_pillar = MagicMock()
            mock_pillar.name = "Pillar2_EntityStability"

            failed_challenge = ChallengeMaterial(
                pillar="Pillar2_EntityStability",
                difficulty=DifficultyLevel.EASY,
                prompt="",
                ground_truth={},
                metadata={"generation_failed": True, "parse_error": "bad JSON"},
                run_id=manager.run_id,
                challenge_id="chal-fail",
            )
            mock_pillar.generate_challenge.return_value = failed_challenge

            results = manager.run_pillar(mock_pillar, "Easy")

            assert mock_pillar.generate_challenge.call_count == 2
            mock_pillar.evaluate_response.assert_not_called()
            mock_bedrock.invoke_model.assert_not_called()
            assert results == []

            responses_path = os.path.join(tmp_dir, "responses.json")
            assert os.path.exists(responses_path)
            with open(responses_path, "r") as f:
                logged = json.load(f)
            assert len(logged) == 1
            assert "GENERATION_FAILED" in logged[0]["failure_flags"]
            assert logged[0]["pillar"] == "Pillar2_EntityStability"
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
            mock_pillar.name = "Pillar2_EntityStability"

            failed_challenge = ChallengeMaterial(
                pillar="Pillar2_EntityStability",
                difficulty=DifficultyLevel.EASY,
                prompt="",
                ground_truth={},
                metadata={"generation_failed": True, "parse_error": "bad JSON"},
                run_id=manager.run_id,
                challenge_id="chal-fail",
            )
            good_challenge = _make_challenge(
                "Pillar2_EntityStability", "Easy", manager.run_id
            )

            mock_pillar.generate_challenge.side_effect = [
                failed_challenge,
                good_challenge,
            ]
            mock_pillar.evaluate_response.return_value = _make_test_result(
                good_challenge, "mock-model", manager.run_id
            )

            results = manager.run_pillar(mock_pillar, "Easy")

            assert mock_pillar.generate_challenge.call_count == 2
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

            prev_store = ChallengeMaterialStore(prev_dir)
            pillars_info = [
                "Pillar2_EntityStability",
                "Pillar3_LongContext",
            ]
            difficulties = ["Easy", "Medium", "Hard", "Extreme"]

            for pname in pillars_info:
                for diff in difficulties:
                    challenge = _make_challenge(pname, diff, "prev-run-id")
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

            for pillar in pillars:
                pillar.generate_challenge.assert_not_called()

            expected_evals = len(difficulties) * len(HIB_Manager.TECHNICIAN_MODELS)
            for pillar in pillars:
                assert pillar.evaluate_response.call_count == expected_evals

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

            prev_store = ChallengeMaterialStore(prev_dir)
            challenge = _make_challenge(
                "Pillar2_EntityStability", "Easy", "prev-run-id"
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

            p2 = [p for p in pillars if p.name == "Pillar2_EntityStability"][0]
            assert p2.evaluate_response.call_count == 8

            p3 = [p for p in pillars if p.name == "Pillar3_LongContext"][0]
            assert p3.evaluate_response.call_count == 0


# ---------------------------------------------------------------------------
# Test: Malformed Auditor response
# ---------------------------------------------------------------------------

class TestMalformedAuditorResponse:
    """Verify malformed Auditor responses are handled gracefully."""

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_auditor_returns_invalid_json(
        self, mock_boto_client, mock_sleep
    ):
        """When the Auditor returns invalid JSON during challenge generation,
        _generate_challenge_with_retry should retry once then return None."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock

            mock_bedrock.invoke_model.return_value = _anthropic_response(
                "This is not valid JSON at all {{{broken"
            )

            manager = HIB_Manager(run_dir=tmp_dir)

            from hib.pillars.pillar2 import Pillar2_EntityStability
            pillar = Pillar2_EntityStability()

            result = manager._generate_challenge_with_retry(pillar, "Easy")
            assert result is None
            assert mock_bedrock.invoke_model.call_count == 2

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
            mock_pillar.name = "Pillar2_EntityStability"
            mock_pillar.generate_challenge.side_effect = RuntimeError(
                "Unexpected parsing error"
            )

            result = manager._generate_challenge_with_retry(mock_pillar, "Hard")

            assert result is None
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

            from hib.pillars.pillar2 import Pillar2_EntityStability
            pillar = Pillar2_EntityStability()

            results = manager.run_pillar(pillar, "Easy")

            assert results == []

            responses_path = os.path.join(tmp_dir, "responses.json")
            assert os.path.exists(responses_path)
            with open(responses_path, "r") as f:
                logged = json.load(f)
            assert len(logged) == 1
            assert "GENERATION_FAILED" in logged[0]["failure_flags"]
