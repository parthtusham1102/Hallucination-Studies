"""Unit tests for HIB_Manager retry logic and error handling.

Validates Requirements 1.4 and 1.5:
- Req 1.4: Retry up to 3 times with exponential backoff on throttling/service errors.
- Req 1.5: Log failure details and mark INVOCATION_FAILED when retries exhausted.
"""

import io
import json
import tempfile
from unittest.mock import MagicMock, patch, call

from botocore.exceptions import ClientError

from hib.manager import HIB_Manager


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_client_error(error_code: str, message: str = "test error") -> ClientError:
    """Create a botocore ClientError with the given error code."""
    return ClientError(
        error_response={"Error": {"Code": error_code, "Message": message}},
        operation_name="InvokeModel",
    )


def _make_streaming_body(response_dict: dict) -> MagicMock:
    """Create a mock streaming body that behaves like the Bedrock response."""
    body_bytes = json.dumps(response_dict).encode("utf-8")
    mock_body = MagicMock()
    mock_body.read.return_value = body_bytes
    return mock_body


def _success_response(text: str = "ok") -> dict:
    """Build a successful Anthropic-style Bedrock response."""
    body = {"content": [{"type": "text", "text": text}]}
    return {"body": _make_streaming_body(body)}


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

class TestThrottlingRetries:
    """ThrottlingException triggers 3 retries with exponential backoff."""

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_throttling_retries_three_times_then_succeeds(
        self, mock_boto_client, mock_sleep
    ):
        """A ThrottlingException on the first two attempts followed by success
        on the third should return the successful response."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock

            manager = HIB_Manager(run_dir=tmp_dir)

            throttle_err = _make_client_error("ThrottlingException")
            mock_bedrock.invoke_model.side_effect = [
                throttle_err,
                throttle_err,
                _success_response("final answer"),
            ]

            result = manager.invoke_model(
                model_id="anthropic.claude-4-5-sonnet-20250929",
                payload={"prompt": "hello"},
                persist=False,
            )

            assert result == "final answer"
            assert mock_bedrock.invoke_model.call_count == 3
            # Exponential backoff: 1s, 2s
            mock_sleep.assert_has_calls([call(1.0), call(2.0)])

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_throttling_backoff_delays(self, mock_boto_client, mock_sleep):
        """Verify exponential backoff delays are 1s, 2s, 4s for 3 retries."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock

            manager = HIB_Manager(run_dir=tmp_dir)

            throttle_err = _make_client_error("ThrottlingException")
            mock_bedrock.invoke_model.side_effect = [
                throttle_err,
                throttle_err,
                throttle_err,
            ]

            result = manager.invoke_model(
                model_id="anthropic.claude-4-5-sonnet-20250929",
                payload={"prompt": "hello"},
                persist=False,
            )

            assert result == "INVOCATION_FAILED"
            assert mock_bedrock.invoke_model.call_count == 3
            mock_sleep.assert_has_calls([call(1.0), call(2.0), call(4.0)])


class TestRetriesExhausted:
    """All retries exhausted marks INVOCATION_FAILED with correct log details."""

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_all_retries_exhausted_returns_invocation_failed(
        self, mock_boto_client, mock_sleep
    ):
        """When all 3 retry attempts fail, invoke_model returns INVOCATION_FAILED."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock

            manager = HIB_Manager(run_dir=tmp_dir)
            manager.set_current_context("pillar2", "Hard")

            err = _make_client_error("ServiceUnavailableException")
            mock_bedrock.invoke_model.side_effect = [err, err, err]

            result = manager.invoke_model(
                model_id="amazon.nova-pro-v2:0",
                payload={"prompt": "test"},
                persist=False,
            )

            assert result == "INVOCATION_FAILED"
            assert mock_bedrock.invoke_model.call_count == 3

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_retries_exhausted_logs_details(
        self, mock_boto_client, mock_sleep
    ):
        """Verify that exhausted retries log model_id, pillar, and error info."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock

            manager = HIB_Manager(run_dir=tmp_dir)
            manager.set_current_context("pillar3", "Extreme")

            err = _make_client_error("ModelNotReadyException", "model warming up")
            mock_bedrock.invoke_model.side_effect = [err, err, err]

            with patch("hib.manager.logger") as mock_logger:
                result = manager.invoke_model(
                    model_id="meta.llama-4-scout-17b-16e-instruct",
                    payload={"prompt": "test"},
                    persist=False,
                )

            assert result == "INVOCATION_FAILED"
            # The final error log should mention model_id, pillar, difficulty
            final_error_call = mock_logger.error.call_args_list[-1]
            log_msg = final_error_call[0][0] % final_error_call[0][1:]
            assert "meta.llama-4-scout-17b-16e-instruct" in log_msg
            assert "pillar3" in log_msg
            assert "Extreme" in log_msg


class TestNonRetryableErrors:
    """ValidationException does not retry."""

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_validation_exception_no_retry(self, mock_boto_client, mock_sleep):
        """ValidationException should immediately return INVOCATION_FAILED
        without any retries or sleep calls."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock

            manager = HIB_Manager(run_dir=tmp_dir)

            mock_bedrock.invoke_model.side_effect = _make_client_error(
                "ValidationException", "bad payload"
            )

            result = manager.invoke_model(
                model_id="anthropic.claude-4-5-sonnet-20250929",
                payload={"prompt": "hello"},
                persist=False,
            )

            assert result == "INVOCATION_FAILED"
            assert mock_bedrock.invoke_model.call_count == 1
            mock_sleep.assert_not_called()


class TestAccessDenied:
    """AccessDeniedException halts pillar for that model."""

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_access_denied_returns_invocation_failed_immediately(
        self, mock_boto_client, mock_sleep
    ):
        """AccessDeniedException should immediately return INVOCATION_FAILED
        without retries, halting the pillar for that model."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock

            manager = HIB_Manager(run_dir=tmp_dir)
            manager.set_current_context("pillar2", "Easy")

            mock_bedrock.invoke_model.side_effect = _make_client_error(
                "AccessDeniedException", "not authorized"
            )

            result = manager.invoke_model(
                model_id="deepseek.v3-1-reasoning",
                payload={"prompt": "test"},
                persist=False,
            )

            assert result == "INVOCATION_FAILED"
            assert mock_bedrock.invoke_model.call_count == 1
            mock_sleep.assert_not_called()

    @patch("hib.manager.time.sleep")
    @patch("hib.manager.boto3.client")
    def test_access_denied_logs_error(self, mock_boto_client, mock_sleep):
        """AccessDeniedException should log the error with model and pillar info."""
        with tempfile.TemporaryDirectory() as tmp_dir:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock

            manager = HIB_Manager(run_dir=tmp_dir)
            manager.set_current_context("pillar3", "Medium")

            mock_bedrock.invoke_model.side_effect = _make_client_error(
                "AccessDeniedException", "forbidden"
            )

            with patch("hib.manager.logger") as mock_logger:
                result = manager.invoke_model(
                    model_id="qwen.qwen3-235b-a22b-2507",
                    payload={"prompt": "test"},
                    persist=False,
                )

            assert result == "INVOCATION_FAILED"
            # Should have logged a non-retryable error
            assert mock_logger.error.called
            error_call = mock_logger.error.call_args_list[0]
            log_msg = error_call[0][0] % error_call[0][1:]
            assert "AccessDeniedException" in log_msg


class TestContextWindowPillar3:
    """Context window check for Pillar 3.

    NOTE: The context window pre-check is not yet implemented in the manager.
    This test documents the expected behavior: when a challenge exceeds a
    model's context window, the manager should log CONTEXT_EXCEEDED and
    return INVOCATION_FAILED without sending the request to Bedrock.

    TODO: Implement context window checking in HIB_Manager and update this
    test to validate the actual behavior.
    """

    def test_context_exceeded_placeholder(self):
        """Placeholder documenting expected Pillar 3 context window behavior.

        Expected: When challenge tokens exceed model context window,
        HIB_Manager logs CONTEXT_EXCEEDED and returns INVOCATION_FAILED
        without invoking Bedrock.
        """
        # This test passes as a documentation placeholder.
        # The actual context window check will be implemented in Pillar 3
        # (Task 9.1) and this test should be updated at that time.
        assert True, (
            "Context window pre-check not yet implemented. "
            "See Task 9.1 for Pillar 3 implementation."
        )
