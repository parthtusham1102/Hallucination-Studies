"""Property-based tests for HIB Bedrock invocation correctness."""

import io
import json
import tempfile
from unittest.mock import MagicMock, patch

from hypothesis import given, settings
from hypothesis import strategies as st

from hib.manager import HIB_Manager


# ---------------------------------------------------------------------------
# Hypothesis strategies
# ---------------------------------------------------------------------------

all_model_ids = st.sampled_from(
    HIB_Manager.TECHNICIAN_MODELS + [HIB_Manager.AUDITOR_MODEL]
)

# Prompts: non-empty printable text (avoid null bytes that break JSON)
prompts = st.text(
    alphabet=st.characters(whitelist_categories=("L", "N", "P", "Z", "S")),
    min_size=1,
    max_size=200,
)

# The expected final completion text returned by the mock
completion_texts = st.text(
    alphabet=st.characters(whitelist_categories=("L", "N", "P", "Z", "S")),
    min_size=1,
    max_size=200,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _build_mock_response_body(model_id: str, completion_text: str) -> dict:
    """Build a properly formatted Bedrock response body for the given model family.

    For Anthropic models, includes a thinking block alongside the text block
    to verify that only the final text completion is extracted.
    """
    if model_id.startswith("anthropic."):
        return {
            "content": [
                {"type": "thinking", "thinking": "internal reasoning tokens"},
                {"type": "text", "text": completion_text},
            ]
        }
    if model_id.startswith("amazon.nova"):
        return {
            "output": {
                "message": {
                    "content": [{"text": completion_text}]
                }
            }
        }
    if model_id.startswith("meta."):
        return {"generation": completion_text}
    # DeepSeek, Mistral, Qwen all use choices[0].message.content
    return {
        "choices": [{"message": {"content": completion_text}}]
    }


def _make_streaming_body(response_dict: dict) -> MagicMock:
    """Create a mock streaming body that behaves like the Bedrock response."""
    body_bytes = json.dumps(response_dict).encode("utf-8")
    stream = io.BytesIO(body_bytes)
    mock_body = MagicMock()
    mock_body.read.return_value = stream.read()
    return mock_body


# ---------------------------------------------------------------------------
# Property 13
# ---------------------------------------------------------------------------

# Feature: hardcore-intelligence-benchmark, Property 13: Bedrock Invocation Correctness
@given(
    model_id=all_model_ids,
    prompt=prompts,
    expected_text=completion_texts,
)
@settings(max_examples=100)
def test_bedrock_invocation_correctness(
    model_id: str, prompt: str, expected_text: str
) -> None:
    """For any model identifier in the registry and any prompt, invoke_model
    must construct a request containing that exact model identifier and the
    prompt content, and must extract only the final text completion from the
    response body.

    **Validates: Requirements 1.2, 1.3**
    """
    with tempfile.TemporaryDirectory() as tmp_dir:
        # Patch boto3.client so no real AWS calls are made
        with patch("hib.manager.boto3.client") as mock_boto_client:
            mock_bedrock = MagicMock()
            mock_boto_client.return_value = mock_bedrock

            manager = HIB_Manager(run_dir=tmp_dir, region="us-east-1")

            # Build the mock response for this model family
            response_body = _build_mock_response_body(model_id, expected_text)
            mock_bedrock.invoke_model.return_value = {
                "body": _make_streaming_body(response_body),
            }

            # Invoke with persist=False to avoid file I/O
            result = manager.invoke_model(
                model_id=model_id,
                payload={"prompt": prompt},
                persist=False,
            )

            # --- Assertion 1: invoke_model was called with the exact model_id ---
            mock_bedrock.invoke_model.assert_called_once()
            call_kwargs = mock_bedrock.invoke_model.call_args
            assert call_kwargs.kwargs["modelId"] == model_id, (
                f"Expected modelId={model_id!r}, "
                f"got {call_kwargs.kwargs.get('modelId')!r}"
            )

            # --- Assertion 2: the prompt content is in the request body ---
            sent_body = json.loads(call_kwargs.kwargs["body"])

            if model_id.startswith("anthropic."):
                # Anthropic: messages[0].content == prompt
                messages = sent_body.get("messages", [])
                assert len(messages) > 0
                assert messages[0]["content"] == prompt
            elif model_id.startswith("amazon.nova"):
                # Nova: messages[0].content[0].text == prompt
                messages = sent_body.get("messages", [])
                assert len(messages) > 0
                assert messages[0]["content"][0]["text"] == prompt
            elif model_id.startswith("meta."):
                # Meta Llama: prompt field
                assert sent_body.get("prompt") == prompt
            else:
                # DeepSeek, Mistral, Qwen: messages[0].content == prompt
                messages = sent_body.get("messages", [])
                assert len(messages) > 0
                assert messages[0]["content"] == prompt

            # --- Assertion 3: only the final text completion is extracted ---
            assert result == expected_text, (
                f"Expected extracted text={expected_text!r}, got {result!r}"
            )
