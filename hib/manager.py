"""HIB_Manager: central orchestrator for Bedrock model invocation and benchmark execution."""

from __future__ import annotations

import json
import logging
import os
import time
import uuid
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import boto3
from botocore.exceptions import ClientError

from hib.models import DifficultyLevel, FailureFlag, LogEntry, RunMetadata, TestResult
from hib.logger import ResponseLogger
from hib.store import ChallengeMaterialStore
from hib.pillars import BasePillar
from hib.pillars.pillar2 import Pillar2_EntityStability
from hib.pillars.pillar3 import Pillar3_LongContext

if TYPE_CHECKING:
    from hib.models import ChallengeMaterial

logger = logging.getLogger(__name__)


class HIB_Manager:
    """Central orchestrator for the Hardcore Intelligence Benchmark.

    Owns the run lifecycle, model registry, Bedrock invocation (with retry),
    and pillar dispatch.
    """

    TECHNICIAN_MODELS: list[str] = [
        "anthropic.claude-4-5-sonnet-20250929",
        "anthropic.claude-4-5-haiku-20251001",
        "amazon.nova-pro-v2:0",
        "meta.llama-4-scout-17b-16e-instruct",
        "deepseek.r1-v1:0",
        "deepseek.v3.2",
        "mistral.mistral-large-3-675b-instruct",
        "mistral.ministral-3-8b-instruct",
        "amazon.nova-pro-v1:0",
        "qwen.qwen3-235b-a22b-2507",
        "openai.gpt-oss-120b-1:0",
        "openai.gpt-oss-20b-1:0",
    ]
    AUDITOR_MODEL: str = "anthropic.claude-opus-4-6"
    DIFFICULTY_LEVELS: list[str] = ["Easy", "Medium", "Hard"]

    # Models that use extended thinking
    _THINKING_MODELS: set[str] = {
        "us.anthropic.claude-sonnet-4-5-20250929-v1:0-thinking",
        "us.anthropic.claude-haiku-4-5-20251001-v1:0-thinking",
    }

    # Exceptions that trigger retry with exponential backoff
    _RETRYABLE_ERRORS: set[str] = {
        "ThrottlingException",
        "ServiceUnavailableException",
        "ModelNotReadyException",
    }

    # Exceptions that should NOT be retried
    _NON_RETRYABLE_ERRORS: set[str] = {
        "ValidationException",
        "AccessDeniedException",
    }

    # Maximum retry attempts and base delay for exponential backoff
    _MAX_RETRIES: int = 3
    _BASE_DELAY: float = 1.0  # seconds (1, 10, 100)

    # ------------------------------------------------------------------ init
    def __init__(self, run_dir: str, region: str = "us-east-1") -> None:
        """Initialise a benchmark run.

        Parameters
        ----------
        run_dir:
            Root directory for this run's outputs.  Created if it does not
            exist.
        region:
            AWS region for the Bedrock Runtime client.
        """
        self.run_dir = run_dir
        self.region = region
        self.run_id = str(uuid.uuid4())
        self.start_time = datetime.now(timezone.utc).isoformat()

        # Create run directory structure
        os.makedirs(run_dir, exist_ok=True)
        os.makedirs(os.path.join(run_dir, "raw_outputs"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "challenges"), exist_ok=True)
        os.makedirs(os.path.join(run_dir, "results"), exist_ok=True)

        # Initialise boto3 Bedrock Runtime client with extended timeout
        from botocore.config import Config
        self.bedrock_client = boto3.client(
            "bedrock-runtime",
            region_name=region,
            config=Config(read_timeout=600, connect_timeout=10),
        )

        # Track current pillar/difficulty context for file persistence
        self._current_pillar: str = ""
        self._current_difficulty: str = ""

    # --------------------------------------------------------- invoke_model
    def invoke_model(
        self,
        model_id: str,
        payload: dict[str, Any],
        persist: bool = True,
    ) -> str:
        """Invoke a Bedrock model and return the final response text.

        Builds the correct request shape for the model family, retries on
        transient errors, and optionally persists the raw response to disk.

        Parameters
        ----------
        model_id:
            The Bedrock model identifier (e.g. ``"anthropic.claude-opus-4-6"``).
        payload:
            A dict with at least a ``"prompt"`` key containing the text to send.
            May also contain ``"max_tokens"``, ``"temperature"``, etc.
        persist:
            When *True*, write the raw response text to
            ``{run_dir}/raw_outputs/{model_id}/{pillar}_{difficulty}.txt``
            immediately after a successful invocation.

        Returns
        -------
        str
            The final text completion extracted from the model response.

        Raises
        ------
        RuntimeError
            If all retries are exhausted or a non-retryable error occurs,
            a sentinel ``INVOCATION_FAILED`` string is returned instead of
            raising — the caller is expected to check for this value.
        """
        # Models that need the Converse API instead of invoke_model
        _CONVERSE_MODELS = {"deepseek.", "google."}
        normalized = self._normalize_model_id(model_id)
        use_converse = any(normalized.startswith(p) for p in _CONVERSE_MODELS)

        # Strip -thinking suffix for Bedrock API call (it's our internal tag)
        bedrock_model_id = model_id.replace("-thinking", "")

        request_body = self._build_request_body(model_id, payload)
        last_error: Exception | None = None

        for attempt in range(self._MAX_RETRIES):
            try:
                if use_converse:
                    # Use Converse API (DeepSeek R1, Gemma)
                    prompt = payload.get("prompt", "")
                    max_tokens = payload.get("max_tokens", 4096)
                    temperature = payload.get("temperature", 0.0)
                    response = self.bedrock_client.converse(
                        modelId=bedrock_model_id,
                        messages=[{
                            "role": "user",
                            "content": [{"text": prompt}],
                        }],
                        inferenceConfig={
                            "maxTokens": max_tokens,
                            "temperature": temperature,
                        },
                    )
                    content_blocks = response["output"]["message"]["content"]
                    result_text = "\n".join(
                        b["text"] for b in content_blocks if "text" in b
                    )
                else:
                    # Use streaming for all other models
                    response = self.bedrock_client.invoke_model_with_response_stream(
                        modelId=bedrock_model_id,
                        contentType="application/json",
                        accept="application/json",
                        body=json.dumps(request_body),
                    )
                    chunks = []
                    for event in response["body"]:
                        chunk = event.get("chunk")
                        if chunk:
                            chunks.append(json.loads(chunk["bytes"]))
                    response_body = self._merge_stream_chunks(model_id, chunks)
                    result_text = self._extract_response_text(model_id, response_body)

                # Persist raw output to disk when requested
                if persist and self._current_pillar and self._current_difficulty:
                    self._persist_raw_output(model_id, result_text)

                return result_text

            except ClientError as exc:
                error_code = exc.response["Error"]["Code"]

                # Non-retryable errors — log and return failure sentinel
                if error_code in self._NON_RETRYABLE_ERRORS:
                    logger.error(
                        "Non-retryable error invoking model %s "
                        "(pillar=%s, difficulty=%s): %s — %s",
                        model_id,
                        self._current_pillar,
                        self._current_difficulty,
                        error_code,
                        exc,
                    )
                    return "INVOCATION_FAILED"

                # Retryable errors — backoff and retry
                if error_code in self._RETRYABLE_ERRORS:
                    last_error = exc
                    delay = 10 ** attempt  # 1s, 10s, 100s
                    logger.warning(
                        "Retryable error (%s) invoking model %s, "
                        "attempt %d/%d — retrying in %.1fs",
                        error_code,
                        model_id,
                        attempt + 1,
                        self._MAX_RETRIES,
                        delay,
                    )
                    time.sleep(delay)
                    continue

                # Unknown client error — treat as non-retryable
                logger.error(
                    "Unexpected ClientError invoking model %s: %s — %s",
                    model_id,
                    error_code,
                    exc,
                )
                return "INVOCATION_FAILED"

            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Unexpected error invoking model %s: %s",
                    model_id,
                    exc,
                )
                return "INVOCATION_FAILED"

        # All retries exhausted
        logger.error(
            "All %d retries exhausted for model %s "
            "(pillar=%s, difficulty=%s). Last error: %s",
            self._MAX_RETRIES,
            model_id,
            self._current_pillar,
            self._current_difficulty,
            last_error,
        )
        return "INVOCATION_FAILED"

    # ------------------------------------------------ model-family dispatcher

    @staticmethod
    def _normalize_model_id(model_id: str) -> str:
        """Strip inference profile prefixes (us., global., eu., etc.) for family matching."""
        # Inference profile IDs look like "us.anthropic.claude-..." or "global.anthropic.claude-..."
        # Strip the region prefix so family matching works the same as bare model IDs.
        for prefix in ("us.", "global.", "eu.", "ap."):
            if model_id.startswith(prefix):
                return model_id[len(prefix):]
        return model_id

    def _build_request_body(
        self, model_id: str, payload: dict[str, Any]
    ) -> dict[str, Any]:
        """Build the correct request body shape for the given model family.

        Each model family on Bedrock expects a different payload schema.
        This dispatcher routes to the appropriate builder.
        """
        prompt = payload.get("prompt", "")
        max_tokens = payload.get("max_tokens", 4096)
        temperature = payload.get("temperature", 0.0)

        # Normalize to strip inference profile prefixes
        normalized = self._normalize_model_id(model_id)

        if normalized.startswith("anthropic."):
            # Check if this is an extended thinking variant
            if "thinking" in model_id.lower() or model_id in self._THINKING_MODELS:
                return self._build_anthropic_thinking_body(prompt, max_tokens, temperature)
            return self._build_anthropic_body(prompt, max_tokens, temperature)
        if normalized.startswith("amazon.nova"):
            return self._build_amazon_nova_body(prompt, max_tokens, temperature)
        if normalized.startswith("meta."):
            return self._build_meta_llama_body(prompt, max_tokens, temperature)
        if normalized.startswith("deepseek."):
            return self._build_deepseek_body(prompt, max_tokens, temperature)
        if normalized.startswith("mistral."):
            return self._build_mistral_body(prompt, max_tokens, temperature)
        if normalized.startswith("qwen."):
            return self._build_qwen_body(prompt, max_tokens, temperature)
        if normalized.startswith("openai."):
            return self._build_openai_body(prompt, max_tokens, temperature)
        if normalized.startswith("google."):
            return self._build_google_body(prompt, max_tokens, temperature)
        if normalized.startswith("moonshotai."):
            return self._build_moonshotai_body(prompt, max_tokens, temperature)

        # Fallback — generic messages-style body
        logger.warning("Unknown model family for %s, using generic body", model_id)
        return self._build_anthropic_body(prompt, max_tokens, temperature)

    # -- Anthropic (Claude) ------------------------------------------------
    @staticmethod
    def _build_anthropic_body(
        prompt: str, max_tokens: int, temperature: float
    ) -> dict[str, Any]:
        return {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": max_tokens,
            "temperature": temperature,
            "messages": [{"role": "user", "content": prompt}],
        }


    @staticmethod
    def _build_anthropic_thinking_body(
        prompt: str, max_tokens: int, temperature: float
    ) -> dict[str, Any]:
        """Build request body for Anthropic models with extended thinking enabled.

        Note: temperature must be 1 when thinking is enabled (Anthropic requirement).
        budget_tokens controls how much thinking the model can do.
        """
        return {
            "anthropic_version": "bedrock-2023-05-31",
            "max_tokens": 16000,
            "temperature": 1,
            "thinking": {
                "type": "enabled",
                "budget_tokens": 10000,
            },
            "messages": [{"role": "user", "content": prompt}],
        }


    # -- Amazon Nova -------------------------------------------------------
    @staticmethod
    def _build_amazon_nova_body(
        prompt: str, max_tokens: int, temperature: float
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {
                "temperature": temperature,
            },
        }
        return body

    # -- Meta Llama --------------------------------------------------------
    @staticmethod
    def _build_meta_llama_body(
        prompt: str, max_tokens: int, temperature: float
    ) -> dict[str, Any]:
        return {
            "prompt": prompt,
            "max_gen_len": max_tokens,
            "temperature": temperature,
        }

    # -- DeepSeek ----------------------------------------------------------
    @staticmethod
    def _build_deepseek_body(
        prompt: str, max_tokens: int, temperature: float
    ) -> dict[str, Any]:
        return {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

    # -- Mistral -----------------------------------------------------------
    @staticmethod
    def _build_mistral_body(
        prompt: str, max_tokens: int, temperature: float
    ) -> dict[str, Any]:
        return {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

    # -- Qwen --------------------------------------------------------------
    @staticmethod
    def _build_qwen_body(
        prompt: str, max_tokens: int, temperature: float
    ) -> dict[str, Any]:
        return {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }


    @staticmethod
    def _build_openai_body(
        prompt: str, max_tokens: int, temperature: float
    ) -> dict[str, Any]:
        return {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

    @staticmethod
    def _build_google_body(
        prompt: str, max_tokens: int, temperature: float
    ) -> dict[str, Any]:
        return {
            "prompt": f"<start_of_turn>user\n{prompt}<end_of_turn>\n<start_of_turn>model\n",
            "max_tokens": max_tokens,
            "temperature": temperature,
        }

    @staticmethod
    def _build_moonshotai_body(
        prompt: str, max_tokens: int, temperature: float
    ) -> dict[str, Any]:
        return {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": temperature,
        }


    # ------------------------------------------- stream chunk merging
    def _merge_stream_chunks(
        self, model_id: str, chunks: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Merge streamed response chunks into a single response body.

        Different model families stream differently:
        - Anthropic: each chunk has a type (content_block_delta, etc.)
        - Others: typically each chunk has a choices array with delta
        """
        normalized = self._normalize_model_id(model_id)

        if normalized.startswith("anthropic."):
            # Anthropic streams content_block_delta events with text deltas
            text_parts: list[str] = []
            for chunk in chunks:
                ctype = chunk.get("type", "")
                if ctype == "content_block_delta":
                    delta = chunk.get("delta", {})
                    if delta.get("type") == "text_delta":
                        text_parts.append(delta.get("text", ""))
            return {"content": [{"type": "text", "text": "".join(text_parts)}]}

        if normalized.startswith("amazon.nova"):
            text_parts = []
            for chunk in chunks:
                output = chunk.get("contentBlockDelta", {})
                delta = output.get("delta", {})
                if "text" in delta:
                    text_parts.append(delta["text"])
            return {"output": {"message": {"content": [{"text": "".join(text_parts)}]}}}

        # For other models (meta, deepseek, mistral, qwen, openai, google, moonshotai)
        # collect text from choices[0].delta.content or similar
        text_parts = []
        for chunk in chunks:
            choices = chunk.get("choices", [])
            if choices:
                delta = choices[0].get("delta", {})
                # Also check 'message' (DeepSeek R1 uses message not delta)
                if not delta:
                    delta = choices[0].get("message", {})
                content = delta.get("content", "")
                if content:
                    text_parts.append(content)
                # DeepSeek R1 puts output in reasoning_content
                reasoning = delta.get("reasoning_content", "")
                if reasoning and not content:
                    text_parts.append(reasoning)
                # DeepSeek R1 may put content in 'text' field
                text_field = delta.get("text", "")
                if text_field and not content and not reasoning:
                    text_parts.append(text_field)
            # Some models put text at top level
            if "text" in chunk and not choices:
                text_parts.append(chunk["text"])
            # Google Gemma streaming: outputs[0].text
            outputs = chunk.get("outputs", [])
            if outputs:
                t = outputs[0].get("text", "")
                if t:
                    text_parts.append(t)
            # Meta Llama streaming
            gen = chunk.get("generation", "")
            if gen:
                text_parts.append(gen)
            # Google streaming
            candidates = chunk.get("candidates", [])
            if candidates:
                parts = candidates[0].get("content", {}).get("parts", [])
                for p in parts:
                    if "text" in p:
                        text_parts.append(p["text"])

        merged_text = "".join(text_parts)
        if not merged_text and chunks:
            # Log first chunk for debugging empty responses
            logger.warning(
                "Empty merged text for model %s. First chunk keys: %s. "
                "Sample chunk: %s",
                model_id,
                list(chunks[0].keys()) if chunks else "none",
                str(chunks[0])[:500] if chunks else "none",
            )
        # Return in a format _extract_response_text can handle
        if normalized.startswith("meta."):
            return {"generation": merged_text}
        if normalized.startswith("google."):
            return {"outputs": [{"text": merged_text}]}
        # Default: choices format (deepseek, mistral, qwen, openai, moonshotai)
        return {"choices": [{"message": {"content": merged_text}}]}

    # ------------------------------------------- response text extraction
    def _extract_response_text(
        self, model_id: str, response_body: dict[str, Any]
    ) -> str:
        """Extract only the final text completion from the model response.

        No reasoning/thinking tokens are captured — only the final output.
        """
        normalized = self._normalize_model_id(model_id)
        try:
            if normalized.startswith("anthropic."):
                # Anthropic Messages API: content is a list of blocks
                content_blocks = response_body.get("content", [])
                # Filter to only text blocks (skip thinking blocks)
                text_parts = [
                    block["text"]
                    for block in content_blocks
                    if block.get("type") == "text" and "text" in block
                ]
                return "\n".join(text_parts)

            if normalized.startswith("amazon.nova"):
                # Nova response: output.message.content[].text
                output = response_body.get("output", {})
                message = output.get("message", {})
                content_blocks = message.get("content", [])
                text_parts = [
                    block["text"]
                    for block in content_blocks
                    if "text" in block
                ]
                return "\n".join(text_parts)

            if normalized.startswith("meta."):
                # Meta Llama: generation field
                return response_body.get("generation", "")

            if normalized.startswith("deepseek."):
                # DeepSeek: choices[0].message.content
                choices = response_body.get("choices", [])
                if choices:
                    content = choices[0].get("message", {}).get("content")
                    return content if content is not None else ""
                return ""

            if normalized.startswith("mistral."):
                # Mistral: choices[0].message.content
                choices = response_body.get("choices", [])
                if choices:
                    return choices[0].get("message", {}).get("content", "")
                return ""

            if normalized.startswith("qwen."):
                # Qwen: choices[0].message.content
                choices = response_body.get("choices", [])
                if choices:
                    return choices[0].get("message", {}).get("content", "")
                return ""

            if normalized.startswith("openai."):
                # OpenAI GPT OSS: choices[0].message.content
                choices = response_body.get("choices", [])
                if choices:
                    return choices[0].get("message", {}).get("content", "")
                return ""

            if normalized.startswith("google."):
                # Google Gemma on Bedrock: outputs[0].text
                outputs = response_body.get("outputs", [])
                if outputs:
                    return outputs[0].get("text", "")
                return ""

            if normalized.startswith("moonshotai."):
                # Moonshot Kimi: choices[0].message.content
                choices = response_body.get("choices", [])
                if choices:
                    return choices[0].get("message", {}).get("content", "")
                return ""

            # Fallback — try common patterns
            logger.warning("Unknown response format for model %s", model_id)
            if "content" in response_body:
                return str(response_body["content"])
            return str(response_body)

        except (KeyError, IndexError, TypeError) as exc:
            logger.error(
                "Failed to parse response from model %s: %s. "
                "Raw body: %s",
                model_id,
                exc,
                response_body,
            )
            return "INVOCATION_FAILED"

    # ------------------------------------------- raw output persistence
    def _persist_raw_output(self, model_id: str, response_text: str) -> None:
        """Write raw response text to disk immediately after invocation.

        Path: ``{run_dir}/raw_outputs/{model_id}/{pillar}_{difficulty}.txt``
        """
        # Sanitise model_id for use as a directory name (replace colons, etc.)
        safe_model_id = model_id.replace(":", "_").replace("/", "_")
        model_dir = os.path.join(self.run_dir, "raw_outputs", safe_model_id)
        os.makedirs(model_dir, exist_ok=True)

        filename = f"{self._current_pillar}_{self._current_difficulty}.txt"
        filepath = os.path.join(model_dir, filename)

        try:
            with open(filepath, "w", encoding="utf-8") as f:
                f.write(response_text)
            logger.info("Persisted raw output to %s", filepath)
        except OSError as exc:
            logger.error(
                "Failed to persist raw output for model %s to %s: %s",
                model_id,
                filepath,
                exc,
            )

    # ------------------------------------------- context setters
    def set_current_context(self, pillar: str, difficulty: str) -> None:
        """Set the current pillar and difficulty for file persistence paths."""
        self._current_pillar = pillar
        self._current_difficulty = difficulty

    # ------------------------------------------- orchestration methods

    def _get_all_pillars(self) -> list[BasePillar]:
        """Return instances of Pillar 2 and Pillar 3."""
        return [
            Pillar2_EntityStability(),
            Pillar3_LongContext(),
        ]

    def run_benchmark(self) -> None:
        """Execute all pillars × difficulties × technicians sequentially.

        1. Writes run metadata at the start.
        2. Iterates every pillar × difficulty combination.
        3. For each combination, calls ``run_pillar`` which handles
           challenge generation, technician invocation, evaluation, and logging.

        Requirements: 1.6, 9.1, 9.2, 9.3, 9.4, 12.5
        """
        store = ChallengeMaterialStore(self.run_dir)
        response_logger = ResponseLogger(
            os.path.join(self.run_dir, "responses.json")
        )

        pillars = self._get_all_pillars()

        # Write run metadata at start (Req 12.5)
        metadata = RunMetadata(
            run_id=self.run_id,
            timestamp=self.start_time,
            models_tested=list(self.TECHNICIAN_MODELS),
            pillars=[p.name for p in pillars],
            difficulty_levels=list(self.DIFFICULTY_LEVELS),
            run_dir=self.run_dir,
        )
        store.save_run_metadata(metadata)

        for pillar in pillars:
            # Pillar 3 uses its own escalating benchmark orchestration
            if hasattr(pillar, "run_escalating_benchmark"):
                logger.info(
                    "Running %s with escalating context lengths",
                    pillar.name,
                )
                pillar.run_escalating_benchmark(
                    self,
                    store=store,
                    response_logger=response_logger,
                )
                continue

            for difficulty in self.DIFFICULTY_LEVELS:
                logger.info(
                    "Running %s at difficulty %s", pillar.name, difficulty
                )
                self.run_pillar(
                    pillar,
                    difficulty,
                    store=store,
                    response_logger=response_logger,
                )

        response_logger.flush()
        logger.info("Benchmark run %s complete.", self.run_id)

    def run_pillar(
        self,
        pillar: BasePillar,
        difficulty: str,
        *,
        store: ChallengeMaterialStore | None = None,
        response_logger: ResponseLogger | None = None,
    ) -> list[TestResult]:
        """Run a single pillar at a given difficulty for all technicians.

        1. Generate challenge material via the Auditor (with retry on failure).
        2. Serialize the challenge via ChallengeMaterialStore.
        3. For each Technician model:
           a. Check context window for Pillar 3.
           b. Invoke the Technician with the challenge prompt.
           c. Evaluate the response via the Auditor.
           d. Log the result via ResponseLogger.
           e. Serialize the result via ChallengeMaterialStore.

        Handles Auditor generation failures: logs raw response, retries once
        with a clarified prompt, skips on second failure with GENERATION_FAILED.

        Requirements: 1.6, 9.1, 9.2, 9.3, 9.4, 12.1, 12.2, 12.3
        """
        if store is None:
            store = ChallengeMaterialStore(self.run_dir)
        if response_logger is None:
            response_logger = ResponseLogger(
                os.path.join(self.run_dir, "responses.json")
            )

        self.set_current_context(pillar.name, difficulty)

        # --- Step 1: Generate challenge material (with retry) ---
        challenge = self._generate_challenge_with_retry(pillar, difficulty)

        if challenge is None:
            # Both attempts failed — log GENERATION_FAILED and skip
            logger.error(
                "Skipping %s at %s: GENERATION_FAILED after retry.",
                pillar.name,
                difficulty,
            )
            failed_entry = LogEntry(
                timestamp=datetime.now(timezone.utc).isoformat(),
                model_id=self.AUDITOR_MODEL,
                pillar=pillar.name,
                difficulty=difficulty,
                run_id=self.run_id,
                response_text="",
                fidelity_score=-1.0,
                failure_flags=["GENERATION_FAILED"],
            )
            response_logger.log(failed_entry)
            response_logger.flush()
            return []

        # --- Step 2: Serialize challenge material (Req 12.1) ---
        try:
            store.save(challenge)
        except RuntimeError as exc:
            logger.error("Failed to serialize challenge: %s", exc)

        # --- Step 3: Invoke each Technician ---
        results: list[TestResult] = []

        for model_id in self.TECHNICIAN_MODELS:
            self.set_current_context(pillar.name, difficulty)

            # Pillar 3 context window check
            if hasattr(pillar, "check_context_window"):
                if not pillar.check_context_window(model_id, challenge):
                    logger.warning(
                        "CONTEXT_EXCEEDED for model %s on %s %s — skipping.",
                        model_id,
                        pillar.name,
                        difficulty,
                    )
                    ctx_result = pillar.make_context_exceeded_result(
                        challenge, model_id
                    )
                    results.append(ctx_result)
                    try:
                        store.save_response(ctx_result)
                    except RuntimeError as exc:
                        logger.error("Failed to serialize result: %s", exc)
                    continue

            # Invoke the Technician
            tech_response = self.invoke_model(
                model_id=model_id,
                payload={"prompt": challenge.prompt},
                persist=True,
            )

            if tech_response == "INVOCATION_FAILED":
                # Record a failed result
                failed_result = TestResult(
                    run_id=self.run_id,
                    challenge_id=challenge.challenge_id,
                    model_id=model_id,
                    pillar=pillar.name,
                    difficulty=challenge.difficulty,
                    fidelity_score=-1.0,
                    raw_response="",
                    failure_flags=[FailureFlag.INVOCATION_FAILED],
                    token_count=len(challenge.prompt),
                )
                results.append(failed_result)
                self._log_result(
                    response_logger, failed_result, model_id, pillar.name, difficulty
                )
                try:
                    store.save_response(failed_result)
                except RuntimeError as exc:
                    logger.error("Failed to serialize result: %s", exc)
                continue

            # Evaluate the response via the Auditor
            test_result = pillar.evaluate_response(
                self, challenge, tech_response
            )
            # Fill in model_id (pillar implementations leave it empty)
            test_result.model_id = model_id

            results.append(test_result)

            # Log via ResponseLogger (Req 10.1–10.3)
            self._log_result(
                response_logger, test_result, model_id, pillar.name, difficulty
            )

            # Serialize result (Req 12.2)
            try:
                store.save_response(test_result)
            except RuntimeError as exc:
                logger.error("Failed to serialize result: %s", exc)

        response_logger.flush()
        return results

    def replay_from_directory(self, previous_run_dir: str) -> None:
        """Load serialized Challenge_Materials and re-run technician evaluation only.

        Skips Auditor generation — loads challenges from a previous run's
        serialized JSON files and re-evaluates each Technician against them.

        Requirements: 12.3
        """
        prev_store = ChallengeMaterialStore(previous_run_dir)
        store = ChallengeMaterialStore(self.run_dir)
        response_logger = ResponseLogger(
            os.path.join(self.run_dir, "responses.json")
        )

        pillars = self._get_all_pillars()

        # Write run metadata for the replay run (Req 12.5)
        metadata = RunMetadata(
            run_id=self.run_id,
            timestamp=self.start_time,
            models_tested=list(self.TECHNICIAN_MODELS),
            pillars=[p.name for p in pillars],
            difficulty_levels=list(self.DIFFICULTY_LEVELS),
            run_dir=self.run_dir,
        )
        store.save_run_metadata(metadata)

        for pillar in pillars:
            for difficulty in self.DIFFICULTY_LEVELS:
                self.set_current_context(pillar.name, difficulty)

                # Load challenge from previous run
                challenge = prev_store.load(pillar.name, difficulty)
                if challenge is None:
                    logger.warning(
                        "No challenge found for %s %s in %s — skipping.",
                        pillar.name,
                        difficulty,
                        previous_run_dir,
                    )
                    continue

                # Update run_id to current run
                challenge.run_id = self.run_id

                # Re-run technician evaluation (same as run_pillar step 3)
                for model_id in self.TECHNICIAN_MODELS:
                    self.set_current_context(pillar.name, difficulty)

                    # Pillar 3 context window check
                    if hasattr(pillar, "check_context_window"):
                        if not pillar.check_context_window(model_id, challenge):
                            logger.warning(
                                "CONTEXT_EXCEEDED for model %s on %s %s — skipping.",
                                model_id,
                                pillar.name,
                                difficulty,
                            )
                            ctx_result = pillar.make_context_exceeded_result(
                                challenge, model_id
                            )
                            try:
                                store.save_response(ctx_result)
                            except RuntimeError as exc:
                                logger.error(
                                    "Failed to serialize result: %s", exc
                                )
                            continue

                    tech_response = self.invoke_model(
                        model_id=model_id,
                        payload={"prompt": challenge.prompt},
                        persist=True,
                    )

                    if tech_response == "INVOCATION_FAILED":
                        failed_result = TestResult(
                            run_id=self.run_id,
                            challenge_id=challenge.challenge_id,
                            model_id=model_id,
                            pillar=pillar.name,
                            difficulty=challenge.difficulty,
                            fidelity_score=-1.0,
                            raw_response="",
                            failure_flags=[FailureFlag.INVOCATION_FAILED],
                            token_count=len(challenge.prompt),
                        )
                        self._log_result(
                            response_logger,
                            failed_result,
                            model_id,
                            pillar.name,
                            difficulty,
                        )
                        try:
                            store.save_response(failed_result)
                        except RuntimeError as exc:
                            logger.error(
                                "Failed to serialize result: %s", exc
                            )
                        continue

                    test_result = pillar.evaluate_response(
                        self, challenge, tech_response
                    )
                    test_result.model_id = model_id

                    self._log_result(
                        response_logger,
                        test_result,
                        model_id,
                        pillar.name,
                        difficulty,
                    )
                    try:
                        store.save_response(test_result)
                    except RuntimeError as exc:
                        logger.error("Failed to serialize result: %s", exc)

        response_logger.flush()
        logger.info("Replay run %s complete.", self.run_id)

    # ------------------------------------------- orchestration helpers

    def _generate_challenge_with_retry(
        self, pillar: BasePillar, difficulty: str
    ) -> "ChallengeMaterial | None":
        """Generate challenge material with one retry on failure.

        On first failure: logs the raw Auditor response and retries once.
        On second failure: returns None (caller should log GENERATION_FAILED).
        """
        for attempt in range(2):
            try:
                challenge = pillar.generate_challenge(self, difficulty)

                # Check if generation actually failed (metadata flag)
                if challenge.metadata.get("generation_failed"):
                    raw_info = challenge.metadata.get("parse_error", "unknown")
                    logger.warning(
                        "Auditor generation failed for %s %s (attempt %d/2): %s",
                        pillar.name,
                        difficulty,
                        attempt + 1,
                        raw_info,
                    )
                    if attempt == 0:
                        logger.info(
                            "Retrying challenge generation for %s %s "
                            "with clarified prompt...",
                            pillar.name,
                            difficulty,
                        )
                        continue
                    return None

                # Successful generation
                challenge.run_id = self.run_id
                return challenge

            except Exception as exc:  # noqa: BLE001
                logger.error(
                    "Exception during challenge generation for %s %s "
                    "(attempt %d/2): %s",
                    pillar.name,
                    difficulty,
                    attempt + 1,
                    exc,
                )
                if attempt == 0:
                    continue
                return None

        return None

    @staticmethod
    def _log_result(
        response_logger: ResponseLogger,
        result: TestResult,
        model_id: str,
        pillar_name: str,
        difficulty: str,
    ) -> None:
        """Create a LogEntry from a TestResult and log it."""
        entry = LogEntry(
            timestamp=datetime.now(timezone.utc).isoformat(),
            model_id=model_id,
            pillar=pillar_name,
            difficulty=difficulty,
            run_id=result.run_id,
            response_text=result.raw_response,
            fidelity_score=result.fidelity_score,
            failure_flags=[f.value for f in result.failure_flags],
        )
        response_logger.log(entry)
