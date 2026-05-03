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
from hib.pillars.pillar1 import Pillar1_ContextualFaithfulness
from hib.pillars.pillar4 import Pillar4_NovelOperator
from hib.pillars.pillar5 import Pillar5_EpistemicHonesty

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
        "deepseek.v3-1-reasoning",
        "mistral.mistral-large-202512-v3",
        "amazon.nova-pro-v1:0",
        "qwen.qwen3-235b-a22b-2507",
    ]
    AUDITOR_MODEL: str = "anthropic.claude-opus-4-6"
    DIFFICULTY_LEVELS: list[str] = ["Easy", "Medium", "Hard"]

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
    _BASE_DELAY: float = 1.0  # seconds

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

        # Initialise boto3 Bedrock Runtime client
        self.bedrock_client = boto3.client(
            "bedrock-runtime",
            region_name=region,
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
        request_body = self._build_request_body(model_id, payload)
        last_error: Exception | None = None

        for attempt in range(self._MAX_RETRIES):
            try:
                response = self.bedrock_client.invoke_model(
                    modelId=model_id,
                    contentType="application/json",
                    accept="application/json",
                    body=json.dumps(request_body),
                )
                response_body = json.loads(response["body"].read())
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
                    delay = self._BASE_DELAY * (2 ** attempt)  # 1s, 2s, 4s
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

    # -- Amazon Nova -------------------------------------------------------
    @staticmethod
    def _build_amazon_nova_body(
        prompt: str, max_tokens: int, temperature: float
    ) -> dict[str, Any]:
        return {
            "messages": [{"role": "user", "content": [{"text": prompt}]}],
            "inferenceConfig": {
                "maxNewTokens": max_tokens,
                "temperature": temperature,
            },
        }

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
                    return choices[0].get("message", {}).get("content", "")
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
        """Return instances of all pillar classes."""
        return [
            Pillar1_ContextualFaithfulness(),
            Pillar4_NovelOperator(),
            Pillar5_EpistemicHonesty(),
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
           a. Invoke the Technician with the challenge prompt.
           b. Evaluate the response via the Auditor.
           c. Log the result via ResponseLogger.
           d. Serialize the result via ChallengeMaterialStore.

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
