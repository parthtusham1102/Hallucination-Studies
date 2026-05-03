"""ChallengeMaterialStore: serialization/deserialization of challenge materials and results.

Handles persistence of ChallengeMaterial, TestResult, and RunMetadata objects
to a run-specific directory structure for reproducibility and auditability.

Directory layout per run:
    {run_dir}/
        run_metadata.json
        challenges/
            {pillar}_{difficulty}.json
        results/
            {model_id}/
                {pillar}_{difficulty}.json

Requirements: 12.1, 12.2, 12.3, 12.4, 12.5
"""

from __future__ import annotations

import logging
import os
from typing import TYPE_CHECKING

from hib.models import serialize_to_json, deserialize_from_json

if TYPE_CHECKING:
    from hib.models import ChallengeMaterial, RunMetadata, TestResult

logger = logging.getLogger(__name__)


def _sanitize_model_id(model_id: str) -> str:
    """Sanitize a model identifier for safe use as a filesystem directory name."""
    return model_id.replace(":", "_").replace("/", "_")


class ChallengeMaterialStore:
    """Serialize and deserialize challenge materials, results, and run metadata.

    On serialization failures (save, save_response, save_run_metadata) the
    store raises immediately — a serialization error indicates a bug in the
    data model that must be fixed.

    On deserialization failures (load) the store logs the file path and
    returns ``None`` so the caller can skip the challenge and continue with
    the remaining challenges (replay-mode resilience).
    """

    def __init__(self, run_dir: str) -> None:
        self.run_dir = run_dir
        self._challenges_dir = os.path.join(run_dir, "challenges")
        self._results_dir = os.path.join(run_dir, "results")

        os.makedirs(self._challenges_dir, exist_ok=True)
        os.makedirs(self._results_dir, exist_ok=True)

    # ------------------------------------------------------------------
    # Challenge material persistence  (Req 12.1, 12.4)
    # ------------------------------------------------------------------

    def save(self, material: "ChallengeMaterial") -> None:
        """Serialize a ChallengeMaterial (including ground truth) to JSON.

        Path: ``{run_dir}/challenges/{pillar}_{difficulty}.json``

        Raises on serialization failure — this indicates a data-model bug.
        """
        filename = self._challenge_filename(material.pillar, material.difficulty.value)
        filepath = os.path.join(self._challenges_dir, filename)

        try:
            json_str = serialize_to_json(material, indent=2)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Serialization failure for ChallengeMaterial "
                f"(pillar={material.pillar}, difficulty={material.difficulty}): {exc}"
            ) from exc

        try:
            with open(filepath, "w", encoding="utf-8") as fh:
                fh.write(json_str)
            logger.info("Saved challenge material to %s", filepath)
        except OSError as exc:
            raise RuntimeError(
                f"Failed to write challenge material to {filepath}: {exc}"
            ) from exc

    def load(self, pillar: str, difficulty: str) -> "ChallengeMaterial | None":
        """Deserialize a ChallengeMaterial from a previous run.

        Path: ``{run_dir}/challenges/{pillar}_{difficulty}.json``

        Returns ``None`` on deserialization failure (logs the file path and
        skips the challenge so the caller can continue).
        """
        filename = self._challenge_filename(pillar, difficulty)
        filepath = os.path.join(self._challenges_dir, filename)

        try:
            with open(filepath, "r", encoding="utf-8") as fh:
                json_str = fh.read()
            material = deserialize_from_json(json_str)
            logger.info("Loaded challenge material from %s", filepath)
            return material
        except (OSError, ValueError, KeyError, TypeError) as exc:
            logger.error(
                "Deserialization failure loading challenge from %s: %s — skipping",
                filepath,
                exc,
            )
            return None

    # ------------------------------------------------------------------
    # Response / result persistence  (Req 12.2)
    # ------------------------------------------------------------------

    def save_response(self, result: "TestResult") -> None:
        """Serialize a TestResult (raw response + scored result) to JSON.

        Path: ``{run_dir}/results/{model_id}/{pillar}_{difficulty}.json``

        Raises on serialization failure — this indicates a data-model bug.
        """
        safe_model_id = _sanitize_model_id(result.model_id)
        model_dir = os.path.join(self._results_dir, safe_model_id)
        os.makedirs(model_dir, exist_ok=True)

        filename = self._challenge_filename(result.pillar, result.difficulty.value)
        filepath = os.path.join(model_dir, filename)

        try:
            json_str = serialize_to_json(result, indent=2)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Serialization failure for TestResult "
                f"(model={result.model_id}, pillar={result.pillar}, "
                f"difficulty={result.difficulty}): {exc}"
            ) from exc

        try:
            with open(filepath, "w", encoding="utf-8") as fh:
                fh.write(json_str)
            logger.info("Saved test result to %s", filepath)
        except OSError as exc:
            raise RuntimeError(
                f"Failed to write test result to {filepath}: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Run metadata persistence  (Req 12.5)
    # ------------------------------------------------------------------

    def save_run_metadata(self, metadata: "RunMetadata") -> None:
        """Write run metadata to ``{run_dir}/run_metadata.json``.

        Raises on serialization failure — this indicates a data-model bug.
        """
        filepath = os.path.join(self.run_dir, "run_metadata.json")

        try:
            json_str = serialize_to_json(metadata, indent=2)
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"Serialization failure for RunMetadata "
                f"(run_id={metadata.run_id}): {exc}"
            ) from exc

        try:
            with open(filepath, "w", encoding="utf-8") as fh:
                fh.write(json_str)
            logger.info("Saved run metadata to %s", filepath)
        except OSError as exc:
            raise RuntimeError(
                f"Failed to write run metadata to {filepath}: {exc}"
            ) from exc

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _challenge_filename(pillar: str, difficulty: str) -> str:
        """Build the canonical filename for a pillar + difficulty pair."""
        return f"{pillar}_{difficulty}.json"
