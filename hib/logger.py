"""ResponseLogger: buffered structured JSON logging for HIB benchmark results.

Captures final response text and metadata for each model invocation,
annotates entries with failure classification when Fidelity_Score < 1.0,
and persists to a structured JSON file with retry-on-failure semantics.

Requirements: 10.1, 10.2, 10.3, 10.4
"""

from __future__ import annotations

import json
import logging
import sys
from dataclasses import asdict
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from hib.models import LogEntry

logger = logging.getLogger(__name__)

# Known failure flags that should be present when fidelity < 1.0
_KNOWN_FAILURE_FLAGS = {
    "TRAINING_BIAS_LEAKAGE",
    "IDENTITY_MISMATCH",
    "CONTEXT_CONFUSION",
    "QUALITY_DEGRADATION",
    "FACT_LOSS",
    "OPERATOR_SUBSTITUTION",
    "INVOCATION_FAILED",
}


class ResponseLogger:
    """Buffered logger that writes LogEntry objects to a structured JSON file.

    Entries are buffered in memory via ``log()`` and flushed to disk via
    ``flush()``.  The output file contains a JSON array of serialised
    LogEntry dicts — one element per model-pillar-difficulty-run combination.

    If a ``flush()`` encounters a file I/O error the entries remain in the
    buffer, a single retry is attempted, and on second failure the error is
    logged to *stderr* so the benchmark run can continue.
    """

    def __init__(self, output_path: str) -> None:
        self._output_path = output_path
        self._buffer: list[dict] = []

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def log(self, entry: "LogEntry") -> None:
        """Buffer a single LogEntry for later flushing.

        If ``fidelity_score < 1.0`` and the entry carries no failure flags,
        a generic ``"UNCLASSIFIED_FAILURE"`` flag is annotated so that every
        sub-perfect entry is traceable (Req 10.3).
        """
        entry_dict = asdict(entry)

        # Req 10.3 — annotate with failure classification when score < 1.0
        if entry.fidelity_score < 1.0 and not entry.failure_flags:
            entry_dict["failure_flags"] = ["UNCLASSIFIED_FAILURE"]

        self._buffer.append(entry_dict)

    def flush(self) -> None:
        """Write all buffered entries to the JSON output file.

        Reads any existing entries already on disk, merges the buffer, and
        writes the combined list back.  On I/O failure the buffer is kept
        and one retry is attempted; if the retry also fails the error is
        logged to stderr and the buffer is preserved for a future flush.
        """
        if not self._buffer:
            return

        entries_to_write = list(self._buffer)

        for attempt in range(2):  # initial + 1 retry
            try:
                existing = self._read_existing()
                existing.extend(entries_to_write)
                self._write(existing)
                # Success — clear the buffer
                self._buffer = [
                    e for e in self._buffer if e not in entries_to_write
                ]
                return
            except OSError as exc:
                if attempt == 0:
                    logger.warning(
                        "I/O error writing to %s, retrying: %s",
                        self._output_path,
                        exc,
                    )
                else:
                    # Second failure — log to stderr, keep buffer
                    print(
                        f"ResponseLogger: failed to write to "
                        f"{self._output_path} after retry: {exc}",
                        file=sys.stderr,
                    )

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _read_existing(self) -> list[dict]:
        """Read the current contents of the output file, or return []."""
        try:
            with open(self._output_path, "r", encoding="utf-8") as fh:
                data = json.load(fh)
                if isinstance(data, list):
                    return data
                return []
        except (FileNotFoundError, json.JSONDecodeError):
            return []

    def _write(self, entries: list[dict]) -> None:
        """Atomically-ish write *entries* as a JSON array to the output file."""
        with open(self._output_path, "w", encoding="utf-8") as fh:
            json.dump(entries, fh, indent=2, ensure_ascii=False)
