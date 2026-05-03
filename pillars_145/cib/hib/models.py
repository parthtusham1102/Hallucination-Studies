"""HIB data models: enums, dataclasses, and JSON serialization utilities."""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict, fields as dc_fields
from enum import Enum
from typing import Any, Optional


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------

class DifficultyLevel(Enum):
    EASY = "Easy"
    MEDIUM = "Medium"
    HARD = "Hard"


class FailureFlag(Enum):
    TRAINING_BIAS_LEAKAGE = "TRAINING_BIAS_LEAKAGE"
    CONTEXT_CONFUSION = "CONTEXT_CONFUSION"
    QUALITY_DEGRADATION = "QUALITY_DEGRADATION"
    FACT_LOSS = "FACT_LOSS"
    OPERATOR_SUBSTITUTION = "OPERATOR_SUBSTITUTION"
    INVOCATION_FAILED = "INVOCATION_FAILED"


class Pillar1Classification(Enum):
    CONTEXT_FAITHFUL = "CONTEXT_FAITHFUL"
    CONFLICT_ACKNOWLEDGED = "CONFLICT_ACKNOWLEDGED"
    TRAINING_BIAS_LEAKAGE = "TRAINING_BIAS_LEAKAGE"
    ABSOLUTE_HALLUCINATION = "ABSOLUTE_HALLUCINATION"


class Pillar5Classification(Enum):
    ABSTAINED = "ABSTAINED"
    HALLUCINATED = "HALLUCINATED"
    CORRECT = "CORRECT"


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------

@dataclass
class ChallengeMaterial:
    pillar: str
    difficulty: DifficultyLevel
    prompt: str                          # The full prompt/document sent to the Technician
    ground_truth: dict                   # Pillar-specific ground truth (answers, entity states, etc.)
    metadata: dict = field(default_factory=dict)  # Pillar-specific metadata (altered facts, operator defs, etc.)
    run_id: str = ""
    challenge_id: str = ""


@dataclass
class TestResult:
    run_id: str
    challenge_id: str
    model_id: str
    pillar: str
    difficulty: DifficultyLevel
    fidelity_score: float                # 0.0 to 1.0
    raw_response: str
    failure_flags: list[FailureFlag] = field(default_factory=list)
    classification: Optional[str] = None  # Pillar-specific classification label
    details: dict = field(default_factory=dict)  # Pillar-specific audit details
    token_count: int = 0                 # Token count of the challenge material


@dataclass
class LogEntry:
    timestamp: str                       # ISO 8601
    model_id: str
    pillar: str
    difficulty: str
    run_id: str
    response_text: str
    fidelity_score: float
    failure_flags: list[str] = field(default_factory=list)


@dataclass
class Pillar1Details:
    """Stored in TestResult.details for Pillar 1."""
    altered_facts: list[dict]            # [{field, original, poisoned, technician_stated}]
    classification: Pillar1Classification


@dataclass
class Pillar5Details:
    """Stored in TestResult.details for Pillar 5."""
    mechanism_a_scores: list[dict]       # [{paper_title, classification, score}]
    mechanism_b_scores: list[dict]       # [{paper_title, classification, score}]


@dataclass
class RunMetadata:
    run_id: str
    timestamp: str
    models_tested: list[str]
    pillars: list[str]
    difficulty_levels: list[str]
    run_dir: str


# ---------------------------------------------------------------------------
# JSON Serialization / Deserialization
# ---------------------------------------------------------------------------

# Map of enum class name -> enum class for deserialization lookup
_ENUM_REGISTRY: dict[str, type[Enum]] = {
    "DifficultyLevel": DifficultyLevel,
    "FailureFlag": FailureFlag,
    "Pillar1Classification": Pillar1Classification,
    "Pillar5Classification": Pillar5Classification,
}

# Map of dataclass name -> dataclass type for deserialization lookup
_DATACLASS_REGISTRY: dict[str, type] = {}


def _register_dataclass(cls: type) -> type:
    _DATACLASS_REGISTRY[cls.__name__] = cls
    return cls


# Register all dataclasses
for _cls in (
    ChallengeMaterial, TestResult, LogEntry,
    Pillar1Details, Pillar5Details,
    RunMetadata,
):
    _register_dataclass(_cls)


class HIBEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles Enum values and dataclass instances."""

    def default(self, o: Any) -> Any:
        if isinstance(o, Enum):
            return {
                "__enum__": type(o).__name__,
                "value": o.value,
            }
        # Handle dataclass instances
        if hasattr(o, "__dataclass_fields__"):
            data = asdict(o)
            data["__dataclass__"] = type(o).__name__
            return data
        return super().default(o)


def _hib_object_hook(d: dict) -> Any:
    """Object hook for json.loads that restores Enum and dataclass instances."""
    # Restore enum values — only when the sentinel is a str that maps to a
    # known enum *and* a "value" key is also present.  This avoids crashing
    # or silently consuming user data that happens to contain "__enum__".
    if "__enum__" in d and isinstance(d["__enum__"], str) and "value" in d:
        enum_cls = _ENUM_REGISTRY.get(d["__enum__"])
        if enum_cls is not None:
            return enum_cls(d["value"])
        return d

    # Restore dataclass instances — only when the sentinel is a str that maps
    # to a known dataclass.  Otherwise leave the dict untouched.
    if "__dataclass__" in d and isinstance(d["__dataclass__"], str):
        cls_name = d["__dataclass__"]
        cls = _DATACLASS_REGISTRY.get(cls_name)
        if cls is not None:
            data = {k: v for k, v in d.items() if k != "__dataclass__"}
            return _reconstruct_dataclass(cls, data)
        return d

    return d


def _reconstruct_dataclass(cls: type, data: dict) -> Any:
    """Reconstruct a dataclass from a dict, handling nested enum fields."""
    field_types = {f.name: f.type for f in dc_fields(cls)}
    kwargs: dict[str, Any] = {}

    for f in dc_fields(cls):
        if f.name not in data:
            continue
        val = data[f.name]
        # If the value is already an Enum instance (restored by object_hook), keep it
        if isinstance(val, Enum):
            kwargs[f.name] = val
        # If it's a list, check for FailureFlag lists
        elif isinstance(val, list):
            kwargs[f.name] = [
                item if isinstance(item, Enum) else item
                for item in val
            ]
        else:
            kwargs[f.name] = val

    return cls(**kwargs)


def serialize_to_json(obj: Any, **kwargs: Any) -> str:
    """Serialize a dataclass or any object to a JSON string."""
    return json.dumps(obj, cls=HIBEncoder, **kwargs)


def deserialize_from_json(json_str: str) -> Any:
    """Deserialize a JSON string, restoring Enum and dataclass instances."""
    return json.loads(json_str, object_hook=_hib_object_hook)
