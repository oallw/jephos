"""Wire-format value types for jephos questions and answers.

Frozen dataclasses mirroring the Jev wire format directly, not re-exports of
typesafe-sdk classes — this keeps typesafe-sdk out of the core import graph
so other backends stay possible later.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType
from typing import TypeAlias

JSONContent: TypeAlias = str | Mapping[str, object] | Sequence[object]


@dataclass(frozen=True)
class NoulCriteria:
    true: JSONContent | None = None
    false: JSONContent | None = None


@dataclass(frozen=True)
class NoulQ:
    instructions: JSONContent
    criteria: NoulCriteria | None = None


@dataclass(frozen=True)
class ChoiceQ:
    instructions: JSONContent
    criteria: Mapping[str, JSONContent | None]

    def __post_init__(self) -> None:
        # A plain dict in a frozen dataclass is a footgun: a caller mutates it
        # after construction and any cached digest of it silently goes stale.
        object.__setattr__(self, "criteria", MappingProxyType(dict(self.criteria)))


@dataclass(frozen=True)
class ScoreQ:
    instructions: JSONContent
    criteria: Sequence[JSONContent]

    def __post_init__(self) -> None:
        object.__setattr__(self, "criteria", tuple(self.criteria))
        if len(self.criteria) < 2:
            raise ValueError("ScoreQ.criteria must have at least two levels")
        if any(level is None for level in self.criteria):
            raise ValueError("ScoreQ.criteria levels may not be None")


Question: TypeAlias = NoulQ | ChoiceQ | ScoreQ


def noul(instructions: JSONContent, *, true: JSONContent | None = None, false: JSONContent | None = None) -> NoulQ:
    criteria = NoulCriteria(true=true, false=false) if (true is not None or false is not None) else None
    return NoulQ(instructions=instructions, criteria=criteria)


def choice(instructions: JSONContent, criteria: dict[str, JSONContent | None]) -> ChoiceQ:
    return ChoiceQ(instructions=instructions, criteria=criteria)


def score(instructions: JSONContent, criteria: list[JSONContent]) -> ScoreQ:
    return ScoreQ(instructions=instructions, criteria=criteria)


@dataclass(frozen=True)
class NoulA:
    noul: float


@dataclass(frozen=True)
class ChoiceA:
    choice: str
    confidence: float
    probabilities: Mapping[str, float]


@dataclass(frozen=True)
class ScoreA:
    score: float
    confidence: float
    probabilities: Mapping[int, float]


Answer: TypeAlias = NoulA | ChoiceA | ScoreA


@dataclass(frozen=True)
class Limits:
    # max_state_bytes is a byte-count heuristic standing in for the service's token-based
    # per-request and per-question context limits; it is not itself a documented limit.
    max_in_flight: int = 8
    max_state_bytes: int = 28_000
    max_options: int = 255


def to_wire(question: Question) -> dict[str, object]:
    """The question as a plain dict matching the Jev wire format.

    Mirrors typesafe-sdk's own omit-unset-but-preserve-explicit-None
    behavior: an unset `criteria` is left off entirely; a `NoulCriteria`
    the caller did set is included with both keys even when one is None.
    """
    if isinstance(question, NoulQ):
        wire: dict[str, object] = {"type": "noul", "instructions": question.instructions}
        if question.criteria is not None:
            wire["criteria"] = {"true": question.criteria.true, "false": question.criteria.false}
        return wire
    if isinstance(question, ChoiceQ):
        return {"type": "choice", "instructions": question.instructions, "criteria": dict(question.criteria)}
    return {"type": "score", "instructions": question.instructions, "criteria": list(question.criteria)}


def digest(question: Question) -> str:
    """A stable content hash over a question's wire form.

    Identical content hashes identically across processes (json.dumps with
    sort_keys, never hash()/repr()). Shared by Probe.digest (probe_io.py),
    ReplayBackend's fixture lookup, and runner.py's journal (backend.py,
    runner.py), which is why it lives here rather than beside any one caller.
    """
    payload = json.dumps(to_wire(question), sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _plain(value: object) -> object:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, (tuple, list)):
        return list(value)
    raise TypeError(f"state content of type {type(value).__name__} is not JSON")


def state_digest(state: JSONContent) -> str:
    """A stable content hash over a round's shared state, the same way `digest` hashes a question."""
    payload = json.dumps(state, sort_keys=True, separators=(",", ":"), default=_plain)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def answer_to_wire(answer: Answer) -> dict[str, object]:
    """The answer as a plain dict — what runner.py's journal writes and ReplayBackend reads back."""
    if isinstance(answer, NoulA):
        return {"type": "noul", "noul": answer.noul}
    if isinstance(answer, ChoiceA):
        return {
            "type": "choice",
            "choice": answer.choice,
            "confidence": answer.confidence,
            "probabilities": dict(answer.probabilities),
        }
    return {
        "type": "score",
        "score": answer.score,
        "confidence": answer.confidence,
        "probabilities": {str(level): p for level, p in answer.probabilities.items()},
    }


def answer_from_wire(raw: Mapping[str, object]) -> Answer:
    kind = raw["type"]
    if kind == "noul":
        return NoulA(noul=raw["noul"])
    if kind == "choice":
        return ChoiceA(choice=raw["choice"], confidence=raw["confidence"], probabilities=dict(raw["probabilities"]))
    if kind == "score":
        return ScoreA(
            score=raw["score"],
            confidence=raw["confidence"],
            probabilities={int(level): p for level, p in raw["probabilities"].items()},
        )
    raise ValueError(f"unknown answer type {kind!r}")
