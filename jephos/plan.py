"""Plan: the reshape a primitive should use, fitted on a slice of the data. Fit is opt-in; every primitive has defaults.

A plan is what `fit` returns: knob values, the estimated share of brute-force quality kept with a one-sided lower bound, and the
evidence it rests on. It is frozen and serializable, so a run can reuse a fitted plan without paying for the reference slice
again. Selection uses the lower bound, so a small slice does not choose a cheap reshape by luck.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from importlib import metadata
from pathlib import Path
from typing import Any

DEFAULT_TOLERANCE = 0.97
"""Fraction of the brute-force result's quality a reshape must keep to be chosen."""


def _version() -> str:
    try:
        return metadata.version("jephos")
    except metadata.PackageNotFoundError:
        return "unknown"


class PlanMismatchError(ValueError):
    """A plan was fitted for a different model, question or shortlist than the run it is being used for."""


@dataclass(frozen=True)
class CandidateEstimate:
    """One reshape the fit considered."""

    knobs: Mapping[str, Any]
    quality_kept: float  # point estimate; an upper bound when `note` says the candidate was screened out without being run
    quality_lower: float | None
    cost_ratio: float | None  # input tokens of this reshape over the reference's, when it was run
    note: str = ""


@dataclass(frozen=True)
class Plan:
    primitive: str
    knobs: Mapping[str, Any]
    tolerance: float
    metric: str  # which estimate this is; each primitive documents its own
    quality_kept: float
    quality_lower: float
    cost_ratio: float
    model: str | None
    question_digest: str
    shortlist_id: str | None
    sample_size: int
    seed: int | None
    candidates: tuple[CandidateEstimate, ...] = ()
    jephos_version: str = field(default_factory=lambda: _version())

    def check(
        self, *, model: str | None, question_digest: str, shortlist_id: str | None = None, primitive: str | None = None
    ) -> None:
        """Raise PlanMismatchError unless the question, shortlist fingerprint and model id are the ones this plan was fitted on.

        Two runs that both leave `shortlist_id` unset compare equal: fingerprinting a shortlist is the caller's job.
        """
        if primitive is not None and primitive != self.primitive:
            raise PlanMismatchError(f"this is a {self.primitive} plan, not a {primitive} plan")
        if question_digest != self.question_digest:
            raise PlanMismatchError("this plan was fitted for a different question; fit again")
        if shortlist_id != self.shortlist_id:
            raise PlanMismatchError(f"this plan was fitted with shortlist {self.shortlist_id!r}, not {shortlist_id!r}; fit again")
        if model is not None and self.model is not None and model != self.model:
            raise PlanMismatchError(f"this plan was fitted on model {self.model!r}, but model {model!r} answered; fit again")

    def to_json(self) -> str:
        return json.dumps(asdict(self), indent=2, sort_keys=True)

    @classmethod
    def from_json(cls, text: str) -> Plan:
        raw = json.loads(text)
        raw["candidates"] = tuple(CandidateEstimate(**c) for c in raw.get("candidates", ()))
        return cls(**raw)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(self.to_json() + "\n")

    @classmethod
    def load(cls, path: str | Path) -> Plan:
        return cls.from_json(Path(path).read_text())


def current_version() -> str:
    """The installed jephos version, recorded in a plan so a later run can see what fitted it."""
    return _version()
