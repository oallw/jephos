"""Fields every primitive's result carries. Results are aligned to the input by position, never keyed by item value, so
duplicate or unhashable items work; the materialized input rides along so item views need no lookup."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Generic, TypeVar

from jephos.algorithm import Usage
from jephos.plan import Plan

T = TypeVar("T")


@dataclass(frozen=True)
class Result(Generic[T]):
    items: Sequence[T]  # the input, in order
    model: str | None  # the model id that answered, as the service reported it; None when nothing was answered
    failed: tuple[int, ...]  # positions whose judgment failed; their entries in per-position fields are None
    plan: Plan | None  # the plan the run used, or None when it ran on defaults
    run: Usage  # usage of this call alone: requests, judgments, tokens, cost, wall time
