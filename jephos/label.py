"""Route each item to an outcome by rounding a Score to its nearest level.

The central idea: Score levels ARE the outcomes, so there is no threshold
to tune. Level descriptions can be written before seeing a single score —
which is not true of a number you have to fit. The middle level is where
the design work goes: it is what separates "act automatically" from "send
to a human."

Payload placement: probe.question.instructions is the fixed question,
authored once and reused for every item (e.g. "How old-sounding is this
name?"); render(item) supplies only that item's own content. label()
combines them into one instructions payload per judgment — the item lives
in the question, never in state, so nothing pads every request with detail
irrelevant to it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypeVar

from jephos.backend import Backend
from jephos.cache import Cache, InMemoryCache
from jephos.probe import Probe
from jephos.runner import Judgment, run_judgments
from jephos.types import ScoreQ

T = TypeVar("T")


def route(score: float, n_levels: int) -> int:
    return min(int(score + 0.5), n_levels - 1)


@dataclass(frozen=True)
class LabelResult:
    assignments: Mapping[Any, str]
    routed: Mapping[str, Sequence[Any]]
    scores: Mapping[Any, float]
    confidences: Mapping[Any, float]
    requests: int
    cache_hits: int
    judgments: int
    input_tokens: int
    output_tokens: int


def label(
    items: Iterable[T],
    probe: Probe,
    *,
    outcomes: Sequence[str] | None = None,
    render: Callable[[T], str] | None = None,
    key: Callable[[T], str] | None = None,
    pack_size: int = 25,
    backend: Backend,
    cache: Cache | None = None,
    journal_path: str | Path | None = None,
) -> LabelResult:
    if not isinstance(probe.question, ScoreQ):
        raise TypeError("label() requires a Score probe; its levels are the outcomes")
    levels = probe.question.criteria
    outcomes = list(outcomes) if outcomes is not None else [str(i) for i in range(len(levels))]
    if len(outcomes) != len(levels):
        raise ValueError(f"outcomes has {len(outcomes)} entries but probe {probe.name!r} has {len(levels)} levels")

    render_fn = render or str
    key_fn = key or (lambda item: hashlib.sha256(render_fn(item).encode("utf-8")).hexdigest())

    groups: dict[str, list[T]] = {}
    rendered: dict[str, str] = {}
    for item in items:
        k = key_fn(item)
        groups.setdefault(k, []).append(item)
        rendered.setdefault(k, render_fn(item))

    judgments = [
        Judgment(
            key=k,
            question=ScoreQ(instructions={"question": probe.question.instructions, "item": rendered[k]}, criteria=levels),
        )
        for k in groups
    ]

    result = run_judgments(
        judgments, probe, backend=backend, cache=cache or InMemoryCache(), pack_size=pack_size, journal_path=journal_path
    )

    assignments: dict[Any, str] = {}
    scores: dict[Any, float] = {}
    confidences: dict[Any, float] = {}
    routed: dict[str, list[Any]] = {outcome: [] for outcome in outcomes}

    for k, group_items in groups.items():
        answer = result.answers.get(k)
        if answer is None:
            continue  # failed judgment (runner.py's split-on-failure gave up); excluded, not guessed at
        outcome = outcomes[route(answer.score, len(levels))]
        for item in group_items:
            assignments[item] = outcome
            scores[item] = answer.score
            confidences[item] = answer.confidence
            routed[outcome].append(item)

    return LabelResult(
        assignments=assignments,
        routed=routed,
        scores=scores,
        confidences=confidences,
        requests=result.requests,
        cache_hits=result.cache_hits,
        judgments=result.judgments,
        input_tokens=result.input_tokens,
        output_tokens=result.output_tokens,
    )
