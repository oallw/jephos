"""label: classification. One outcome per item, picked from a fixed, known set.

Typical uses: triaging call sites for a stale feature flag, filing a
support ticket into an existing category, deciding which of a fixed set
of severities a bug report deserves — anywhere the outcome set is closed
and known ahead of time. (An *unknown* partition, discovered rather than
picked from, is `group`, not `label`.)

Two forms, one probe question type each:

- Score: the rubric's levels ARE the outcomes, so there is no threshold to
  fit — see `route()` below. A level description can be written before a
  single score comes back, which a numeric threshold cannot. `outcomes`
  names the levels (`ScoreQ.criteria` is a flat, unnamed, ordered list).
- Choice: pick one of several named outcomes directly, no ordering and no
  rounding. `ChoiceQ.criteria` is already `dict[name, description]`, so
  `outcomes` isn't needed at all — the criteria dict's own keys are the
  outcomes. Useful past the outcome count a Score rubric reads comfortably
  (past ten or so levels). Has no analogue of `route()`'s continuous
  score; a "send for review" outcome works the same as any other, just
  named directly rather than landing on a rubric's middle.

Naive approach: one Jev request per item, synchronously, no cache. For n
items that is O(n) requests and O(n) judgments, with no reuse across
identical items and no protection against one bad item losing the whole
run. `label()` instead:

- packs several items into one request (question-carried payload; see
  orchestration.runner), cutting requests toward O(n / q) for q items per
  request;
- deduplicates identical items to one judgment before sending anything;
- caches every judgment, so a second run over overlapping items costs
  O(1) requests for whatever was already answered;
- isolates a failing item via split-on-failure, rather than losing an
  entire batch to one bad request.

`build_asks`/`route_answers` are label_async's item transformations, split
out as their own functions: a caller with their own scheduling — not
orchestration.runner — can still reuse the item->question and
answer->outcome logic. Neither touches a backend or does I/O.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

import anyio

from jephos.backend.base import Backend
from jephos.orchestration.cache import Cache, InMemoryCache
from jephos.orchestration.runner import Ask, RunResult, run_judgments_async
from jephos.probe import Probe
from jephos.schema import Answer, ChoiceQ, ScoreQ

T = TypeVar("T")


def route(score: float, n_levels: int) -> int:
    """Round a Score to its nearest rubric level, clamped to the top level. A half rounds up."""
    return min(int(score + 0.5), n_levels - 1)


@dataclass(frozen=True)
class LabelResult:
    """assignments/routed/scores/confidences are label()'s own; run-level stats
    (requests, cache hits, tokens, wall time, failures) are in `run`.

    `scores` is empty for a Choice-based label — `ChoiceA` has no
    continuous value, only the picked outcome and confidence.
    """

    assignments: Mapping[Any, str]
    routed: Mapping[str, Sequence[Any]]
    scores: Mapping[Any, float]
    confidences: Mapping[Any, float]
    run: RunResult


class RoutedItems(NamedTuple):
    assignments: dict[Any, str]
    routed: dict[str, list[Any]]
    scores: dict[Any, float]
    confidences: dict[Any, float]


def _resolve_outcomes(probe: Probe, outcomes: Sequence[str] | None) -> list[str]:
    """Outcome names for probe's question. Raises if outcomes doesn't fit the probe."""
    question = probe.question
    if isinstance(question, ScoreQ):
        levels = question.criteria
        resolved = list(outcomes) if outcomes is not None else [str(i) for i in range(len(levels))]
        if len(resolved) != len(levels):
            raise ValueError(f"outcomes has {len(resolved)} entries but probe {probe.name!r} has {len(levels)} levels")
        return resolved
    if isinstance(question, ChoiceQ):
        names = list(question.criteria)
        if outcomes is not None and set(outcomes) != set(names):
            raise ValueError(f"outcomes {sorted(outcomes)} do not match probe {probe.name!r}'s criteria keys {sorted(names)}")
        return list(outcomes) if outcomes is not None else names
    raise TypeError("label() requires a Score or Choice probe")


def _ask_question(question: ScoreQ | ChoiceQ, payload: Mapping[str, Any]) -> ScoreQ | ChoiceQ:
    if isinstance(question, ScoreQ):
        return ScoreQ(instructions=payload, criteria=question.criteria)
    return ChoiceQ(instructions=payload, criteria=dict(question.criteria))


def build_asks(
    items: Iterable[T],
    probe: Probe,
    *,
    render: Callable[[T], str] | None = None,
    key: Callable[[T], str] | None = None,
) -> tuple[list[Ask], dict[str, list[T]]]:
    """items -> Asks, deduplicated by key.

    Each Ask's question is the probe's fixed instructions plus this item's
    rendered content — the item goes in the question, not state. Also
    returns the key -> items groups `route_answers()` needs afterward.
    """
    question = probe.question
    if not isinstance(question, (ScoreQ, ChoiceQ)):
        raise TypeError("label() requires a Score or Choice probe")
    render_fn = render or str
    key_fn = key or (lambda item: hashlib.sha256(render_fn(item).encode("utf-8")).hexdigest())

    groups: dict[str, list[T]] = {}
    rendered: dict[str, str] = {}
    for item in items:
        k = key_fn(item)
        groups.setdefault(k, []).append(item)
        rendered.setdefault(k, render_fn(item))
    asks = [
        Ask(key=k, question=_ask_question(question, {"question": question.instructions, "item": rendered[k]}))
        for k in groups
    ]
    return asks, groups


def route_answers(
    groups: Mapping[str, Sequence[T]],
    answers: Mapping[str, Answer],
    probe: Probe,
    outcomes: Sequence[str] | None = None,
) -> RoutedItems:
    """answers (keyed like build_asks's groups) -> outcomes, scores, confidences.

    Score rounds to the nearest level (`route()`); Choice's `answer.choice`
    IS the outcome. A key missing from `answers` (a failed judgment) is
    excluded silently.
    """
    question = probe.question
    resolved_outcomes = _resolve_outcomes(probe, outcomes)

    assignments: dict[Any, str] = {}
    scores: dict[Any, float] = {}
    confidences: dict[Any, float] = {}
    routed: dict[str, list[Any]] = {outcome: [] for outcome in resolved_outcomes}
    for k, group_items in groups.items():
        answer = answers.get(k)
        if answer is None:
            continue
        if isinstance(question, ScoreQ):
            outcome = resolved_outcomes[route(answer.score, len(question.criteria))]
        else:
            outcome = answer.choice
        for item in group_items:
            assignments[item] = outcome
            if isinstance(question, ScoreQ):
                scores[item] = answer.score
            confidences[item] = answer.confidence
            routed[outcome].append(item)

    return RoutedItems(assignments=assignments, routed=routed, scores=scores, confidences=confidences)


async def label_async(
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
    # Fail before any request if outcomes doesn't fit the probe.
    _resolve_outcomes(probe, outcomes)

    asks, groups = build_asks(items, probe, render=render, key=key)
    run = await run_judgments_async(
        asks, probe, backend=backend, cache=cache or InMemoryCache(), pack_size=pack_size, journal_path=journal_path
    )
    return LabelResult(*route_answers(groups, run.answers, probe, outcomes), run=run)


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
    """Thin sync façade over label_async."""
    return anyio.run(
        lambda: label_async(
            items,
            probe,
            outcomes=outcomes,
            render=render,
            key=key,
            pack_size=pack_size,
            backend=backend,
            cache=cache,
            journal_path=journal_path,
        )
    )
