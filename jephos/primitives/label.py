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
`label_stream` is the streaming twin of `label_async`: an async generator
yielding one result per item as its judgment completes, for a caller
processing items as they arrive (a CLI reading stdin, for example) rather
than waiting for the whole input up front.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Generic, NamedTuple, TypeVar

import anyio

from jephos.backend.base import Backend
from jephos.orchestration.cache import Cache, InMemoryCache
from jephos.orchestration.runner import DEFAULT_IDLE_TIMEOUT, Ask, RunResult, RunStats, stream_judgments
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


class LabeledItem(NamedTuple):
    """One label_stream result: a single item plus its Score/Choice outcome."""

    item: Any
    outcome: str
    score: float | None
    confidence: float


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


@dataclass
class _PendingGroups(Generic[T]):
    """Dedup state shared between build_asks_stream (producer) and
    label_stream's result loop (consumer). `done` records every key whose
    answer is already known, so a duplicate item arriving after its
    judgment has already streamed out is answered immediately from here
    instead of waiting on an Ask that will never be (re-)sent.
    """

    pending: dict[str, list[T]] = field(default_factory=dict)
    done: dict[str, Answer] = field(default_factory=dict)
    failed: set[str] = field(default_factory=set)

    def resolve(self, key: str, answer: Answer) -> list[T]:
        self.done[key] = answer
        return self.pending.pop(key, [])

    def resolve_failed(self, key: str) -> list[T]:
        self.failed.add(key)
        return self.pending.pop(key, [])


async def build_asks_stream(
    items: AsyncIterator[T],
    probe: Probe,
    groups: _PendingGroups[T],
    *,
    render: Callable[[T], str] | None = None,
    key: Callable[[T], str] | None = None,
) -> AsyncIterator[Ask | tuple[T, Answer]]:
    """Like build_asks, but consumes items incrementally: yields an Ask the
    first time a key is seen, or (item, answer) immediately for a
    duplicate item whose key has already resolved. A duplicate for a key
    still awaiting its answer is folded into that key's pending group with
    no extra yield. Deduping-by-key is otherwise unchanged from build_asks.
    Rebuilds a ScoreQ or ChoiceQ to match probe.question's type, same as
    build_asks.
    """
    question = probe.question
    if not isinstance(question, (ScoreQ, ChoiceQ)):
        raise TypeError("label() requires a Score or Choice probe")
    render_fn = render or str
    key_fn = key or (lambda item: hashlib.sha256(render_fn(item).encode("utf-8")).hexdigest())

    async for item in items:
        k = key_fn(item)
        if k in groups.done:
            yield item, groups.done[k]
        elif k in groups.failed:
            continue
        elif k in groups.pending:
            groups.pending[k].append(item)
        else:
            groups.pending[k] = [item]
            yield Ask(key=k, question=_ask_question(question, {"question": question.instructions, "item": render_fn(item)}))


def _route_one(answer: Answer, probe: Probe, resolved_outcomes: list[str]) -> tuple[str, float | None, float]:
    question = probe.question
    if isinstance(question, ScoreQ):
        outcome = resolved_outcomes[route(answer.score, len(question.criteria))]
        return outcome, answer.score, answer.confidence
    return answer.choice, None, answer.confidence


async def label_stream(
    items: Iterable[T] | AsyncIterator[T],
    probe: Probe,
    *,
    outcomes: Sequence[str] | None = None,
    render: Callable[[T], str] | None = None,
    key: Callable[[T], str] | None = None,
    pack_size: int = 25,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
    backend: Backend,
    cache: Cache | None = None,
    journal_path: str | Path | None = None,
    stats: RunStats | None = None,
) -> AsyncIterator[LabeledItem]:
    """One LabeledItem per input item, yielded as its judgment completes.

    Close this generator with contextlib.aclosing if you might not exhaust
    it (e.g. piping a CLI built on this into `head`) — that's what lets
    stream_judgments cancel whatever's still in flight instead of running
    the rest of the input for nothing. Pass `stats=` an existing `RunStats`
    to have it populated in place — read after the loop for a final
    requests/cache-hits/tokens summary, since this generator itself only
    yields LabeledItems, not stream_judgments's own `(stats, results)`.
    """
    resolved_outcomes = _resolve_outcomes(probe, outcomes)

    items_iter = items if hasattr(items, "__aiter__") else _sync_to_async_iter(items)
    groups: _PendingGroups[T] = _PendingGroups()
    out_send, out_receive = anyio.create_memory_object_stream[LabeledItem](math.inf)
    asks_send, asks_receive = anyio.create_memory_object_stream[Ask](0)

    async def _feed() -> None:
        async with asks_send, out_send.clone() as late_out:
            async for produced in build_asks_stream(items_iter, probe, groups, render=render, key=key):
                if isinstance(produced, Ask):
                    await asks_send.send(produced)
                else:
                    item, answer = produced
                    outcome, score_value, confidence = _route_one(answer, probe, resolved_outcomes)
                    await late_out.send(LabeledItem(item=item, outcome=outcome, score=score_value, confidence=confidence))

    async def _drain() -> None:
        # stream_judgments only iterates asks_receive, it doesn't close it
        # (it's the caller's stream to own) — close it here or it leaks
        # (ResourceWarning on GC).
        async with (
            asks_receive,
            stream_judgments(
                asks_receive, probe, backend=backend, cache=cache or InMemoryCache(),
                pack_size=pack_size, idle_timeout=idle_timeout, journal_path=journal_path, stats=stats,
            ) as (run_stats, results),
            out_send,
        ):
            async for k, answer in results:
                outcome, score_value, confidence = _route_one(answer, probe, resolved_outcomes)
                for item in groups.resolve(k, answer):
                    await out_send.send(LabeledItem(item=item, outcome=outcome, score=score_value, confidence=confidence))
            for k in run_stats.failed:
                groups.resolve_failed(k)

    # anyio 4's TaskGroup.__aexit__ wraps ANY exception exiting through it —
    # even GeneratorExit from this generator's own aclose() — into an
    # ExceptionGroup, which a plain `except GeneratorExit` (what
    # contextlib.aclosing relies on) can't catch. So stash it, let the task
    # group exit cleanly, and re-raise the original exception afterward,
    # unwrapped. Cancel only on this early-exit path, not unconditionally —
    # cancelling on normal completion too could cut off _drain's tail
    # inside stream_judgments (the model_id memo write, journal close).
    # Mirrors orchestration.runner.stream_judgments's identical fix.
    body_exc: BaseException | None = None
    async with anyio.create_task_group() as tg:
        tg.start_soon(_feed)
        tg.start_soon(_drain)
        try:
            async with contextlib.aclosing(out_receive) as stream:
                async for result in stream:
                    yield result
        except BaseException as exc:  # noqa: BLE001 - stashed and re-raised unwrapped below, not swallowed
            body_exc = exc
            tg.cancel_scope.cancel()
    if body_exc is not None:
        raise body_exc


async def _sync_to_async_iter(items: Iterable[T]) -> AsyncIterator[T]:
    for item in items:
        yield item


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
    _resolve_outcomes(probe, outcomes)  # fail before any request if outcomes doesn't fit the probe

    asks, groups = build_asks(items, probe, render=render, key=key)
    if not asks:
        # route_answers(groups, {}, ...) rather than a bare `routed={}`: it
        # still pre-seeds every resolved outcome with an empty list (same
        # shape a non-empty call always returns), so `result.routed[name]`
        # doesn't raise KeyError just because the input happened to be empty.
        return LabelResult(
            *route_answers(groups, {}, probe, outcomes),
            run=RunResult(
                answers={}, requests=0, cache_hits=0, judgments=0, input_tokens=0, output_tokens=0, failed=(), wall_time=0.0
            ),
        )
    answers: dict[str, Answer] = {}
    async with stream_judgments(
        asks, probe, backend=backend, cache=cache or InMemoryCache(), pack_size=pack_size, journal_path=journal_path
    ) as (stats, results), contextlib.aclosing(results):
        async for k, answer in results:
            answers[k] = answer
    return LabelResult(*route_answers(groups, answers, probe, outcomes), run=stats.freeze(answers))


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
