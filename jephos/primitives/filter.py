"""filter: selection. Keep the items that match; discard the rest.

Typical uses: auto-applying the mechanically-safe fixes from a dependency
bump while sending the rest to review, keeping only the log lines that
match an incident, narrowing a candidate list down to the ones worth a
closer, more expensive look. (Choosing among several known *outcomes* is
`label`, not `filter`.)

One form: the probe's question must be a yes/no `Noul`. An item is kept
when its answer's `noul` (P(yes)) clears `threshold`, discarded otherwise
— no outcome set, no rubric, no rounding. `FilterResult.noul` carries
every item's raw probability, including discarded ones, so a caller can
re-threshold locally without re-querying.

Naive approach: one Jev request per item, synchronously, no cache. For n
items that is O(n) requests and O(n) judgments, with no reuse across
identical items and no protection against one bad item losing the whole
run. `filter()` instead:

- packs several items into one request (question-carried payload; see
  orchestration.runner), cutting requests toward O(n / q) for q items per
  request;
- deduplicates identical items to one judgment before sending anything;
- caches every judgment, so a second run over overlapping items costs
  O(1) requests for whatever was already answered;
- isolates a failing item via split-on-failure, rather than losing an
  entire batch to one bad request.

`build_asks`/`route_answers` are filter_async's item transformations, split
out as their own functions: a caller with their own scheduling — not
orchestration.runner — can still reuse the item->question and
answer->outcome logic. Neither touches a backend or does I/O.
`filter_stream` is the streaming twin of `filter_async`: an async
generator yielding one result per item as its judgment completes, for a
caller processing items as they arrive (a CLI reading stdin, for
example) rather than waiting for the whole input up front.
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
from jephos.schema import Answer, NoulQ

T = TypeVar("T")


@dataclass(frozen=True)
class FilterResult:
    """kept/discarded/noul are filter()'s own; run-level stats (requests,
    cache hits, tokens, wall time, failures) are in `run`.

    `noul` has no confidence counterpart: a Noul answer carries only
    P(yes), unlike a Score or Choice answer's `confidence`.
    """

    kept: Sequence[Any]
    discarded: Sequence[Any]
    noul: Mapping[Any, float]
    run: RunResult


class FilteredItems(NamedTuple):
    kept: list[Any]
    discarded: list[Any]
    noul: dict[Any, float]


class FilteredItem(NamedTuple):
    """One filter_stream result: a single item plus its kept/noul outcome."""

    item: Any
    kept: bool
    noul: float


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
    if not isinstance(question, NoulQ):
        raise TypeError("filter() requires a Noul probe")
    render_fn = render or str
    key_fn = key or (lambda item: hashlib.sha256(render_fn(item).encode("utf-8")).hexdigest())

    groups: dict[str, list[T]] = {}
    rendered: dict[str, str] = {}
    for item in items:
        k = key_fn(item)
        groups.setdefault(k, []).append(item)
        rendered.setdefault(k, render_fn(item))
    asks = [
        Ask(
            key=k,
            question=NoulQ(
                instructions={"question": question.instructions, "item": rendered[k]}, criteria=question.criteria
            ),
        )
        for k in groups
    ]
    return asks, groups


def route_answers(
    groups: Mapping[str, Sequence[T]],
    answers: Mapping[str, Answer],
    threshold: float = 0.5,
) -> FilteredItems:
    """answers (keyed like build_asks's groups) -> kept/discarded/noul.

    A key missing from `answers` (a failed judgment) is excluded silently,
    matching label's route_answers.
    """
    kept: list[Any] = []
    discarded: list[Any] = []
    noul: dict[Any, float] = {}
    for k, group_items in groups.items():
        answer = answers.get(k)
        if answer is None:
            continue
        for item in group_items:
            noul[item] = answer.noul
            (kept if answer.noul >= threshold else discarded).append(item)

    return FilteredItems(kept=kept, discarded=discarded, noul=noul)


@dataclass
class _PendingGroups(Generic[T]):
    """Dedup state shared between build_asks_stream (producer) and
    filter_stream's result loop (consumer). `done` records every key
    whose answer is already known, so a duplicate item arriving after its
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
    """
    question = probe.question
    if not isinstance(question, NoulQ):
        raise TypeError("filter() requires a Noul probe")
    render_fn = render or str
    key_fn = key or (lambda item: hashlib.sha256(render_fn(item).encode("utf-8")).hexdigest())

    async for item in items:
        k = key_fn(item)
        if k in groups.done:
            yield item, groups.done[k]
        elif k in groups.failed:
            continue  # matches route_answers: a failed judgment excludes the item silently
        elif k in groups.pending:
            groups.pending[k].append(item)
        else:
            groups.pending[k] = [item]
            yield Ask(
                key=k,
                question=NoulQ(
                    instructions={"question": question.instructions, "item": render_fn(item)}, criteria=question.criteria
                ),
            )


def _route_one(item: T, answer: Answer, threshold: float) -> FilteredItem:
    return FilteredItem(item=item, kept=answer.noul >= threshold, noul=answer.noul)


async def filter_stream(
    items: Iterable[T] | AsyncIterator[T],
    probe: Probe,
    *,
    threshold: float = 0.5,
    render: Callable[[T], str] | None = None,
    key: Callable[[T], str] | None = None,
    pack_size: int = 25,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
    backend: Backend,
    cache: Cache | None = None,
    journal_path: str | Path | None = None,
    stats: RunStats | None = None,
) -> AsyncIterator[FilteredItem]:
    """One FilteredItem per input item, yielded as its judgment completes.

    Close this generator with contextlib.aclosing if you might not exhaust
    it (e.g. piping a CLI built on this into `head`) — that's what lets
    stream_judgments cancel whatever's still in flight instead of running
    the rest of the input for nothing. Pass `stats=` an existing `RunStats`
    to have it populated in place — read after the loop for a final
    requests/cache-hits/tokens summary, since this generator itself only
    yields FilteredItems, not stream_judgments's own `(stats, results)`.
    """
    question = probe.question
    if not isinstance(question, NoulQ):
        raise TypeError("filter() requires a Noul probe")

    items_iter = items if hasattr(items, "__aiter__") else _sync_to_async_iter(items)
    groups: _PendingGroups[T] = _PendingGroups()
    out_send, out_receive = anyio.create_memory_object_stream[FilteredItem](math.inf)
    asks_send, asks_receive = anyio.create_memory_object_stream[Ask](0)

    async def _feed() -> None:
        async with asks_send, out_send.clone() as late_out:
            async for produced in build_asks_stream(items_iter, probe, groups, render=render, key=key):
                if isinstance(produced, Ask):
                    await asks_send.send(produced)
                else:
                    item, answer = produced
                    await late_out.send(_route_one(item, answer, threshold))

    async def _drain() -> None:
        # stream_judgments only iterates asks_receive, it doesn't close it
        # (it's the caller's stream to own) - close it here or it leaks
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
                for item in groups.resolve(k, answer):
                    await out_send.send(_route_one(item, answer, threshold))
            for k in run_stats.failed:
                groups.resolve_failed(k)  # drop silently, matching route_answers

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
            # Only cancel on early exit (e.g. GeneratorExit from aclose()):
            # cancelling unconditionally here, even on normal completion,
            # could cut off _drain's tail inside stream_judgments (the
            # cache.model_id memo write and journal close), which run after
            # out_send closes but before _drain's task actually finishes.
            tg.cancel_scope.cancel()
    # anyio 4's TaskGroup.__aexit__ wraps ANY exception exiting through it -
    # even GeneratorExit from this generator's own aclose() - into an
    # ExceptionGroup, which a plain `except GeneratorExit` (what
    # contextlib.aclosing relies on) can't catch. So stash it above, let the
    # task group exit cleanly, and re-raise the original exception here,
    # unwrapped. Mirrors orchestration.runner.stream_judgments's own fix.
    if body_exc is not None:
        raise body_exc


async def filter_async(
    items: Iterable[T],
    probe: Probe,
    *,
    threshold: float = 0.5,
    render: Callable[[T], str] | None = None,
    key: Callable[[T], str] | None = None,
    pack_size: int = 25,
    backend: Backend,
    cache: Cache | None = None,
    journal_path: str | Path | None = None,
) -> FilterResult:
    asks, groups = build_asks(items, probe, render=render, key=key)
    if not asks:
        return FilterResult(
            kept=[], discarded=[], noul={},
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
    return FilterResult(*route_answers(groups, answers, threshold), run=stats.freeze(answers))


async def _sync_to_async_iter(items: Iterable[T]) -> AsyncIterator[T]:
    for item in items:
        yield item


def filter(
    items: Iterable[T],
    probe: Probe,
    *,
    threshold: float = 0.5,
    render: Callable[[T], str] | None = None,
    key: Callable[[T], str] | None = None,
    pack_size: int = 25,
    backend: Backend,
    cache: Cache | None = None,
    journal_path: str | Path | None = None,
) -> FilterResult:
    """Thin sync façade over filter_async."""
    return anyio.run(
        lambda: filter_async(
            items,
            probe,
            threshold=threshold,
            render=render,
            key=key,
            pack_size=pack_size,
            backend=backend,
            cache=cache,
            journal_path=journal_path,
        )
    )
