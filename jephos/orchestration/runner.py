"""Packs judgments, gates concurrency, and drives them through a backend.

Pipeline: judgments -> CACHE LOOKUP (once up front for a known Sequence, per
pack for an unbounded source) -> pack misses -> concurrency gate ->
backend.ask -> journal -> cache write-through -> merge. See stream_judgments's
docstring for why the lookup timing splits on input shape like that, and for
how it squares with model_id being unknowable before any response exists.
Caching (orchestration.cache) and journaling (orchestration.journal) are
their own modules; this one only orchestrates.
"""

from __future__ import annotations

import contextlib
import logging
import math
import time
from collections.abc import AsyncIterable, AsyncIterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import anyio

from jephos.backend.base import Backend
from jephos.orchestration.cache import Cache, cache_key
from jephos.orchestration.journal import Journal
from jephos.probe import Probe
from jephos.schema import Answer, JSONContent, Question

logger = logging.getLogger(__name__)

DEFAULT_IDLE_TIMEOUT = 0.05


@dataclass(frozen=True)
class Ask:
    """One question, paired with the key its answer should be filed under.

    `label()` (and later primitives) build a list of these from the
    caller's items before handing them to run_judgments_async — the
    transformation from "N items, one render() each" to "one request per
    pack of N questions" happens there, not here; this module only runs
    whatever Asks it is given.

    `probe` optionally overrides the probe used for THIS ask's cache key
    and journal entry, falling back to whatever probe the caller passed to
    stream_judgments/run_judgments_async when unset. Every Ask in a batch
    normally shares one implicit probe; an Ask that sets its own is for a
    caller mixing asks built from genuinely different probes into one
    physical request.
    """

    key: str
    question: Question
    probe: Probe | None = None


@dataclass(frozen=True)
class RunResult:
    answers: Mapping[str, Answer]
    requests: int
    cache_hits: int
    judgments: int
    input_tokens: int
    output_tokens: int
    failed: tuple[str, ...]
    wall_time: float


@dataclass
class RunStats:
    """Mutable run-in-progress counters, safe to read at any point while a
    stream_judgments() caller is still iterating results. freeze() turns a
    snapshot into the same RunResult run_judgments_async has always
    returned.
    """

    model: str | None = None
    requests: int = 0
    cache_hits: int = 0
    judgments: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    failed: list[str] = field(default_factory=list)
    started: float = field(default_factory=time.monotonic)

    def freeze(self, answers: Mapping[str, Answer]) -> RunResult:
        return RunResult(
            answers=dict(answers),
            requests=self.requests,
            cache_hits=self.cache_hits,
            judgments=self.judgments,
            input_tokens=self.input_tokens,
            output_tokens=self.output_tokens,
            failed=tuple(self.failed),
            wall_time=time.monotonic() - self.started,
        )


async def _pack(
    asks_receive: anyio.streams.memory.MemoryObjectReceiveStream[Ask],
    pack_size: int,
    idle_timeout: float,
) -> AsyncIterator[list[Ask]]:
    """Flush a pack when it reaches pack_size, when idle_timeout elapses with
    a partial pack pending, or when the source ends. No timeout applies
    while a pack is empty — the first item of a new pack is always waited
    for indefinitely.
    """
    pack: list[Ask] = []
    async with asks_receive:
        while True:
            with anyio.move_on_after(idle_timeout if pack else None) as scope:
                try:
                    pack.append(await asks_receive.receive())
                except anyio.EndOfStream:
                    if pack:
                        yield pack
                    return
            if scope.cancelled_caught or len(pack) >= pack_size:
                yield pack
                pack = []


async def _ask_with_split(
    pack: list[Ask],
    probe: Probe,
    state: JSONContent,
    backend: Backend,
    journal: Journal,
    stats: RunStats,
    limiter: anyio.CapacityLimiter,
) -> tuple[dict[str, Answer], str | None]:
    # A failing pack is halved and retried recursively, not resent as-is, so
    # one bad item can't poison the rest; a failing pack of one is recorded.
    names = {f"i{i}": ask for i, ask in enumerate(pack)}
    started = time.monotonic()
    try:
        async with limiter:
            result = await backend.ask(state, {name: ask.question for name, ask in names.items()})
    except Exception as exc:  # noqa: BLE001 - Backend is a Protocol; any implementation may raise anything here
        if len(pack) == 1:
            logger.warning("judgment %r failed: %r", pack[0].key, exc)
            stats.failed.append(pack[0].key)
            return {}, None
        mid = len(pack) // 2
        left, left_model = await _ask_with_split(pack[:mid], probe, state, backend, journal, stats, limiter)
        right, right_model = await _ask_with_split(pack[mid:], probe, state, backend, journal, stats, limiter)
        return {**left, **right}, left_model or right_model

    latency = time.monotonic() - started
    stats.requests += 1
    stats.input_tokens += result.input_tokens or 0
    stats.output_tokens += result.output_tokens or 0
    answers: dict[str, Answer] = {}
    for name, ask in names.items():
        answer = result.answers[name]
        answers[ask.key] = answer
        journal.write(ask.key, ask.question, ask.probe or probe, answer, result, latency)
    return answers, result.model


async def _run_pack(
    pack: list[Ask],
    probe: Probe,
    state: JSONContent,
    backend: Backend,
    cache: Cache,
    journal: Journal,
    limiter: anyio.CapacityLimiter,
    stats: RunStats,
    results_send: anyio.streams.memory.MemoryObjectSendStream[tuple[str, Answer]],
) -> None:
    async with results_send:
        misses = pack
        if stats.model is not None:
            keys = [cache_key(stats.model, ask.probe or probe, ask.key) for ask in pack]
            hits = await cache.get_many(keys)
            misses = [ask for ask, k in zip(pack, keys, strict=True) if k not in hits]
            for ask, k in zip(pack, keys, strict=True):
                if k in hits:
                    stats.cache_hits += 1
                    with contextlib.suppress(anyio.BrokenResourceError, anyio.ClosedResourceError):
                        await results_send.send((ask.key, hits[k]))
        if not misses:
            return
        answers, model = await _ask_with_split(misses, probe, state, backend, journal, stats, limiter)
        if model is not None:
            stats.model = model
            if answers:
                probes_by_key = {ask.key: (ask.probe or probe) for ask in misses}
                await cache.set_many({cache_key(model, probes_by_key[key], key): answer for key, answer in answers.items()})
        for key, answer in answers.items():
            with contextlib.suppress(anyio.BrokenResourceError, anyio.ClosedResourceError):
                await results_send.send((key, answer))


async def _as_async_iterable(asks: Sequence[Ask] | AsyncIterable[Ask]) -> AsyncIterator[Ask]:
    if hasattr(asks, "__aiter__"):
        async for ask in asks:  # type: ignore[union-attr]
            yield ask
        return
    for ask in asks:  # type: ignore[union-attr]
        yield ask


@contextlib.asynccontextmanager
async def stream_judgments(
    asks: Sequence[Ask] | AsyncIterable[Ask],
    probe: Probe,
    *,
    backend: Backend,
    cache: Cache,
    state: JSONContent = "",
    pack_size: int = 25,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
    journal_path: str | Path | None = None,
    stats: RunStats | None = None,
) -> AsyncIterator[tuple[RunStats, AsyncIterator[tuple[str, Answer]]]]:
    """Run every Ask through backend, packed and cached, yielding results as packs complete.

    Use as `async with stream_judgments(...) as (stats, results): async for
    key, answer in results: ...`. `stats` is safe to read at any point
    during iteration. Pass an existing `RunStats` via `stats=` to have this
    run populate that instance in place instead of a fresh one — the way a
    caller that only exposes an `AsyncIterator` of its own (`filter_stream`,
    `label_stream`) still gives its own caller a way to read the final
    counters. Results are unordered — packs race by construction,
    so a fast pack's results can arrive before a slower earlier pack's.
    Breaking out of the `results` loop early (or closing it with
    contextlib.aclosing) cancels whatever is still in flight rather than
    running the rest of the input to completion — the point of streaming
    is that a consumer like `| head -1` doesn't pay for work nobody reads.

    Cache lookup timing depends on whether the whole input is known ahead of
    time. A `Sequence[Ask]` (what run_judgments_async/filter/label and their
    sync forms pass) gets one `cache.get_many` up front, same as before this
    module streamed at all: every hit goes straight into the results stream,
    only misses reach the packer. An `AsyncIterable[Ask]` (the CLI's
    streaming stdin, or filter_stream's/label_stream's own internal
    MemoryObjectReceiveStream) can't be looked up all at once before it's
    fully known, so that path still does one `cache.get_many` per pack, as
    each pack forms. `model_id`, when carried (InMemoryCache does), is a
    best-effort memo of the last resolved model_id seen — not part of the
    Cache protocol, but without it a second call sharing the cache could
    never look anything up (model_id isn't knowable before a response
    exists), including for the Sequence up-front lookup above.
    """
    if stats is None:
        stats = RunStats(model=getattr(cache, "model_id", None))
    elif stats.model is None:
        stats.model = getattr(cache, "model_id", None)

    # Resolve the up-front cache lookup (if any) before creating the journal
    # or any anyio streams below — cache.get_many is an await, and if it
    # raises (or is cancelled) with those resources already open, nothing
    # past this point runs to close them. Doing it first means a failure
    # here leaves nothing to clean up.
    known_hits: list[tuple[str, Answer]] = []
    feed_source: Sequence[Ask] | AsyncIterable[Ask] = asks
    if isinstance(asks, Sequence) and stats.model is not None:
        # The whole input is known ahead of time and the cache is already
        # warm — look up every hit once, the way the pre-streaming batch
        # path always did, instead of leaving it to each pack's own
        # lookup. Per-pack lookup exists so an unbounded source (the CLI
        # streaming stdin, an AsyncIterable) doesn't have to be fully known
        # before anything can be looked up — a Sequence has no such reason
        # to pay that cost, and paying it regressed a mostly-cached rerun
        # of the pre-existing batch API from one request to one per pack
        # touching any miss.
        asks_list = list(asks)
        keys = [cache_key(stats.model, ask.probe or probe, ask.key) for ask in asks_list]
        hits = await cache.get_many(keys)
        # A list, not a dict keyed by ask.key: asks isn't deduped by
        # stream_judgments itself, so two Asks sharing a key must still
        # each count as their own judgment/cache hit and each get their own
        # emitted result, matching what per-pack lookup would have done.
        known_hits = [(ask.key, hits[k]) for ask, k in zip(asks_list, keys, strict=True) if k in hits]
        stats.cache_hits += len(known_hits)
        stats.judgments += len(known_hits)
        feed_source = [ask for ask, k in zip(asks_list, keys, strict=True) if k not in hits]

    journal = Journal(journal_path)
    limiter = anyio.CapacityLimiter(backend.limits.max_in_flight)
    asks_send, asks_receive = anyio.create_memory_object_stream[Ask](0)
    results_send, results_receive = anyio.create_memory_object_stream[tuple[str, Answer]](math.inf)

    async def _feed() -> None:
        async with asks_send:
            async for ask in _as_async_iterable(feed_source):
                stats.judgments += 1
                with contextlib.suppress(anyio.BrokenResourceError, anyio.ClosedResourceError):
                    await asks_send.send(ask)

    async def _emit_known_hits(send: anyio.streams.memory.MemoryObjectSendStream[tuple[str, Answer]]) -> None:
        async with send:
            for key, answer in known_hits:
                with contextlib.suppress(anyio.BrokenResourceError, anyio.ClosedResourceError):
                    await send.send((key, answer))

    async def _consume() -> None:
        async with results_send, anyio.create_task_group() as pack_tg:
            async for pack in _pack(asks_receive, pack_size, idle_timeout):
                pack_tg.start_soon(_run_pack, pack, probe, state, backend, cache, journal, limiter, stats, results_send.clone())

    body_exc: BaseException | None = None
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(_feed)
            tg.start_soon(_consume)
            if known_hits:
                tg.start_soon(_emit_known_hits, results_send.clone())
            try:
                async with results_receive:
                    yield stats, results_receive
            except BaseException as exc:  # noqa: BLE001 - stashed and re-raised unwrapped below, not swallowed
                body_exc = exc
            finally:
                tg.cancel_scope.cancel()
        # anyio 4's TaskGroup.__aexit__ wraps ANY exception exiting through
        # it - even from the host body, not just child tasks - into an
        # ExceptionGroup. Letting the caller's exception propagate straight
        # through the `async with tg:` above would mean a plain
        # BrokenPipeError or KeyboardInterrupt raised by the caller comes
        # back as ExceptionGroup([BrokenPipeError(...)]), which a plain
        # `except BrokenPipeError:` downstream (e.g. a CLI) can't catch. So
        # instead we catch it above, let the task group exit cleanly, and
        # re-raise the original exception here, unwrapped.
        if stats.model is not None:
            with contextlib.suppress(AttributeError):
                cache.model_id = stats.model
        if body_exc is not None:
            raise body_exc
    finally:
        journal.close()


async def run_judgments_async(
    asks: Sequence[Ask],
    probe: Probe,
    *,
    backend: Backend,
    cache: Cache,
    state: JSONContent = "",
    pack_size: int = 25,
    journal_path: str | Path | None = None,
) -> RunResult:
    """Run every Ask through backend, cached and packed. A thin drain wrapper
    over stream_judgments — collects every (key, Answer) pair into one
    RunResult rather than yielding them incrementally. See stream_judgments
    for the streaming entry point this is built on.
    """
    asks = list(asks)
    if not asks:
        return RunResult(
            answers={}, requests=0, cache_hits=0, judgments=0, input_tokens=0, output_tokens=0, failed=(), wall_time=0.0
        )

    answers: dict[str, Answer] = {}
    async with (
        stream_judgments(
            asks, probe, backend=backend, cache=cache, state=state, pack_size=pack_size, journal_path=journal_path
        ) as (stats, results),
        contextlib.aclosing(results),
    ):
        async for key, answer in results:
            answers[key] = answer
    return stats.freeze(answers)


def run_judgments(
    asks: Sequence[Ask],
    probe: Probe,
    *,
    backend: Backend,
    cache: Cache,
    state: JSONContent = "",
    pack_size: int = 25,
    journal_path: str | Path | None = None,
) -> RunResult:
    """Thin sync façade over run_judgments_async."""
    return anyio.run(
        lambda: run_judgments_async(
            asks, probe, backend=backend, cache=cache, state=state, pack_size=pack_size, journal_path=journal_path
        )
    )
