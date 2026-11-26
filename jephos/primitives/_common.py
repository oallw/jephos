"""Helpers the primitives share: per-position keys, blocking-call wrappers, and per-item streaming."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import math
import time
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any, Generic, TypeVar

import anyio

from jephos.algorithm import BackendExecutor, ExecutorLike, Round, RoundResult, Usage, executor_for
from jephos.orchestration.runner import DEFAULT_IDLE_TIMEOUT, Ask, RunStats, _leaves, stream_judgments
from jephos.schema import Answer, Limits, Question

if TYPE_CHECKING:
    from jephos.plan import Plan

T = TypeVar("T")
R = TypeVar("R")

logger = logging.getLogger(__name__)

MIN_WARMUP = 20
"""The fewest warm-up items a stream fits on; with fewer it runs on the primitive's defaults."""


def keyed(
    items: Sequence[T], render: Callable[[T], str] | None, key: Callable[[T], str] | None
) -> tuple[list[str], dict[str, str]]:
    """A key per input position, and the rendered text of each distinct key in first-seen order.

    Without a `key`, items with identical rendered text share one judgment. With one, items with the same key share one
    judgment even when their text differs, so a `key` must identify what the judgment depends on.
    """
    render_fn = render or str
    key_fn = key or (lambda item: hashlib.sha256(render_fn(item).encode("utf-8")).hexdigest())
    keys: list[str] = []
    rendered: dict[str, str] = {}
    for item in items:
        k = key_fn(item)
        keys.append(k)
        rendered.setdefault(k, render_fn(item))
    return keys, rendered


def run_blocking(make: Callable[[], Awaitable[R]]) -> R:
    """Run a coroutine from synchronous code; inside a running event loop, say so instead of failing obscurely."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return anyio.run(make)
    raise RuntimeError("this synchronous method was called inside a running event loop; use its async form instead")


async def call_hook(function: Callable[..., R], *args: Any) -> R:
    """Call a caller-supplied synchronous hook without blocking the event loop."""
    return await anyio.to_thread.run_sync(function, *args)


def backend_executor(runner: ExecutorLike) -> BackendExecutor:
    executor = executor_for(runner)
    if not isinstance(executor, BackendExecutor):
        raise TypeError("stream() needs a Backend or a BackendExecutor: a custom Executor cannot stream")
    return executor


def executor_for_call(runner: ExecutorLike, journal_path: Any, resume: bool, pack_size: int | None = None) -> ExecutorLike:
    """What a one-liner runs on: its own BackendExecutor when it has a journal, else `runner` itself."""
    if resume and journal_path is None:
        raise ValueError("resume=True needs a journal_path to resume from")
    if journal_path is None:
        return runner
    if pack_size is None:
        return BackendExecutor(runner, journal_path=journal_path, resume=resume)  # type: ignore[arg-type]
    return BackendExecutor(runner, pack_size=pack_size, journal_path=journal_path, resume=resume)  # type: ignore[arg-type]


@dataclass
class StreamTally:
    """A stream's live counters: the runner's stats, and the judgments answered from a resumed journal."""

    stats: RunStats = field(default_factory=RunStats)
    cached: int = 0

    def usage(self) -> Usage:
        usage = Usage.from_stats(self.stats)
        return replace(usage, judgments=usage.judgments + self.cached, cached=self.cached)


class ResultStream(Generic[R]):
    """What `stream` returns: an async iterator of per-item results that is also an async context manager.

    `async for` over it works as over a plain async generator; leaving `async with`, `aclose()` and `contextlib.aclosing`
    all cancel in-flight requests. `plan` is the plan in force: the one the primitive already had, or the one a warm-up
    fitted once that fit has finished; it is None while the fit runs and when the stream runs on defaults. `usage()` is
    this stream's own spend so far, a warm-up fit included, not that of an executor other callers share.
    """

    def __init__(self, produce: Callable[[ResultStream[R]], AsyncIterator[R]], plan: Plan | None = None) -> None:
        self.plan = plan
        self._fit = Usage()
        self._tallies: list[StreamTally] = []
        self._started = time.monotonic()
        self._ended: float | None = None
        self._results = produce(self)

    def usage(self) -> Usage:
        total = self._fit
        for tally in self._tallies:
            total = total + tally.usage()
        return replace(total, wall_time=(self._ended or time.monotonic()) - self._started)

    def tally(self) -> StreamTally:
        """New counters that `usage()` includes, for one stage of the stream."""
        tally = StreamTally()
        self._tallies.append(tally)
        return tally

    def add_fit_usage(self, usage: Usage) -> None:
        self._fit = self._fit + usage

    def __aiter__(self) -> ResultStream[R]:
        return self

    async def __anext__(self) -> R:
        try:
            return await anext(self._results)
        except StopAsyncIteration:
            self._ended = self._ended or time.monotonic()
            raise

    async def aclose(self) -> None:
        try:
            await self._results.aclose()  # type: ignore[attr-defined]
        finally:
            self._ended = self._ended or time.monotonic()

    async def __aenter__(self) -> ResultStream[R]:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        await self.aclose()


class _Tallied:
    """An executor that adds the usage of every round it runs to a ResultStream's fit usage."""

    def __init__(self, executor: BackendExecutor, into: ResultStream[Any]) -> None:
        self._executor = executor
        self._into = into

    @property
    def limits(self) -> Limits:
        return self._executor.limits

    async def run(self, round: Round) -> RoundResult:
        result = await self._executor.run(round)
        self._into.add_fit_usage(result.usage)
        return result

    def totals(self) -> Usage:
        return self._executor.totals()


def check_warmup(warmup: int | None, warmup_timeout: float | None, plan: Plan | None) -> None:
    """Refuse warm-up arguments a stream cannot honour, when `stream` is called rather than on its first item."""
    if warmup is None:
        if warmup_timeout is not None:
            raise ValueError("warmup_timeout applies only with warmup")
        return
    if warmup < MIN_WARMUP:
        raise ValueError(f"warmup must be at least {MIN_WARMUP} items, got {warmup}")
    if warmup_timeout is not None and warmup_timeout < 0:
        raise ValueError(f"warmup_timeout must not be negative, got {warmup_timeout}")
    if plan is not None:
        raise ValueError("warmup fits a plan, and this one already has a plan; pass one or the other")


async def warm_stream(
    items: Iterable[T] | AsyncIterator[T],
    runner: ExecutorLike,
    out: ResultStream[R],
    *,
    warmup: int,
    warmup_timeout: float | None,
    fit: Callable[[list[T], ExecutorLike], Awaitable[tuple[Any, Sequence[Answer | None]]]],
    reference: Callable[[T, Answer | None, int], R],
    continue_with: Callable[[Any, AsyncIterator[T], int, StreamTally], AsyncIterator[R]],
    defaults: Any,
) -> AsyncIterator[R]:
    """Hold back the first `warmup` items, fit on them, yield them from the fit's reference answers, then stream the rest.

    `fit(sample, executor)` returns the fitted primitive and the reference answer per sample position (None where it
    failed); `reference(item, answer, position)` makes one warm-up result, and a failed one is yielded after the answered
    ones; `continue_with(primitive, items, start, tally)` streams items from position `start`. One reader task pulls the
    input, so at most one item past the warm-up is read while the fit runs, and a timeout never interrupts a read from
    the caller's iterator. When fewer than `MIN_WARMUP` items arrive before the timeout or the end of the input, or the
    fit raises ValueError, every item streams on `defaults` instead and a warning is logged.
    """
    executor = backend_executor(runner)
    source: AsyncIterator[T] = items if hasattr(items, "__aiter__") else _as_async(items)  # type: ignore[assignment]
    sample: list[T] = []
    collecting = True
    ready = anyio.Event()
    rest_send, rest_receive = anyio.create_memory_object_stream[T](0)

    async def read() -> None:
        nonlocal collecting
        with contextlib.suppress(anyio.BrokenResourceError, anyio.ClosedResourceError):
            async with rest_send:
                async for item in source:
                    if collecting:
                        sample.append(item)
                        if len(sample) >= warmup:
                            collecting = False
                            ready.set()
                    else:
                        await rest_send.send(item)
        ready.set()

    async def body() -> AsyncIterator[R]:
        nonlocal collecting
        with anyio.move_on_after(warmup_timeout if warmup_timeout is not None else math.inf):
            await ready.wait()
        collecting = False  # from here on the reader forwards every item to the rest of the stream
        held = list(sample)
        fitted: Any = None
        answers: Sequence[Answer | None] = ()
        if len(held) >= MIN_WARMUP:
            try:
                fitted, answers = await fit(held, _Tallied(executor, out))
            except ValueError as exc:
                logger.warning("the warm-up fit on %d item(s) failed (%s); streaming on defaults", len(held), exc)
        else:
            logger.warning(
                "%d of %d warm-up item(s) arrived, fewer than the %d a fit needs; streaming on defaults",
                len(held),
                warmup,
                MIN_WARMUP,
            )
        if fitted is None:
            produced = continue_with(defaults, _chain(held, rest_receive), 0, out.tally())
        else:
            out.plan = fitted.plan
            answered = [i for i, answer in enumerate(answers) if answer is not None]
            unanswered = [i for i, answer in enumerate(answers) if answer is None]
            for i in [*answered, *unanswered]:
                yield reference(held[i], answers[i], i)
            produced = continue_with(fitted, rest_receive, len(held), out.tally())
        async with contextlib.aclosing(produced) as results:
            async for result in results:
                yield result

    body_exc: BaseException | None = None
    try:
        async with rest_receive, anyio.create_task_group() as tg:
            tg.start_soon(read)
            try:
                async with contextlib.aclosing(body()) as results:
                    async for result in results:
                        yield result
            except BaseException as exc:  # noqa: BLE001 - stashed and re-raised unwrapped below: anyio would wrap it in a group
                body_exc = exc
            tg.cancel_scope.cancel()
    except BaseExceptionGroup as group:
        leaves = list(_leaves(group))
        if len(leaves) == 1:
            raise leaves[0] from None
        raise
    if body_exc is not None:
        raise body_exc


async def _chain(first: Sequence[T], then: AsyncIterator[T]) -> AsyncIterator[T]:
    for item in first:
        yield item
    async for item in then:
        yield item


async def stream_positions(
    items: Iterable[T] | AsyncIterator[T],
    prepare: Callable[[T], Awaitable[tuple[str, Question]]],
    runner: ExecutorLike,
    *,
    name: str | None = None,
    version: int = 0,
    pack_size: int | None = None,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
    check_model: Callable[[str | None], None] | None = None,
    start: int = 0,
    tally: StreamTally | None = None,
) -> AsyncIterator[tuple[int, T, Answer | None]]:
    """(position, item, answer) as each judgment completes; answer is None for a failed judgment, yielded after the rest.

    `prepare(item)` returns the item's judgment key and question; items with equal keys share one judgment. Positions count
    from `start`. `check_model` is called once, with the model id of the first response or of the first answer taken from
    a resumed journal, before any result is yielded; what it raises propagates. An executor made with `resume=True`
    answers a judgment its journal holds from an earlier stream with the same probe, with no request. Close the generator
    with `contextlib.aclosing` when it may not be exhausted, so in-flight requests are cancelled.
    """
    executor = backend_executor(runner)
    items_iter: AsyncIterator[T] = items if hasattr(items, "__aiter__") else _as_async(items)  # type: ignore[assignment]
    waiting: dict[str, list[tuple[int, T]]] = {}
    done: dict[str, Answer] = {}
    failed_keys: set[str] = set()
    asks_send, asks_receive = anyio.create_memory_object_stream[Ask](0)
    out_send, out_receive = anyio.create_memory_object_stream[tuple[int, T, Answer | None]](math.inf)
    tally = tally if tally is not None else StreamTally()
    stats = tally.stats
    checked = check_model is None

    def check_once(model: str | None) -> None:
        nonlocal checked
        if not checked:
            checked = True
            check_model(model)  # type: ignore[misc]

    async def feed() -> None:
        with contextlib.suppress(anyio.BrokenResourceError, anyio.ClosedResourceError):
            async with asks_send, out_send.clone() as late:
                position = start
                async for item in items_iter:
                    key, question = await prepare(item)
                    here, position = position, position + 1
                    if key in done:
                        await late.send((here, item, done[key]))
                    elif key in failed_keys:
                        await late.send((here, item, None))
                    elif key in waiting:
                        waiting[key].append((here, item))
                    else:
                        ask = Ask(key=key, question=question, probe_name=name, probe_version=version)
                        # A stream journals its judgments with no round name, version or state, so it resumes as such a round.
                        resumed = executor._from_journal(Round([ask])).get(key)
                        if resumed is not None:
                            check_once(resumed.model)
                            tally.cached += 1
                            done[key] = resumed.answer
                            await late.send((here, item, resumed.answer))
                            continue
                        waiting[key] = [(here, item)]
                        await asks_send.send(ask)

    async def drain() -> None:
        async with (
            asks_receive,
            stream_judgments(
                asks_receive,
                backend=executor.backend,
                pack_size=pack_size or executor.pack_size,
                idle_timeout=idle_timeout,
                stats=stats,
                journal=executor.journal,
                limiter=executor.limiter(),
            ) as (_, results),
            out_send,
        ):
            async for key, answer in results:
                check_once(stats.models[0] if stats.models else None)
                done[key] = answer
                for position, item in waiting.pop(key, []):
                    await out_send.send((position, item, answer))
            for key in stats.failed:
                failed_keys.add(key)
                for position, item in waiting.pop(key, []):
                    await out_send.send((position, item, None))

    body_exc: BaseException | None = None
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(feed)
            tg.start_soon(drain)
            try:
                async with contextlib.aclosing(out_receive) as results_stream:
                    async for result in results_stream:
                        yield result
            except BaseException as exc:  # noqa: BLE001 - stashed and re-raised unwrapped below: anyio would wrap it in a group
                body_exc = exc
                tg.cancel_scope.cancel()
    except BaseExceptionGroup as group:
        leaves = list(_leaves(group))
        if len(leaves) == 1:
            raise leaves[0] from None
        raise
    finally:
        executor.record(tally.usage())
    if body_exc is not None:
        raise body_exc


async def _as_async(items: Iterable[T]) -> AsyncIterator[T]:
    for item in items:
        yield item
