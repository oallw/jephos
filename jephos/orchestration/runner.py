"""Packs judgments, gates concurrency, and drives them through a backend.

Pipeline: judgments -> pack -> concurrency gate -> backend.ask -> journal ->
merge. Journaling (orchestration.journal) is its own module; this one only
orchestrates.
"""

from __future__ import annotations

import contextlib
import logging
import time
from collections.abc import AsyncIterable, AsyncIterator, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import anyio

from jephos.backend.base import Backend, FatalBackendError, RetryableError
from jephos.orchestration.journal import Journal
from jephos.schema import Answer, JSONContent, Question

logger = logging.getLogger(__name__)

DEFAULT_IDLE_TIMEOUT = 0.05

# A RetryableError is retried on the same pack, never split. Delay doubles per
# attempt up to the cap; a service-supplied retry-after wins when longer.
MAX_ATTEMPTS = 4
RETRY_BASE_DELAY = 1.0
RETRY_MAX_DELAY = 20.0


@dataclass(frozen=True)
class Ask:
    """One question, paired with the key its answer should be filed under.

    `label()` (and later primitives) build a list of these from the
    caller's items before handing them to run_judgments_async — the
    transformation from "N items, one render() each" to "one request per
    pack of N questions" happens there, not here; this module only runs
    whatever Asks it is given.

    `probe_name`/`probe_version` optionally override the name/version this
    ask's judgment is attributed to in the journal, falling back to
    whatever the enclosing run_judgments_async/stream_judgments call was
    given when unset (`None` on either field means "use the call's own").
    Every Ask in a batch normally shares one implicit name/version; an Ask
    that sets its own is for a caller mixing asks attributed to genuinely
    different probes into one physical request (rank's shape: one Choice
    ask plus one Noul ask per gate, each needing its own journal
    name).
    """

    key: str
    question: Question
    probe_name: str | None = None
    probe_version: int | None = None
    together: str | None = None  # asks in one round that share a value are sent in one request and never split apart


@dataclass(frozen=True)
class RunResult:
    answers: Mapping[str, Answer]
    requests: int
    judgments: int
    input_tokens: int
    output_tokens: int
    failed: tuple[str, ...]
    wall_time: float
    attempts: int = 0
    cost: float | None = None


@dataclass
class RunStats:
    """Mutable run-in-progress counters, safe to read at any point while a
    stream_judgments() caller is still iterating results. freeze() turns a
    snapshot into the same RunResult run_judgments_async has always
    returned.
    """

    requests: int = 0
    attempts: int = 0
    judgments: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float | None = None
    failed: list[str] = field(default_factory=list)
    models: list[str] = field(default_factory=list)
    started: float = field(default_factory=time.monotonic)

    def freeze(self, answers: Mapping[str, Answer]) -> RunResult:
        return RunResult(
            answers=dict(answers),
            requests=self.requests,
            attempts=self.attempts,
            cost=self.cost,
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
            ended = False
            # Never yield inside the cancel scope: a generator suspended there is finalized by the event loop in another
            # task, which anyio refuses ("exit cancel scope in a different task").
            with anyio.move_on_after(idle_timeout if pack else None) as scope:
                try:
                    pack.append(await asks_receive.receive())
                except anyio.EndOfStream:
                    ended = True
            if ended:
                if pack:
                    yield pack
                return
            if scope.cancelled_caught or len(pack) >= pack_size:
                yield pack
                pack = []


async def _ask_with_split(
    pack: list[Ask],
    name: str | None,
    version: int,
    state: JSONContent,
    backend: Backend,
    journal: Journal,
    stats: RunStats,
    limiter: anyio.CapacityLimiter,
    splittable: bool = True,
    fresh: bool = False,
) -> dict[str, Answer]:
    # A failing pack is halved and retried recursively, not resent as-is, so
    # one bad item can't poison the rest; a failing pack of one is recorded.
    # Halving cuts between `together` groups, never inside one, so a pack that
    # is a single group fails as a whole.
    names = {f"i{i}": ask for i, ask in enumerate(pack)}
    started = time.monotonic()
    result = None
    try:
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                async with limiter:
                    stats.attempts += 1
                    result = await backend.ask(state, {n: ask.question for n, ask in names.items()})
                break
            except RetryableError as retryable:
                if attempt == MAX_ATTEMPTS:
                    logger.warning("%d judgment(s) failed after %d attempts: %r", len(pack), attempt, retryable)
                    stats.failed.extend(ask.key for ask in pack)
                    return {}
                delay = min(RETRY_BASE_DELAY * 2 ** (attempt - 1), RETRY_MAX_DELAY)
                await anyio.sleep(max(delay, retryable.retry_after or 0.0))
    except FatalBackendError:
        raise
    except Exception as exc:  # noqa: BLE001 - Backend is a Protocol; any implementation may raise anything here
        units = _units(pack)
        if len(units) == 1 or not splittable:
            if len(pack) == 1:
                logger.warning("judgment %r failed: %r", pack[0].key, exc)
            else:
                logger.warning("%d judgments that cannot be split failed: %r", len(pack), exc)
            stats.failed.extend(ask.key for ask in pack)
            return {}
        mid = len(units) // 2
        halves = ([a for unit in units[:mid] for a in unit], [a for unit in units[mid:] for a in unit])
        left = await _ask_with_split(halves[0], name, version, state, backend, journal, stats, limiter, fresh=fresh)
        right = await _ask_with_split(halves[1], name, version, state, backend, journal, stats, limiter, fresh=fresh)
        return {**left, **right}

    latency = time.monotonic() - started
    stats.requests += 1
    stats.models.append(result.model)
    stats.input_tokens += result.input_tokens or 0
    stats.output_tokens += result.output_tokens or 0
    if result.cost is not None:
        stats.cost = (stats.cost or 0.0) + result.cost
    answers: dict[str, Answer] = {}
    for n, ask in names.items():
        answer = result.answers.get(n)
        if answer is None:
            # The service answered the request but not this question
            # (refusal, unknown answer type, dropped key): fail just this one.
            logger.warning("judgment %r got no usable answer", ask.key)
            stats.failed.append(ask.key)
            continue
        answers[ask.key] = answer
        journal.write(
            ask.question,
            ask.probe_name if ask.probe_name is not None else name,
            ask.probe_version if ask.probe_version is not None else version,
            answer,
            result,
            latency,
            round_name=name,
            round_version=version,
            state=state,
            fresh=fresh,
        )
    return answers


def _units(pack: Sequence[Ask]) -> list[list[Ask]]:
    """The pack cut into what may be sent apart: each run of asks sharing a `together` value, and every other ask alone."""
    units: list[list[Ask]] = []
    for ask in pack:
        if units and ask.together is not None and units[-1][0].together == ask.together:
            units[-1].append(ask)
        else:
            units.append([ask])
    return units


async def _run_pack(
    pack: list[Ask],
    name: str | None,
    version: int,
    state: JSONContent,
    backend: Backend,
    journal: Journal,
    limiter: anyio.CapacityLimiter,
    stats: RunStats,
    results_send: anyio.streams.memory.MemoryObjectSendStream[tuple[str, Answer]],
    pack_slots: anyio.Semaphore,
) -> None:
    try:
        async with results_send:
            answers = await _ask_with_split(pack, name, version, state, backend, journal, stats, limiter)
            for key, answer in answers.items():
                with contextlib.suppress(anyio.BrokenResourceError, anyio.ClosedResourceError):
                    await results_send.send((key, answer))
    finally:
        pack_slots.release()


def _leaves(group: BaseExceptionGroup) -> Iterator[BaseException]:
    for exc in group.exceptions:
        if isinstance(exc, BaseExceptionGroup):
            yield from _leaves(exc)
        else:
            yield exc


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
    *,
    backend: Backend,
    name: str | None = None,
    version: int = 0,
    state: JSONContent = "",
    pack_size: int = 25,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
    journal_path: str | Path | None = None,
    stats: RunStats | None = None,
    journal: Journal | None = None,
    limiter: anyio.CapacityLimiter | None = None,
) -> AsyncIterator[tuple[RunStats, AsyncIterator[tuple[str, Answer]]]]:
    """Run every Ask through backend, packed, yielding results as packs complete.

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
    """
    if stats is None:
        stats = RunStats()

    own_journal = journal is None
    journal = journal if journal is not None else Journal(journal_path)
    limiter = limiter if limiter is not None else anyio.CapacityLimiter(backend.limits.max_in_flight)
    asks_send, asks_receive = anyio.create_memory_object_stream[Ask](0)
    # Bounded on purpose: at most `2 * max_in_flight` packs are started and
    # their results buffered ahead of a slow consumer, so a large input is
    # read only as fast as it is answered instead of all pulled into memory.
    max_packs = 2 * backend.limits.max_in_flight
    pack_slots = anyio.Semaphore(max_packs)
    results_send, results_receive = anyio.create_memory_object_stream[tuple[str, Answer]](max_packs * pack_size)

    async def _feed() -> None:
        async with asks_send:
            async for ask in _as_async_iterable(asks):
                stats.judgments += 1
                with contextlib.suppress(anyio.BrokenResourceError, anyio.ClosedResourceError):
                    await asks_send.send(ask)

    async def _consume() -> None:
        packs = _pack(asks_receive, pack_size, idle_timeout)
        async with contextlib.aclosing(packs), results_send, anyio.create_task_group() as pack_tg:
            while True:
                await pack_slots.acquire()
                try:
                    pack = await anext(packs)
                except StopAsyncIteration:
                    pack_slots.release()
                    return
                pack_tg.start_soon(
                    _run_pack, pack, name, version, state, backend, journal, limiter, stats, results_send.clone(), pack_slots
                )

    body_exc: BaseException | None = None
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(_feed)
            tg.start_soon(_consume)
            try:
                async with results_receive:
                    yield stats, results_receive
            except BaseException as exc:  # noqa: BLE001 - stashed and re-raised unwrapped below, not swallowed
                body_exc = exc
            finally:
                tg.cancel_scope.cancel()
        # (A FatalBackendError raised in a child task is unwrapped below.)
        # anyio 4's TaskGroup.__aexit__ wraps ANY exception exiting through
        # it - even from the host body, not just child tasks - into an
        # ExceptionGroup. Letting the caller's exception propagate straight
        # through the `async with tg:` above would mean a plain
        # BrokenPipeError or KeyboardInterrupt raised by the caller comes
        # back as ExceptionGroup([BrokenPipeError(...)]), which a plain
        # `except BrokenPipeError:` downstream (e.g. a CLI) can't catch. So
        # instead we catch it above, let the task group exit cleanly, and
        # re-raise the original exception here, unwrapped.
        if body_exc is not None:
            raise body_exc
    except BaseExceptionGroup as group:
        # Nested task groups wrap the error once per level, so split by type
        # rather than looking only at the top-level members.
        fatal, _ = group.split(FatalBackendError)
        if fatal is not None:
            raise next(_leaves(fatal)) from None
        raise
    finally:
        if own_journal:
            journal.close()


async def run_judgments_async(
    asks: Sequence[Ask],
    *,
    backend: Backend,
    name: str | None = None,
    version: int = 0,
    state: JSONContent = "",
    pack_size: int = 25,
    journal_path: str | Path | None = None,
) -> RunResult:
    """Run every Ask through backend, packed. A thin drain wrapper over
    stream_judgments — collects every (key, Answer) pair into one RunResult
    rather than yielding them incrementally. See stream_judgments for the
    streaming entry point this is built on.
    """
    asks = list(asks)
    if not asks:
        return RunResult(answers={}, requests=0, judgments=0, input_tokens=0, output_tokens=0, failed=(), wall_time=0.0)

    answers: dict[str, Answer] = {}
    async with (
        stream_judgments(
            asks, backend=backend, name=name, version=version, state=state, pack_size=pack_size, journal_path=journal_path
        ) as (stats, results),
        contextlib.aclosing(results),
    ):
        async for key, answer in results:
            answers[key] = answer
    return stats.freeze(answers)


def run_judgments(
    asks: Sequence[Ask],
    *,
    backend: Backend,
    name: str | None = None,
    version: int = 0,
    state: JSONContent = "",
    pack_size: int = 25,
    journal_path: str | Path | None = None,
) -> RunResult:
    """Thin sync façade over run_judgments_async."""
    return anyio.run(
        lambda: run_judgments_async(
            asks, backend=backend, name=name, version=version, state=state, pack_size=pack_size, journal_path=journal_path
        )
    )
