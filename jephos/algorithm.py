"""Sans-IO algorithms and the executor that runs them.

An algorithm is a generator: it yields a `Round` (independent questions), or a list of rounds that may run side by side, and
receives that step's results, any number of times, then returns its value. It knows nothing about backends, retries or
journals, so the same algorithm can be driven by jephos's executor, by a caller's own request layer (`drive_with`), or by a test
that feeds canned answers. What an algorithm says about delivery is only what changes its answers: how many questions share a
request (`Round.pack_size`) and which asks must travel in one request (`Ask.together`). `pack` and `unpack` give a caller
with their own request layer the exact requests `BackendExecutor` would send.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import time
import weakref
from collections import defaultdict
from collections.abc import Awaitable, Callable, Generator, Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Protocol, TypeAlias, TypeVar

import anyio
import anyio.lowlevel

from jephos.backend.base import AskResult, Backend, FatalBackendError
from jephos.orchestration.journal import Journal, JournalEntry, JudgmentKey, load_answers
from jephos.orchestration.runner import Ask, RunStats, _ask_with_split, _leaves
from jephos.schema import Answer, JSONContent, Limits, Question, digest, state_digest

T = TypeVar("T")

DEFAULT_PACK_SIZE = 25


@contextlib.contextmanager
def _fatal_unwrapped() -> Iterator[None]:
    """anyio wraps whatever leaves a task group in an ExceptionGroup; a FatalBackendError must reach the caller as itself."""
    try:
        yield
    except BaseExceptionGroup as group:
        fatal, _ = group.split(FatalBackendError)
        if fatal is not None:
            raise next(_leaves(fatal)) from None
        raise


@dataclass(frozen=True)
class Usage:
    """What a run cost: requests sent, judgments asked, tokens, the service's reported cost (None when it reports none).

    `cached` counts the judgments among `judgments` that were answered from a resumed journal, with no request or token.
    """

    requests: int = 0
    attempts: int = 0
    judgments: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float | None = None
    failed: int = 0
    wall_time: float = 0.0
    cached: int = 0

    def __add__(self, other: Usage) -> Usage:
        cost = None if self.cost is None and other.cost is None else (self.cost or 0.0) + (other.cost or 0.0)
        return Usage(
            self.requests + other.requests,
            self.attempts + other.attempts,
            self.judgments + other.judgments,
            self.input_tokens + other.input_tokens,
            self.output_tokens + other.output_tokens,
            cost,
            self.failed + other.failed,
            self.wall_time + other.wall_time,
            self.cached + other.cached,
        )

    @classmethod
    def parallel(cls, usages: Sequence[Usage]) -> Usage:
        """Combine usage of rounds that ran side by side: counts and cost add, wall time is the slowest round's."""
        total = Usage()
        for usage in usages:
            total = total + usage
        return replace(total, wall_time=max((u.wall_time for u in usages), default=0.0))

    @classmethod
    def from_stats(cls, stats: RunStats) -> Usage:
        return cls(
            stats.requests,
            stats.attempts,
            stats.judgments,
            stats.input_tokens,
            stats.output_tokens,
            stats.cost,
            len(stats.failed),
            time.monotonic() - stats.started,
        )


@dataclass(frozen=True)
class Round:
    """Questions that do not depend on each other's answers; an executor may send them in any order and concurrently."""

    asks: Sequence[Ask]
    name: str | None = None
    version: int = 0
    state: JSONContent = ""
    pack_size: int | None = None  # questions per request; None means the executor's default
    fresh: bool = False  # always asked anew, never answered from a resumed journal


@dataclass(frozen=True)
class RoundResult:
    """Answers by ask key, with this round's own usage. A key without an answer is in `failed`."""

    answers: dict[str, Answer]
    failed: tuple[str, ...]
    usage: Usage
    model: str | None


@dataclass(frozen=True)
class Request:
    """One request of a round: the shared state, the questions by wire name (`i0`, `i1`, ...), and the asks they came
    from, in the same order, so `questions[f"i{n}"]` is `asks[n].question`."""

    state: JSONContent
    questions: Mapping[str, Question]
    asks: tuple[Ask, ...]


def _units(asks: Sequence[Ask]) -> list[list[Ask]]:
    """Asks cut into what may travel apart: each `together` group whole, placed where its first ask is, every other ask
    alone."""
    units: list[list[Ask]] = []
    groups: dict[str, list[Ask]] = {}
    for ask in asks:
        if ask.together is None:
            units.append([ask])
        elif ask.together in groups:
            groups[ask.together].append(ask)
        else:
            groups[ask.together] = [ask]
            units.append(groups[ask.together])
    return units


def pack(round: Round, limits: Limits | None = None, *, pack_size: int = DEFAULT_PACK_SIZE) -> list[Request]:
    """Split a round into the requests `BackendExecutor` would send for it, in a fixed order.

    Asks fill requests in round order up to the round's `pack_size` (`pack_size` here when the round sets none). A
    `together` group counts by its size and is never split: one that does not fit starts the next request, and one larger
    than `pack_size` goes alone. Packing depends on nothing in `limits` (no rule splits a question or the shared state),
    so it is accepted only so a request layer can pass its service's limits through one signature.
    """
    size = round.pack_size or pack_size
    if size < 1:
        raise ValueError(f"pack_size must be at least 1, got {size}")
    batches: list[list[Ask]] = []
    current: list[Ask] = []
    for unit in _units(round.asks):
        if current and len(current) + len(unit) > size:
            batches.append(current)
            current = []
        current.extend(unit)
    if current:
        batches.append(current)
    return [
        Request(state=round.state, questions={f"i{n}": ask.question for n, ask in enumerate(batch)}, asks=tuple(batch))
        for batch in batches
    ]


def unpack(request: Request, result: AskResult) -> dict[str, Answer]:
    """A response's answers by ask key. A question the response has no answer for is left out: it counts as failed."""
    answers = ((ask.key, result.answers.get(f"i{n}")) for n, ask in enumerate(request.asks))
    return {key: answer for key, answer in answers if answer is not None}


Step: TypeAlias = Round | Sequence[Round]
Algorithm: TypeAlias = Generator[Step, Any, T]
"""`result = yield Round(...)` inside (a list of results when a list of rounds was yielded), a value returned at the end."""


class Executor(Protocol):
    """Runs rounds: packing, concurrency, retries and journaling live here, never in an algorithm."""

    @property
    def limits(self) -> Limits:
        """Request limits an algorithm may size its rounds against (options per Choice)."""
        ...

    async def run(self, round: Round) -> RoundResult: ...

    def totals(self) -> Usage:
        """Usage across everything this executor has run, for every algorithm sharing it."""
        ...


ExecutorLike: TypeAlias = Executor | Backend
"""What a primitive's `fit`/`run` accept: an executor, or a Backend, which resolves to one shared executor per backend."""


class BackendExecutor:
    """The default executor: jephos's runner over a Backend, with split-on-failure, retries and an optional journal.

    One instance shares its concurrency limiter and journal across every round it runs, so algorithms driven through it
    concurrently draw on one rate limit. Each round goes out as `pack` splits it. With `resume=True` a judgment the journal
    already holds is answered from it instead of the backend, so a killed run continues where it stopped: the same
    question in the same round (name, version and state) under the same probe. A `together` group is answered from the
    journal only when every ask in it is, and a `fresh` round is always asked anew. The journal is read once, when the
    executor is made, so what a run is answered from never depends on which of its own rounds finished first.
    """

    def __init__(
        self,
        backend: Backend,
        *,
        pack_size: int = DEFAULT_PACK_SIZE,
        journal_path: str | Path | None = None,
        resume: bool = False,
    ) -> None:
        if resume and journal_path is None:
            raise ValueError("resume=True needs a journal_path to resume from")
        self._backend = backend
        self._pack_size = pack_size
        self._journal = Journal(journal_path)
        self._resumed: dict[JudgmentKey, JournalEntry] = load_answers(journal_path) if resume else {}  # type: ignore[arg-type]
        self._limiter_slot: tuple[Any, anyio.CapacityLimiter] | None = None
        self._totals = Usage()

    @property
    def limits(self) -> Limits:
        return self._backend.limits

    def _limiter(self) -> anyio.CapacityLimiter:
        # A limiter belongs to the event loop it was made in; a sync `drive` starts a new loop per call.
        token = anyio.lowlevel.current_token()
        if self._limiter_slot is None or self._limiter_slot[0] != token:
            self._limiter_slot = (token, anyio.CapacityLimiter(self._backend.limits.max_in_flight))
        return self._limiter_slot[1]

    def _from_journal(self, round: Round) -> dict[str, JournalEntry]:
        """The round's asks the resumed journal answers, by ask key; a group only when it answers all of it."""
        if not self._resumed or round.fresh:
            return {}
        state = state_digest(round.state)
        found: dict[str, JournalEntry] = {}
        for unit in _units(round.asks):
            entries = []
            for ask in unit:
                key = (
                    round.name,
                    round.version,
                    ask.probe_name if ask.probe_name is not None else round.name,
                    ask.probe_version if ask.probe_version is not None else round.version,
                    state,
                    digest(ask.question),
                )
                entries.append(self._resumed.get(key))
            if all(entry is not None for entry in entries):
                found.update((ask.key, entry) for ask, entry in zip(unit, entries, strict=True))  # type: ignore[misc]
        return found

    async def run(self, round: Round) -> RoundResult:
        stats = RunStats()
        stats.judgments = len(round.asks)
        limiter = self._limiter()
        cached = self._from_journal(round)
        answers: dict[str, Answer] = {key: entry.answer for key, entry in cached.items()}
        live = replace(round, asks=[ask for ask in round.asks if ask.key not in cached])

        async def send(request: Request) -> None:
            answers.update(
                await _ask_with_split(
                    list(request.asks),
                    round.name,
                    round.version,
                    round.state,
                    self._backend,
                    self._journal,
                    stats,
                    limiter,
                    fresh=round.fresh,
                )
            )

        with _fatal_unwrapped():
            async with anyio.create_task_group() as tg:
                for request in pack(live, pack_size=self._pack_size):
                    tg.start_soon(send, request)
        usage = replace(Usage.from_stats(stats), cached=len(cached))
        self._totals = self._totals + usage
        failed = tuple(ask.key for ask in round.asks if ask.key not in answers)
        cached_models = [cached[ask.key].model for ask in round.asks if ask.key in cached]
        model = stats.models[0] if stats.models else next((m for m in cached_models if m is not None), None)
        return RoundResult(answers=answers, failed=failed, usage=usage, model=model)

    def totals(self) -> Usage:
        return self._totals

    @property
    def backend(self) -> Backend:
        return self._backend

    @property
    def journal(self) -> Journal:
        return self._journal

    @property
    def pack_size(self) -> int:
        return self._pack_size

    def limiter(self) -> anyio.CapacityLimiter:
        """The concurrency limiter for the running event loop, shared by everything run through this executor."""
        return self._limiter()

    def record(self, usage: Usage) -> None:
        """Add usage run outside `run` (streams) to this executor's totals."""
        self._totals = self._totals + usage

    def close(self) -> None:
        self._journal.close()


_shared: weakref.WeakKeyDictionary[Any, BackendExecutor] = weakref.WeakKeyDictionary()


def executor_for(runner: ExecutorLike) -> Executor:
    """The executor for a runner: itself, or the one shared BackendExecutor for that backend."""
    if hasattr(runner, "run") and hasattr(runner, "totals"):
        return runner  # type: ignore[return-value]
    try:
        if runner not in _shared:
            _shared[runner] = BackendExecutor(runner)  # type: ignore[arg-type]
        return _shared[runner]
    except TypeError:  # not weak-referenceable: no sharing possible
        return BackendExecutor(runner)  # type: ignore[arg-type]


async def _run_step(executor: Executor, step: Step) -> RoundResult | list[RoundResult]:
    if isinstance(step, Round):
        return await executor.run(step)
    rounds = list(step)
    results: list[RoundResult | None] = [None] * len(rounds)

    async def one(i: int, r: Round) -> None:
        results[i] = await executor.run(r)

    with _fatal_unwrapped():
        async with anyio.create_task_group() as tg:
            for i, r in enumerate(rounds):
                tg.start_soon(one, i, r)
    return results  # type: ignore[return-value]


async def drive_async(steps: Algorithm[T], runner: ExecutorLike) -> T:
    """Run an algorithm to completion on an executor and return its value."""
    executor = executor_for(runner)
    try:
        step = next(steps)
        while True:
            step = steps.send(await _run_step(executor, step))
    except StopIteration as done:
        return done.value
    finally:
        steps.close()


def drive(steps: Algorithm[T], runner: ExecutorLike) -> T:
    """Synchronous twin of `drive_async`. Raises inside a running event loop; use `await drive_async(...)` there."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return anyio.run(drive_async, steps, runner)
    raise RuntimeError("drive() was called inside a running event loop; use `await drive_async(...)` instead")


async def drive_with_async(steps: Algorithm[T], send: Callable[[Round], RoundResult | Awaitable[RoundResult]]) -> T:
    """Drive an algorithm with the caller's own request layer: `send` takes one round and returns its results."""

    async def deliver(round_: Round) -> RoundResult:
        out = send(round_)
        return await out if inspect.isawaitable(out) else out

    try:
        step = next(steps)
        while True:
            if isinstance(step, Round):
                result: Any = await deliver(step)
            else:
                result = [await deliver(r) for r in step]
            step = steps.send(result)
    except StopIteration as done:
        return done.value
    finally:
        steps.close()


def drive_with(steps: Algorithm[T], send: Callable[[Round], RoundResult]) -> T:
    """Synchronous `drive_with_async` for a synchronous `send`."""
    try:
        step = next(steps)
        while True:
            step = steps.send(send(step) if isinstance(step, Round) else [send(r) for r in step])
    except StopIteration as done:
        return done.value
    finally:
        steps.close()


def gather(*algorithms: Algorithm[Any]) -> Algorithm[list[Any]]:
    """Run algorithms side by side: each step's rounds from every algorithm go out together as one list, so an executor runs
    them concurrently, and each algorithm receives only its own results. Returns every algorithm's value, in order."""
    values: list[Any] = [None] * len(algorithms)
    pending: dict[int, tuple[bool, list[Round]]] = {}

    def advance(i: int, send_value: Any) -> None:
        while True:
            try:
                step = algorithms[i].send(send_value) if send_value is not _START else next(algorithms[i])
            except StopIteration as done:
                values[i] = done.value
                pending.pop(i, None)
                return
            if isinstance(step, Round):
                pending[i] = (True, [step])
                return
            rounds = list(step)
            if rounds:
                pending[i] = (False, rounds)
                return
            send_value = []  # an empty list of rounds has nothing to wait for

    try:
        for i in range(len(algorithms)):
            advance(i, _START)
        while pending:
            order = [(i, r) for i, (_, rounds) in sorted(pending.items()) for r in rounds]
            got = yield [r for _, r in order]
            by_algo: dict[int, list[RoundResult]] = defaultdict(list)
            for (i, _), result in zip(order, got, strict=True):
                by_algo[i].append(result)
            flags = {i: single for i, (single, _) in pending.items()}
            for i in sorted(by_algo):
                advance(i, by_algo[i][0] if flags[i] else by_algo[i])
        return values
    finally:
        for algorithm in algorithms:
            algorithm.close()


_START: Any = object()
