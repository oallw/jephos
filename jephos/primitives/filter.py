"""filter: selection. Keep the items that match; discard the rest.

Typical uses: auto-applying the mechanically-safe fixes from a dependency bump while sending the rest to review, keeping only
the log lines that match an incident. (Choosing among several known *outcomes* is `label`, not `filter`.)

One form: a yes/no Noul question. An item is kept when P(yes) clears `threshold`. The threshold is the caller's decision: jephos
does not fit it, since that needs labels. `near_threshold` lists the items within `band` of it, so a caller sees how many sit
where a small change of shape could move them. `FilterResult.p_yes` carries every item's probability, so a caller can
re-threshold locally without re-asking.

Naive approach: one request per item, synchronously. For n items that is O(n) requests with no reuse across identical items and
no protection against one bad item losing the whole run. `Filter` instead:

- packs several items into one request (the question carries the item, so packs stay valid for any size the model accepts);
- deduplicates identical items to one judgment before sending anything;
- isolates a failing item through split-on-failure, rather than losing a whole batch;
- retries transient errors without splitting.

`build_asks` and `route_answers` are the algorithm's item transformations, kept as their own functions: a caller with their own
scheduling can reuse them without a backend. Neither does I/O.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Literal, NamedTuple, Self, TypeVar

from jephos.algorithm import Algorithm, BackendExecutor, ExecutorLike, Round, Usage, drive_async
from jephos.orchestration.runner import Ask
from jephos.plan import DEFAULT_TOLERANCE, Plan
from jephos.primitives._common import keyed, run_blocking, stream_positions
from jephos.results import Result
from jephos.schema import Answer, NoulQ, digest

T = TypeVar("T")


@dataclass(frozen=True)
class FilterResult(Result[T]):
    kept: tuple[int, ...]  # input positions
    discarded: tuple[int, ...]
    p_yes: Sequence[float | None]  # per input position; None where the judgment failed
    near_threshold: tuple[int, ...]

    @property
    def kept_items(self) -> list[T]:
        return [self.items[i] for i in self.kept]

    @property
    def discarded_items(self) -> list[T]:
        return [self.items[i] for i in self.discarded]


class FilteredItem(NamedTuple, Generic[T]):
    item: T
    kept: bool | None  # None when the judgment failed
    p_yes: float | None
    position: int


def build_asks(keys: Sequence[str], rendered: Mapping[str, str], question: NoulQ) -> list[Ask]:
    """One Ask per distinct key; the item goes in the question, not state."""
    return [
        Ask(
            key=k,
            question=NoulQ(instructions={"question": question.instructions, "item": rendered[k]}, criteria=question.criteria),
        )
        for k in dict.fromkeys(keys)
    ]


def route_answers(
    keys: Sequence[str], answers: Mapping[str, Answer], threshold: float, band: float
) -> tuple[list[float | None], tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Per-position P(yes), then kept, discarded, failed and near-threshold positions."""
    p_yes: list[float | None] = [answers[k].noul if k in answers else None for k in keys]
    kept = tuple(i for i, p in enumerate(p_yes) if p is not None and p >= threshold)
    discarded = tuple(i for i, p in enumerate(p_yes) if p is not None and p < threshold)
    failed = tuple(i for i, p in enumerate(p_yes) if p is None)
    near = tuple(i for i, p in enumerate(p_yes) if p is not None and abs(p - threshold) <= band)
    return p_yes, kept, discarded, failed, near


class Filter(Generic[T]):
    """Knobs a plan may set: `pack_size`. Fitting a filter is not implemented yet."""

    plan: Plan | None

    def __init__(
        self,
        question: NoulQ,
        *,
        threshold: float = 0.5,
        band: float = 0.1,
        pack_size: int = 25,
        render: Callable[[T], str] | None = None,
        key: Callable[[T], str] | None = None,
        name: str | None = None,
        version: int = 0,
        plan: Plan | None = None,
    ) -> None:
        if not isinstance(question, NoulQ):
            raise TypeError("Filter requires a Noul question")
        self.question = question
        self.threshold = threshold
        self.band = band
        self.plan = plan
        self.pack_size = int(plan.knobs["pack_size"]) if plan is not None and "pack_size" in plan.knobs else pack_size
        self._render = render
        self._key = key
        self.name = name
        self.version = version

    def with_plan(self, plan: Plan) -> Self:
        clone = copy.copy(self)
        clone.plan = plan
        if "pack_size" in plan.knobs:
            clone.pack_size = int(plan.knobs["pack_size"])
        return clone

    def fit(self, sample: Sequence[T], executor: ExecutorLike, *, tolerance: float = DEFAULT_TOLERANCE, seed: int = 0) -> Self:
        raise NotImplementedError("fitting a filter's pack size is not implemented yet; pass pack_size explicitly")

    def run(self, items: Iterable[T], executor: ExecutorLike) -> FilterResult[T]:
        return run_blocking(lambda: self.run_async(items, executor))

    async def run_async(self, items: Iterable[T], executor: ExecutorLike) -> FilterResult[T]:
        return await drive_async(self.run_steps(list(items)), executor)

    def run_steps(self, items: Sequence[T]) -> Algorithm[FilterResult[T]]:
        """The algorithm with no I/O. With a plan, one question is asked first so the plan can be checked against the model
        that answers before the rest are sent."""
        keys, rendered = keyed(items, self._render, self._key)
        asks = build_asks(keys, rendered, self.question)
        answers: dict[str, Answer] = {}
        usage = Usage()
        model: str | None = None
        rest = asks
        if self.plan is not None and asks:
            first = yield Round(asks[:1], self.name, self.version, pack_size=1)
            model, usage = first.model, usage + first.usage
            answers.update(first.answers)
            self.plan.check(model=model, question_digest=digest(self.question), primitive="filter")
            rest = asks[1:]
        if rest:
            result = yield Round(rest, self.name, self.version, pack_size=self.pack_size)
            model = model or result.model
            usage = usage + result.usage
            answers.update(result.answers)
        p_yes, kept, discarded, failed, near = route_answers(keys, answers, self.threshold, self.band)
        return FilterResult(
            items=list(items),
            model=model,
            failed=failed,
            plan=self.plan,
            run=usage,
            kept=kept,
            discarded=discarded,
            p_yes=p_yes,
            near_threshold=near,
        )

    async def stream(
        self,
        items: Iterable[T] | AsyncIterator[T],
        executor: ExecutorLike,
        *,
        warmup: int | None = None,
    ) -> AsyncIterator[FilteredItem[T]]:
        """One FilteredItem per input item as its judgment completes (a failed one has `kept=None`, after the rest).

        Streaming runs under the plan already set and never fits; `warmup` is not implemented yet. Every item is its own
        judgment, so identical items are not deduplicated. Close with `contextlib.aclosing` when it may not be exhausted.
        """
        if warmup is not None:
            raise NotImplementedError("warm-up streaming is not implemented yet")
        render = self._render or str
        key_fn = self._key or (lambda item: hashlib.sha256(render(item).encode("utf-8")).hexdigest())
        plan = self.plan

        async def prepare(item: T) -> tuple[str, NoulQ]:
            payload = {"question": self.question.instructions, "item": render(item)}
            return key_fn(item), NoulQ(instructions=payload, criteria=self.question.criteria)

        def check(model: str | None) -> None:
            if plan is not None:
                plan.check(model=model, question_digest=digest(self.question), primitive="filter")

        produced = stream_positions(
            items, prepare, executor, name=self.name, version=self.version, pack_size=self.pack_size, check_model=check
        )
        async with contextlib.aclosing(produced) as results:
            async for position, item, answer in results:
                if answer is None:
                    yield FilteredItem(item, None, None, position)
                else:
                    yield FilteredItem(item, answer.noul >= self.threshold, answer.noul, position)


def filter(  # noqa: A001 - shadows the builtin deliberately, as the module name does
    items: Iterable[T],
    question: NoulQ,
    *,
    backend: ExecutorLike,
    plan: Plan | Literal["auto"] | None = None,
    threshold: float = 0.5,
    pack_size: int = 25,
    render: Callable[[T], str] | None = None,
    key: Callable[[T], str] | None = None,
    name: str | None = None,
    version: int = 0,
    journal_path: str | Path | None = None,
) -> FilterResult[T]:
    """One-liner over `Filter`. A `journal_path` gives the call its own executor (and its own concurrency limiter)."""
    if plan == "auto":
        raise NotImplementedError("plan='auto' is not implemented for filter yet")
    runner = BackendExecutor(backend, pack_size=pack_size, journal_path=journal_path) if journal_path is not None else backend  # type: ignore[arg-type]
    try:
        return Filter(
            question, threshold=threshold, pack_size=pack_size, render=render, key=key, name=name, version=version, plan=plan
        ).run(items, runner)
    finally:
        if journal_path is not None:
            runner.close()  # type: ignore[union-attr]
