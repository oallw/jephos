"""filter: selection. Keep the items that match; discard the rest.

Typical uses: auto-applying the mechanically-safe fixes from a dependency bump while sending the rest to review, keeping only
the log lines that match an incident. (Choosing among several known *outcomes* is `label`, not `filter`.)

One form: a yes/no Noul question. An item is kept when P(yes) clears `threshold`. The threshold is the caller's decision: jephos
does not fit it, since that needs labels. `near_threshold` lists the items within `band` of it, so a caller sees how many sit
where a small change of shape could move them. `FilterResult.p_yes` carries every item's probability, so a caller can
re-threshold locally without re-asking.

Packing many questions into one request is where the savings are, and `pack_size` is the knob `fit` tunes. It asks the slice
one question per request as the reference, asks a seeded random half of it that way a second time to measure the model's own
run-to-run noise, and asks the whole slice at each candidate pack size (5, 25 and 100, capped at the slice, plus the current
pack size). The estimate is the reference's P(yes) credited where the packed run keeps an item and 1 - P(yes) where it discards
it, over the same for the reference's own decisions; the flip rate and mean change in P(yes) are reported beside it. A pack
size is chosen when the estimate's bootstrap lower bound reaches the tolerance and its flip rate is no larger than a 95% upper
bound on the noise run's plus one item, so packing is not refused for drift the model has on its own. The largest such pack
size wins; when none passes, the plan keeps the current pack size and says so.

Naive approach: one request per item, synchronously. For n items that is O(n) requests with no reuse across identical items and
no protection against one bad item losing the whole run. `Filter` instead:

- packs several items into one request (the question carries the item, so packs stay valid for any size the model accepts;
  each question still repeats its instructions, so packing saves requests and per-request overhead, not question text);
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
import math
import random
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Generic, Literal, NamedTuple, Self, TypeVar

from jephos.algorithm import Algorithm, ExecutorLike, Round, Usage, drive_async
from jephos.orchestration.runner import Ask
from jephos.plan import DEFAULT_TOLERANCE, CandidateEstimate, Plan, current_version
from jephos.primitives._common import (
    ResultStream,
    StreamTally,
    check_warmup,
    executor_for_call,
    keyed,
    run_blocking,
    stream_positions,
    warm_stream,
)
from jephos.results import Result
from jephos.schema import Answer, NoulQ, digest

T = TypeVar("T")
LADDER = (5, 25, 100)
BOOTSTRAPS = 1000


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
    shape: Literal["reference", "planned"] = "planned"  # "reference": answered one per request by a warm-up fit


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


def noise_ceiling(flip_rate: float, n: int, z: float = 1.645) -> float:
    """One-sided 95% Wilson upper bound on the model's own flip rate, measured as `flip_rate` over `n` repeated items.

    A point estimate would be no floor: a half-slice with a true noise of a fraction of a percent often shows zero flips, and
    an equally noisy packed run would then be refused for noise it shares with the reference.
    """
    if n == 0:
        return 0.0
    z2 = z * z
    centre = flip_rate + z2 / (2 * n)
    spread = z * math.sqrt(flip_rate * (1 - flip_rate) / n + z2 / (4 * n * n))
    return min(1.0, (centre + spread) / (1 + z2 / n))


class Filter(Generic[T]):
    """Knobs a plan may set: `pack_size`."""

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
        return run_blocking(lambda: self.fit_async(sample, executor, tolerance=tolerance, seed=seed))

    async def fit_async(
        self, sample: Sequence[T], executor: ExecutorLike, *, tolerance: float = DEFAULT_TOLERANCE, seed: int = 0
    ) -> Self:
        return await drive_async(self.fit_steps(list(sample), tolerance=tolerance, seed=seed), executor)

    def fit_steps(self, sample: Sequence[T], *, tolerance: float = DEFAULT_TOLERANCE, seed: int = 0) -> Algorithm[Self]:
        """Ask the slice one question per request, half of it again, and at every candidate pack size, all in one step; then
        keep the largest pack size that holds.

        Units are distinct judgments, so duplicate items count once. A candidate's failed judgment earns no credit and counts as
        a flip. Every round is `fresh`: a resumed journal does not record pack size, so it would otherwise answer the
        candidates and the repeat with the reference's own answers and measure no noise at all.
        """
        fitted, _ = yield from self._fit_steps_with_reference(sample, tolerance=tolerance, seed=seed)
        return fitted

    def _fit_steps_with_reference(
        self, sample: Sequence[T], *, tolerance: float = DEFAULT_TOLERANCE, seed: int = 0
    ) -> Algorithm[tuple[Self, dict[str, Answer]]]:
        """`fit_steps`, also returning the reference round's answers by judgment key, so a warm-up stream need not ask the
        sample again."""
        keys, rendered = keyed(sample, self._render, self._key)
        asks = build_asks(keys, rendered, self.question)
        n = len(asks)
        if n < 2:
            raise ValueError("fit needs at least two distinct items in the sample")
        rng = random.Random(seed)
        half = sorted(rng.sample(range(n), max(1, n // 2)))
        sizes = sorted({min(p, n) for p in (*LADDER, self.pack_size)} - {1})

        reference_round = Round(asks, self.name, self.version, pack_size=1, fresh=True)
        repeat_round = Round([asks[i] for i in half], self.name, self.version, pack_size=1, fresh=True)
        candidate_rounds = [Round(asks, self.name, self.version, pack_size=p, fresh=True) for p in sizes]
        reference, repeat, *results = yield [reference_round, repeat_round, *candidate_rounds]

        t = self.threshold
        p_ref = {a.key: reference.answers[a.key].noul for a in asks if a.key in reference.answers}
        usable = list(p_ref)
        if len(usable) < 2:
            raise ValueError("fit could not get reference answers for enough of the sample")
        best = {k: p if p >= t else 1 - p for k, p in p_ref.items()}
        ref_tokens = reference.usage.input_tokens or 1

        def estimate(answers: Mapping[str, Answer], units: list[str]) -> tuple[float, float, float, float]:
            """Decision-credit ratio, its bootstrap lower bound, flip rate and mean |change in P(yes)| over `units`."""
            credit: dict[str, float] = {}
            flipped: dict[str, bool] = {}
            shift: list[float] = []
            for k in units:
                p = p_ref[k]
                if k not in answers:
                    credit[k], flipped[k] = 0.0, True
                    continue
                q = answers[k].noul
                credit[k] = p if q >= t else 1 - p
                flipped[k] = (q >= t) != (p >= t)
                shift.append(abs(q - p))
            denominator = sum(best[k] for k in units)
            point = sum(credit.values()) / denominator if denominator else 0.0
            ratios: list[float] = []
            for _ in range(BOOTSTRAPS):
                draw = rng.choices(units, k=len(units))
                d = sum(best[k] for k in draw)
                ratios.append(sum(credit[k] for k in draw) / d if d else 0.0)
            ratios.sort()
            flip_rate = sum(flipped.values()) / len(units)
            return point, ratios[int(0.05 * BOOTSTRAPS)], flip_rate, sum(shift) / len(shift) if shift else 0.0

        repeat_units = [asks[i].key for i in half if asks[i].key in p_ref]
        if repeat_units:
            noise_point, noise_lower, noise_flips, noise_shift = estimate(repeat.answers, repeat_units)
        else:
            noise_point, noise_lower, noise_flips, noise_shift = 1.0, 1.0, 0.0, 0.0
        ceiling = noise_ceiling(noise_flips, len(repeat_units))
        allowed = ceiling + 1 / len(usable)
        noise = CandidateEstimate(
            {"pack_size": 1},
            noise_point,
            noise_lower,
            repeat.usage.input_tokens / ref_tokens,
            f"noise floor: pack_size=1 asked again on {len(repeat_units)} of {len(usable)} items; "
            f"flip_rate={noise_flips:.4f} flip_rate_upper={ceiling:.4f} mean_abs_p_shift={noise_shift:.4f}",
        )

        evaluated: list[CandidateEstimate] = []
        passing: list[CandidateEstimate] = []
        for p, result in zip(sizes, results, strict=True):
            point, lower, flips, shift = estimate(result.answers, usable)
            holds = lower >= tolerance and flips <= allowed + 1e-9
            reason = (
                "passes"
                if holds
                else "lower bound below the tolerance"
                if lower < tolerance
                else f"flip rate above the noise floor's {allowed:.4f}"
            )
            candidate = CandidateEstimate(
                {"pack_size": p},
                point,
                lower,
                result.usage.input_tokens / ref_tokens,
                f"{reason}; flip_rate={flips:.4f} mean_abs_p_shift={shift:.4f}",
            )
            evaluated.append(candidate)
            if holds:
                passing.append(candidate)

        chosen = max(passing, key=lambda c: c.knobs["pack_size"], default=None)
        if chosen is None:
            current = min(self.pack_size, n)
            kept = next((c for c in evaluated if c.knobs["pack_size"] == current), None)
            knobs = {"pack_size": self.pack_size}
            if kept is None:  # the current pack size is 1: the reference itself
                quality, lower, cost = 1.0, 1.0, 1.0
                noise = replace(noise, note=f"kept: no pack size passed; {noise.note}")
            else:
                quality, lower, cost = kept.quality_kept, kept.quality_lower or 0.0, kept.cost_ratio or 1.0
                evaluated = [replace(c, note=f"kept: no pack size passed; {c.note}") if c is kept else c for c in evaluated]
        else:
            knobs = dict(chosen.knobs)
            quality, lower, cost = chosen.quality_kept, chosen.quality_lower or 0.0, chosen.cost_ratio or 1.0
        plan = Plan(
            primitive="filter",
            knobs=knobs,
            tolerance=tolerance,
            metric="decision_credit_ratio",
            quality_kept=quality,
            quality_lower=lower,
            cost_ratio=cost,
            model=reference.model or next((r.model for r in (repeat, *results) if r.model is not None), None),
            question_digest=digest(self.question),
            shortlist_id=None,
            sample_size=len(usable),
            seed=seed,
            candidates=(noise, *evaluated),
            jephos_version=current_version(),
        )
        return self.with_plan(plan), dict(reference.answers)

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

    def stream(
        self,
        items: Iterable[T] | AsyncIterator[T],
        executor: ExecutorLike,
        *,
        warmup: int | None = None,
        warmup_timeout: float | None = None,
        tolerance: float = DEFAULT_TOLERANCE,
        seed: int = 0,
    ) -> ResultStream[FilteredItem[T]]:
        """One FilteredItem per input item as its judgment completes (a failed one has `kept=None`, after the rest; a failed
        warm-up item comes after the other warm-up items, before the items that follow them).

        Without `warmup` the stream runs under the plan already set. With `warmup=n` it holds back the first `n` items (the
        first ones, not a random draw, so a time-ordered input's start stands in for the rest), fits the pack size on them,
        yields them from the fit's one-question-per-request answers marked `shape="reference"`, then streams the rest under
        the fitted plan. `warmup_timeout` (seconds) bounds the wait for those items: when it passes, or the input ends
        first, the fit uses what has arrived if that is at least 20 items, and otherwise every item streams on this
        filter's own settings, with a warning logged. Items with the same key share one judgment, except that an item after
        the warm-up is asked anew rather than answered from a warm-up item's reference answer.
        """
        check_warmup(warmup, warmup_timeout, self.plan)
        if warmup is None:
            return ResultStream(lambda out: self._stream(items, executor, 0, out.tally()), plan=self.plan)

        async def fit(sample: list[T], runner: ExecutorLike) -> tuple[Filter[T], list[Answer | None]]:
            steps = self._fit_steps_with_reference(sample, tolerance=tolerance, seed=seed)
            fitted, reference = await drive_async(steps, runner)
            keys, _ = keyed(sample, self._render, self._key)
            return fitted, [reference.get(k) for k in keys]

        def continue_with(
            selector: Filter[T], rest: AsyncIterator[T], start: int, tally: StreamTally
        ) -> AsyncIterator[FilteredItem[T]]:
            return selector._stream(rest, executor, start, tally)

        return ResultStream(
            lambda out: warm_stream(
                items,
                executor,
                out,
                warmup=warmup,
                warmup_timeout=warmup_timeout,
                fit=fit,
                reference=lambda item, answer, position: self._filtered(item, answer, position, "reference"),
                continue_with=continue_with,
                defaults=self,
            )
        )

    def _filtered(
        self, item: T, answer: Answer | None, position: int, shape: Literal["reference", "planned"] = "planned"
    ) -> FilteredItem[T]:
        if answer is None:
            return FilteredItem(item, None, None, position, shape)
        return FilteredItem(item, answer.noul >= self.threshold, answer.noul, position, shape)

    async def _stream(
        self, items: Iterable[T] | AsyncIterator[T], executor: ExecutorLike, start: int, tally: StreamTally
    ) -> AsyncIterator[FilteredItem[T]]:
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
            items,
            prepare,
            executor,
            name=self.name,
            version=self.version,
            pack_size=self.pack_size,
            check_model=check,
            start=start,
            tally=tally,
        )
        async with contextlib.aclosing(produced) as results:
            async for position, item, answer in results:
                yield self._filtered(item, answer, position)


def filter(  # noqa: A001 - shadows the builtin deliberately, as the module name does
    items: Iterable[T],
    question: NoulQ,
    *,
    backend: ExecutorLike,
    plan: Plan | Literal["auto"] | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
    fit_on: int = 200,
    threshold: float = 0.5,
    pack_size: int = 25,
    render: Callable[[T], str] | None = None,
    key: Callable[[T], str] | None = None,
    name: str | None = None,
    version: int = 0,
    journal_path: str | Path | None = None,
    resume: bool = False,
) -> FilterResult[T]:
    """One-liner over `Filter`. `plan="auto"` fits the pack size on the first `fit_on` items first, then runs all of them.
    A `journal_path` gives the call its own executor (and its own concurrency limiter); `resume=True` answers from that
    journal what it already holds instead of asking again (a fit is always asked anew)."""
    runner = executor_for_call(backend, journal_path, resume, pack_size)
    items = list(items)
    try:
        selector = Filter(
            question,
            threshold=threshold,
            pack_size=pack_size,
            render=render,
            key=key,
            name=name,
            version=version,
            plan=plan if isinstance(plan, Plan) else None,
        )
        if plan == "auto":
            selector = selector.fit(items[:fit_on], runner, tolerance=tolerance)
        return selector.run(items, runner)
    finally:
        if journal_path is not None:
            runner.close()  # type: ignore[union-attr]
