"""label: classification. One outcome per item, picked from a fixed, known set.

Typical uses: triaging call sites for a stale feature flag, filing a support ticket into an existing category, choosing a
severity. (An *unknown* partition, discovered rather than picked from, is `group`, not `label`.)

Two forms:

- Score: the rubric's levels are the outcomes, so there is no threshold to fit. `outcomes` names the levels (a rubric is a flat,
  ordered list); a Score is rounded to its nearest level and a Jev rubric holds at most ten.
- Choice: pick one of several named outcomes directly, no ordering and no rounding; the criteria's keys are the outcomes.

With many outcomes a Choice repeats every option on every item. When the caller supplies a `shortlist` (their own retrieval over
the options), each item is shown only its `options_per_judgment` best options, and that count is the knob `fit` tunes. It asks
the full-option question on a slice as the reference, then each count from the smallest up, and stops at the first whose
one-sided 95% bootstrap lower bound on quality kept reaches the tolerance; when none does, the plan keeps every option. Quality
kept is the expected accuracy of the reshape's picks over the reference's, both scored against one posterior per item, with no
labels: where the reshape was shown the reference's pick, the average of the two runs' probabilities, so a reshape that beats
the reference (fewer distractors) is credited; where it was not, the reference's probabilities alone, so a shortlist that misses
the answer is charged. Items no option fits still count when the two runs disagree on them, which pulls the estimate down.

Naive approach: one request per item, every option on every item. `Label` instead packs items, deduplicates identical ones,
isolates a failing item with split-on-failure, and with a shortlist shows each item a few options.

`build_asks` and `route_answers` are the algorithm's item transformations, kept as their own functions: a caller with their own
scheduling can reuse them without a backend. Neither does I/O.
"""

from __future__ import annotations

import contextlib
import copy
import hashlib
import random
from collections.abc import AsyncIterator, Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Literal, NamedTuple, Self, TypeVar

from jephos.algorithm import Algorithm, ExecutorLike, Round, Usage, drive_async
from jephos.candidates import Shortlist
from jephos.orchestration.runner import Ask
from jephos.plan import DEFAULT_TOLERANCE, CandidateEstimate, Plan, current_version
from jephos.primitives._common import (
    ResultStream,
    StreamTally,
    call_hook,
    check_warmup,
    executor_for_call,
    keyed,
    run_blocking,
    stream_positions,
    warm_stream,
)
from jephos.results import Result
from jephos.schema import Answer, ChoiceA, ChoiceQ, ScoreA, ScoreQ, digest

T = TypeVar("T")
LADDER = (5, 10, 20, 40, 80)
BOOTSTRAPS = 1000


def route(score: float, n_levels: int) -> int:
    """Round a Score to its nearest rubric level, clamped to the top level. A half rounds up."""
    return min(int(score + 0.5), n_levels - 1)


@dataclass(frozen=True)
class LabelResult(Result[T]):
    outcomes: Sequence[str | None]  # per input position; None where the judgment failed
    confidences: Sequence[float | None]
    scores: Sequence[float | None]  # None per position for a Choice question
    uncertain: tuple[int, ...]  # positions below `uncertain_below` confidence: where a reshape would disagree with brute force
    routed: Mapping[str, Sequence[int]]  # outcome -> input positions

    @property
    def assignments(self) -> list[tuple[T, str]]:
        """(item, outcome) for every position that was answered."""
        return [(self.items[i], o) for i, o in enumerate(self.outcomes) if o is not None]


class LabeledItem(NamedTuple, Generic[T]):
    item: T
    outcome: str | None  # None when the judgment failed
    score: float | None
    confidence: float | None
    position: int
    shape: Literal["reference", "planned"] = "planned"  # "reference": answered with every option by a warm-up fit


def _resolve_outcomes(question: ScoreQ | ChoiceQ, outcomes: Sequence[str] | None) -> list[str]:
    if isinstance(question, ScoreQ):
        levels = question.criteria
        resolved = list(outcomes) if outcomes is not None else [str(i) for i in range(len(levels))]
        if len(resolved) != len(levels):
            raise ValueError(f"outcomes has {len(resolved)} entries but {len(levels)} levels are defined")
        return resolved
    if isinstance(question, ChoiceQ):
        names = list(question.criteria)
        if outcomes is not None and set(outcomes) != set(names):
            raise ValueError(f"outcomes {sorted(outcomes)} do not match criteria keys {sorted(names)}")
        return list(outcomes) if outcomes is not None else names
    raise TypeError("Label requires a Score or Choice question")


def _ask_question(question: ScoreQ | ChoiceQ, text: str, options: Sequence[str] | None = None) -> ScoreQ | ChoiceQ:
    payload = {"question": question.instructions, "item": text}
    if isinstance(question, ScoreQ):
        return ScoreQ(instructions=payload, criteria=question.criteria)
    names = list(question.criteria) if options is None else sorted(options)  # a fixed order, so reruns send the same question
    return ChoiceQ(instructions=payload, criteria={n: question.criteria[n] for n in names})


def build_asks(
    keys: Sequence[str],
    rendered: Mapping[str, str],
    question: ScoreQ | ChoiceQ,
    options_by_key: Mapping[str, Sequence[str]] | None = None,
) -> list[Ask]:
    """One Ask per distinct key; the item goes in the question, not state. `options_by_key` restricts a Choice's options."""
    return [
        Ask(key=k, question=_ask_question(question, rendered[k], options_by_key[k] if options_by_key else None))
        for k in dict.fromkeys(keys)
    ]


def route_answers(
    keys: Sequence[str],
    answers: Mapping[str, Answer],
    question: ScoreQ | ChoiceQ,
    outcome_names: Sequence[str],
    uncertain_below: float,
) -> tuple[list[str | None], list[float | None], list[float | None], tuple[int, ...], tuple[int, ...], dict[str, list[int]]]:
    """Per-position outcome, confidence and score, then failed and uncertain positions and the outcome -> positions map."""
    outcomes: list[str | None] = []
    confidences: list[float | None] = []
    scores: list[float | None] = []
    routed: dict[str, list[int]] = {name: [] for name in outcome_names}
    for i, k in enumerate(keys):
        answer = answers.get(k)
        if answer is None:
            outcomes.append(None)
            confidences.append(None)
            scores.append(None)
            continue
        if isinstance(answer, ScoreA):
            outcome = outcome_names[route(answer.score, len(question.criteria))]
            scores.append(answer.score)
        else:
            outcome = answer.choice
            scores.append(None)
        outcomes.append(outcome)
        confidences.append(answer.confidence)
        routed.setdefault(outcome, []).append(i)
    failed = tuple(i for i, o in enumerate(outcomes) if o is None)
    uncertain = tuple(i for i, c in enumerate(confidences) if c is not None and c < uncertain_below)
    return outcomes, confidences, scores, failed, uncertain, routed


def _options_key(rendered: str, options: Sequence[str]) -> str:
    return hashlib.sha256((rendered + "\x00" + "\x00".join(sorted(options))).encode("utf-8")).hexdigest()


def _credit(p_ref: Mapping[str, float], ref_pick: str, shown: Sequence[str], answer: Answer | None) -> tuple[float, float]:
    """(chance the reshape's pick is right, chance the reference's pick is right) for one item, under one posterior.

    Where the reshape was shown the reference's pick, both runs weighed the same two options, so the posterior is the average of
    their probabilities; where it was not, the reshape's probabilities say nothing about that option and the reference's stand
    alone. A failed reshape answer earns nothing.
    """
    if not isinstance(answer, ChoiceA):
        return 0.0, p_ref.get(ref_pick, 0.0)
    if ref_pick not in shown:
        return p_ref.get(answer.choice, 0.0), p_ref.get(ref_pick, 0.0)
    q = answer.probabilities
    return (p_ref.get(answer.choice, 0.0) + q.get(answer.choice, 0.0)) / 2, (p_ref.get(ref_pick, 0.0) + q.get(ref_pick, 0.0)) / 2


def _ratio_with_lower_bound(credit: Sequence[tuple[float, float]], rng: random.Random) -> tuple[float, float]:
    """Sum of the first column over the second, and its one-sided 95% bootstrap lower bound (items resampled as pairs)."""
    den = sum(b for _, b in credit)
    point = sum(a for a, _ in credit) / den if den else 0.0
    ratios: list[float] = []
    for _ in range(BOOTSTRAPS):
        draw = rng.choices(credit, k=len(credit))
        d = sum(b for _, b in draw)
        ratios.append(sum(a for a, _ in draw) / d if d else 0.0)
    ratios.sort()
    return point, ratios[int(0.05 * BOOTSTRAPS)]


class Label(Generic[T]):
    """Knobs a plan may set: `options_per_judgment` (needs a shortlist)."""

    plan: Plan | None

    def __init__(
        self,
        question: ScoreQ | ChoiceQ,
        *,
        outcomes: Sequence[str] | None = None,
        shortlist: Shortlist | None = None,
        shortlist_id: str | None = None,
        options_per_judgment: int | None = None,
        uncertain_below: float = 0.5,
        pack_size: int = 25,
        render: Callable[[T], str] | None = None,
        key: Callable[[T], str] | None = None,
        name: str | None = None,
        version: int = 0,
        plan: Plan | None = None,
    ) -> None:
        """`shortlist(item, k)` is called for every item before any request is sent; `shortlist_id` fingerprints it so a plan
        fitted with a different one is refused."""
        self.outcome_names = _resolve_outcomes(question, outcomes)
        if shortlist is not None and not isinstance(question, ChoiceQ):
            raise ValueError("a shortlist only applies to a Choice question")
        self.question = question
        self.shortlist = shortlist
        self.shortlist_id = shortlist_id
        self.uncertain_below = uncertain_below
        self.pack_size = pack_size
        self._render = render
        self._key = key
        self.name = name
        self.version = version
        self.plan = plan
        self.options_per_judgment = (
            plan.knobs.get("options_per_judgment", options_per_judgment) if plan is not None else options_per_judgment
        )

    def with_plan(self, plan: Plan) -> Self:
        clone = copy.copy(self)
        clone.plan = plan
        clone.options_per_judgment = plan.knobs.get("options_per_judgment")
        return clone

    # -- running ---------------------------------------------------------------------------------------------------

    def run(self, items: Iterable[T], executor: ExecutorLike) -> LabelResult[T]:
        return run_blocking(lambda: self.run_async(items, executor))

    async def run_async(self, items: Iterable[T], executor: ExecutorLike) -> LabelResult[T]:
        items = list(items)
        candidates = await self._candidates(items, self.options_per_judgment)
        return await drive_async(self.run_steps(items, candidates), executor)

    async def _candidates(self, items: Sequence[T], k: int | None) -> list[Sequence[str]] | None:
        """The shortlisted options per item, or None when the run uses every option."""
        if self.shortlist is None or k is None:
            return None
        shortlist = self.shortlist
        return await call_hook(lambda: [list(shortlist(item, k))[:k] for item in items])

    def run_steps(self, items: Sequence[T], candidates: Sequence[Sequence[str]] | None = None) -> Algorithm[LabelResult[T]]:
        """The algorithm with no I/O. `candidates` are the shortlisted options per item, already computed. With a plan, one
        question is asked first so the plan can be checked against the model that answers before the rest are sent."""
        keys, rendered = keyed(items, self._render, self._key)
        options_by_key: dict[str, Sequence[str]] | None = None
        if candidates is not None:
            options_by_key = {}
            keys = []
            render_fn = self._render or str
            rendered = {}
            for item, options in zip(items, candidates, strict=True):
                text = render_fn(item)
                k = _options_key(self._key(item) if self._key else text, options)
                keys.append(k)
                rendered.setdefault(k, text)
                options_by_key.setdefault(k, options)
        asks = build_asks(keys, rendered, self.question, options_by_key)
        answers: dict[str, Answer] = {}
        usage = Usage()
        model: str | None = None
        rest = asks
        if self.plan is not None and asks:
            first = yield Round(asks[:1], self.name, self.version, pack_size=1)
            model, usage = first.model, usage + first.usage
            answers.update(first.answers)
            self.plan.check(model=model, question_digest=digest(self.question), shortlist_id=self.shortlist_id, primitive="label")
            rest = asks[1:]
        if rest:
            result = yield Round(rest, self.name, self.version, pack_size=self.pack_size)
            model = model or result.model
            usage = usage + result.usage
            answers.update(result.answers)
        outcomes, confidences, scores, failed, uncertain, routed = route_answers(
            keys, answers, self.question, self.outcome_names, self.uncertain_below
        )
        return LabelResult(
            items=list(items),
            model=model,
            failed=failed,
            plan=self.plan,
            run=usage,
            outcomes=outcomes,
            confidences=confidences,
            scores=scores,
            uncertain=uncertain,
            routed=routed,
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
    ) -> ResultStream[LabeledItem[T]]:
        """One LabeledItem per input item as its judgment completes (a failed one has `outcome=None`, after the rest; a failed
        warm-up item comes after the other warm-up items, before the items that follow them).

        Without `warmup` the stream runs under the plan already set. With `warmup=n` (a Choice question with a shortlist)
        it holds back the first `n` items (the first ones, not a random draw, so a time-ordered input's start stands in for
        the rest), fits the option count on them, yields them from the fit's every-option answers marked
        `shape="reference"`, then streams the rest under the fitted plan. `warmup_timeout` (seconds) bounds the wait for
        those items: when it passes, or the input ends first, the fit uses what has arrived if that is at least 20 items,
        and otherwise every item streams on this label's own settings, with a warning logged. A shortlist is applied per
        item. Items with the same key share one judgment, except that an item after the warm-up is asked anew rather than
        answered from a warm-up item's reference answer.
        """
        check_warmup(warmup, warmup_timeout, self.plan)
        if warmup is None:
            return ResultStream(lambda out: self._stream(items, executor, 0, out.tally()), plan=self.plan)
        self._require_fittable()

        async def fit(sample: list[T], runner: ExecutorLike) -> tuple[Label[T], list[Answer | None]]:
            fitted, reference = await self._fit_with_reference_async(sample, runner, tolerance=tolerance, seed=seed)
            keys, _ = keyed(sample, self._render, self._key)
            return fitted, [reference.get(k) for k in keys]

        def continue_with(
            labeler: Label[T], rest: AsyncIterator[T], start: int, tally: StreamTally
        ) -> AsyncIterator[LabeledItem[T]]:
            return labeler._stream(rest, executor, start, tally)

        return ResultStream(
            lambda out: warm_stream(
                items,
                executor,
                out,
                warmup=warmup,
                warmup_timeout=warmup_timeout,
                fit=fit,
                reference=lambda item, answer, position: self._labeled(item, answer, position, "reference"),
                continue_with=continue_with,
                defaults=self,
            )
        )

    def _labeled(
        self, item: T, answer: Answer | None, position: int, shape: Literal["reference", "planned"] = "planned"
    ) -> LabeledItem[T]:
        if answer is None:
            return LabeledItem(item, None, None, None, position, shape)
        if isinstance(answer, ScoreA):
            outcome = self.outcome_names[route(answer.score, len(self.question.criteria))]
            return LabeledItem(item, outcome, answer.score, answer.confidence, position, shape)
        return LabeledItem(item, answer.choice, None, answer.confidence, position, shape)

    async def _stream(
        self, items: Iterable[T] | AsyncIterator[T], executor: ExecutorLike, start: int, tally: StreamTally
    ) -> AsyncIterator[LabeledItem[T]]:
        render = self._render or str
        k = self.options_per_judgment
        shortlist = self.shortlist
        plan = self.plan

        async def prepare(item: T) -> tuple[str, ScoreQ | ChoiceQ]:
            text = render(item)
            base = self._key(item) if self._key else text
            if shortlist is None or k is None:
                return hashlib.sha256(base.encode("utf-8")).hexdigest(), _ask_question(self.question, text)
            options = (await call_hook(lambda: list(shortlist(item, k))))[:k]
            return _options_key(base, options), _ask_question(self.question, text, options)

        def check(model: str | None) -> None:
            if plan is not None:
                plan.check(model=model, question_digest=digest(self.question), shortlist_id=self.shortlist_id, primitive="label")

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
                yield self._labeled(item, answer, position)

    # -- fitting ---------------------------------------------------------------------------------------------------

    def fit(self, sample: Sequence[T], executor: ExecutorLike, *, tolerance: float = DEFAULT_TOLERANCE, seed: int = 0) -> Self:
        return run_blocking(lambda: self.fit_async(sample, executor, tolerance=tolerance, seed=seed))

    async def fit_async(
        self, sample: Sequence[T], executor: ExecutorLike, *, tolerance: float = DEFAULT_TOLERANCE, seed: int = 0
    ) -> Self:
        fitted, _ = await self._fit_with_reference_async(sample, executor, tolerance=tolerance, seed=seed)
        return fitted

    def _require_fittable(self) -> None:
        if self.shortlist is None or not isinstance(self.question, ChoiceQ):
            raise ValueError("fit needs a Choice question and a shortlist: there is nothing to reshape without them")

    async def _fit_with_reference_async(
        self, sample: Sequence[T], executor: ExecutorLike, *, tolerance: float, seed: int
    ) -> tuple[Self, dict[str, Answer]]:
        sample = list(sample)
        self._require_fittable()
        shortlist = self.shortlist
        n_options = len(self.question.criteria)
        candidates = await call_hook(lambda: [list(shortlist(item, n_options)) for item in sample])  # type: ignore[misc]
        steps = self._fit_steps_with_reference(sample, candidates, tolerance=tolerance, seed=seed)
        return await drive_async(steps, executor)

    def fit_steps(
        self, sample: Sequence[T], candidates: Sequence[Sequence[str]], *, tolerance: float = DEFAULT_TOLERANCE, seed: int = 0
    ) -> Algorithm[Self]:
        """Ask the full-option question on `sample`, then each option count from the smallest up; stop at the first that holds.

        `candidates` are the shortlisted options per sample item, best first, at least as long as the largest count tried. The
        counts are asked one round at a time, so a count larger than the one chosen is never paid for.
        """
        fitted, _ = yield from self._fit_steps_with_reference(sample, candidates, tolerance=tolerance, seed=seed)
        return fitted

    def _fit_steps_with_reference(
        self, sample: Sequence[T], candidates: Sequence[Sequence[str]], *, tolerance: float = DEFAULT_TOLERANCE, seed: int = 0
    ) -> Algorithm[tuple[Self, dict[str, Answer]]]:
        """`fit_steps`, also returning the reference round's answers by judgment key, so a warm-up stream need not ask the
        sample again."""
        question = self.question
        if not isinstance(question, ChoiceQ):
            raise ValueError("fit needs a Choice question")
        sample = list(sample)
        n_options = len(question.criteria)
        render = self._render or str
        texts = [render(item) for item in sample]

        keys, rendered = keyed(sample, self._render, self._key)
        reference = yield Round(
            build_asks(keys, rendered, question), self.name, self.version, pack_size=self.pack_size, fresh=True
        )
        p_ref: list[Mapping[str, float] | None] = [
            reference.answers[k].probabilities if isinstance(reference.answers.get(k), ChoiceA) else None for k in keys
        ]
        ref_pick = [a.choice if isinstance(a := reference.answers.get(k), ChoiceA) else None for k in keys]
        usable = [i for i, p in enumerate(p_ref) if p is not None]
        if len(usable) < 2:
            raise ValueError("fit could not get reference answers for enough of the sample")

        rng = random.Random(seed)
        ref_tokens = reference.usage.input_tokens or 1
        evaluated: list[CandidateEstimate] = []
        chosen: CandidateEstimate | None = None
        for k in (k for k in LADDER if k < n_options):
            options_by_key: dict[str, Sequence[str]] = {}
            k_keys: list[str] = []
            for text, options in zip(texts, candidates, strict=True):
                key = _options_key(text, options[:k])
                k_keys.append(key)
                options_by_key.setdefault(key, options[:k])
            seen_text = {kk: t for kk, t in zip(k_keys, texts, strict=True)}
            result = yield Round(
                build_asks(k_keys, seen_text, question, options_by_key),
                self.name,
                self.version,
                pack_size=self.pack_size,
                fresh=True,
            )
            credit = [
                _credit(p_ref[i], ref_pick[i], candidates[i][:k], result.answers.get(k_keys[i]))  # type: ignore[arg-type]
                for i in usable
            ]
            point, lower = _ratio_with_lower_bound(credit, rng)
            evaluated.append(CandidateEstimate({"options_per_judgment": k}, point, lower, result.usage.input_tokens / ref_tokens))
            if lower >= tolerance:
                chosen = evaluated[-1]
                break
        if chosen is None:
            knobs = {"options_per_judgment": None}
            quality, lower, cost = 1.0, 1.0, 1.0
        else:
            knobs = dict(chosen.knobs)
            quality, lower, cost = chosen.quality_kept, chosen.quality_lower or 0.0, chosen.cost_ratio or 1.0
        plan = Plan(
            primitive="label",
            knobs=knobs,
            tolerance=tolerance,
            metric="pooled_expected_accuracy_ratio",
            quality_kept=quality,
            quality_lower=lower,
            cost_ratio=cost,
            model=reference.model,
            question_digest=digest(question),
            shortlist_id=self.shortlist_id,
            sample_size=len(usable),
            seed=seed,
            candidates=tuple(evaluated),
            jephos_version=current_version(),
        )
        return self.with_plan(plan), dict(reference.answers)


def label(
    items: Iterable[T],
    question: ScoreQ | ChoiceQ,
    *,
    backend: ExecutorLike,
    outcomes: Sequence[str] | None = None,
    shortlist: Shortlist | None = None,
    shortlist_id: str | None = None,
    plan: Plan | Literal["auto"] | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
    fit_on: int = 200,
    pack_size: int = 25,
    render: Callable[[T], str] | None = None,
    key: Callable[[T], str] | None = None,
    name: str | None = None,
    version: int = 0,
    journal_path: str | Path | None = None,
    resume: bool = False,
) -> LabelResult[T]:
    """One-liner over `Label`. `plan="auto"` fits on the first `fit_on` items first (needs a shortlist), then runs all of them.
    A `journal_path` gives the call its own executor (and its own concurrency limiter); `resume=True` answers from that
    journal what it already holds instead of asking again (a fit is always asked anew)."""
    runner = executor_for_call(backend, journal_path, resume, pack_size)
    items = list(items)
    try:
        labeler = Label(
            question,
            outcomes=outcomes,
            shortlist=shortlist,
            shortlist_id=shortlist_id,
            pack_size=pack_size,
            render=render,
            key=key,
            name=name,
            version=version,
            plan=plan if isinstance(plan, Plan) else None,
        )
        if plan == "auto":
            labeler = labeler.fit(items[:fit_on], runner, tolerance=tolerance)
        return labeler.run(items, runner)
    finally:
        if journal_path is not None:
            runner.close()  # type: ignore[union-attr]


__all__ = ["Label", "LabelResult", "LabeledItem", "build_asks", "label", "route", "route_answers"]
