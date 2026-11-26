"""rank: ranking. Put candidates in order by how well each answers one question, via one Choice over the set.

Typical uses: ordering candidate root causes among cascading diagnostics, ranking dependency-bump fixes where several apply,
re-ordering a retriever's top candidates. (Picking one outcome per item from a fixed set is `label`, not `rank`.)

One method: a Choice whose options are the candidates, read directly as a ranking. A Choice's probability concentrates on its
best few options, so the result promises only the top `top` positions; the rest are returned in input order. When the
candidates exceed what one request holds, windows of candidates each pick their best in one round and a final Choice orders
the winners. An optional gate (Noul questions) travels in the same request as the final Choice and says whether the ranking is
worth acting on: a Choice always picks something, even when nothing fits.

Naive approach: one request per candidate or per pair, costing O(n) or more requests and no way to tell a decisive pick from a
coin flip. `Rank` instead sends the whole set as one Choice, deduplicates identical candidates, and reports `separation` (top
probability over second) so a near-tie is visible. The Choice and its gate questions travel in one request, so a request that
fails takes the ranking and the gate with it.

Rank has no plan to fit: its reference (a judgment per pair) moves with how that question is phrased, so there is no stable
label-free target to tune against.

`build_asks` and `route_answers` are the algorithm's candidate transformations, kept as their own functions: a caller with their
own scheduling can reuse them without a backend. Neither does I/O.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, TypeVar

from jephos.algorithm import Algorithm, ExecutorLike, Round, Usage, drive_async, executor_for
from jephos.orchestration.runner import Ask
from jephos.primitives._common import executor_for_call, keyed, run_blocking
from jephos.results import Result
from jephos.schema import Answer, ChoiceA, ChoiceQ, Limits, NoulQ

T = TypeVar("T")
GATE_PREFIX = "gate:"


@dataclass(frozen=True)
class RankResult(Result[T]):
    head: tuple[int, ...]  # input positions of the top `top` candidates, best first
    tail: tuple[int, ...]  # the remaining positions, in input order: promised nothing about their relative order
    probability: Sequence[float | None]  # per input position; None where the choice failed
    confidence: float | None
    separation: float | None  # top probability over second; None when the runner-up has probability 0
    gate: Mapping[str, float]

    @property
    def head_items(self) -> list[T]:
        return [self.items[i] for i in self.head]


def build_asks(
    options: Mapping[str, str], question: ChoiceQ, gate: Mapping[str, NoulQ] | None = None, *, key: str = "choice"
) -> list[Ask]:
    """One Choice ask over the options (option name -> rendered text), plus one Noul ask per gate, all sent together."""
    asks = [Ask(key=key, question=ChoiceQ(instructions=question.instructions, criteria=dict(options)), together="final")]
    for gate_name, gate_question in (gate or {}).items():
        asks.append(Ask(key=f"{GATE_PREFIX}{gate_name}", question=gate_question, probe_name=gate_name, together="final"))
    return asks


def route_answers(answer: Answer | None) -> tuple[dict[str, float], float | None, float | None]:
    """A Choice answer -> option probabilities, confidence and separation."""
    if not isinstance(answer, ChoiceA):
        return {}, None, None
    ranked = sorted(answer.probabilities.values(), reverse=True)
    separation = None
    if len(ranked) >= 2:
        separation = None if ranked[1] == 0 else ranked[0] / ranked[1]
    return dict(answer.probabilities), answer.confidence, separation


class Rank(Generic[T]):
    def __init__(
        self,
        question: ChoiceQ,
        *,
        top: int = 10,
        gate: Mapping[str, NoulQ] | None = None,
        max_candidates_per_request: int | None = None,
        window: int = 10,
        finalists: int = 3,
        render: Callable[[T], str] | None = None,
        key: Callable[[T], str] | None = None,
        name: str | None = None,
        version: int = 0,
    ) -> None:
        if not isinstance(question, ChoiceQ):
            raise TypeError("Rank requires a Choice question")
        if question.criteria:
            raise ValueError("a Rank question must have empty criteria: Rank builds them from the candidates")
        for gate_name, gate_question in (gate or {}).items():
            if not isinstance(gate_question, NoulQ):
                raise TypeError(f"gate {gate_name!r} must be a Noul question")
        self.question = question
        self.top = top
        self.gate = dict(gate or {})
        self.max_candidates_per_request = max_candidates_per_request
        self.window = window
        self.finalists = finalists
        self._render = render
        self._key = key
        self.name = name
        self.version = version

    def run(self, candidates: Iterable[T], executor: ExecutorLike) -> RankResult[T]:
        return run_blocking(lambda: self.run_async(candidates, executor))

    async def run_async(self, candidates: Iterable[T], executor: ExecutorLike) -> RankResult[T]:
        limits = executor_for(executor).limits
        return await drive_async(self.run_steps(list(candidates), limits), executor)

    def run_steps(self, candidates: Sequence[T], limits: Limits | None = None) -> Algorithm[RankResult[T]]:
        """The algorithm with no I/O. `limits` caps the options in one request (default: the library default)."""
        limits = limits or Limits()
        cap = min(self.max_candidates_per_request or limits.max_options, limits.max_options)
        keys, rendered = keyed(candidates, self._render, self._key)
        distinct = list(rendered)  # option index = first-seen order
        if not distinct:
            return RankResult(
                items=[],
                model=None,
                failed=(),
                plan=None,
                run=Usage(),
                head=(),
                tail=(),
                probability=[],
                confidence=None,
                separation=None,
                gate={},
            )
        names = {k: f"c{i}" for i, k in enumerate(distinct)}
        options = {names[k]: rendered[k] for k in distinct}
        state = dict(options) if self.gate else ""
        usage = Usage()
        model: str | None = None
        local: dict[str, float] = {}

        if len(options) <= cap:
            final_options = options
        else:
            if self.finalists >= self.window:
                raise ValueError("finalists must be smaller than the window")
            names_list = list(options)
            windows = [names_list[i : i + self.window] for i in range(0, len(names_list), self.window)]
            if len(windows) * self.finalists > cap:
                raise ValueError(f"{len(options)} candidates need more than two stages of windows; narrow them first")
            rounds = [
                Round(
                    [
                        Ask(
                            key="choice",
                            question=ChoiceQ(instructions=self.question.instructions, criteria={n: options[n] for n in w}),
                        )
                    ],
                    self.name,
                    self.version,
                )
                for w in windows
            ]
            results = yield rounds
            usage = Usage.parallel([r.usage for r in results])
            finalist_names: list[str] = []
            for w, result in zip(windows, results, strict=True):
                model = model or result.model
                probs, _, _ = route_answers(result.answers.get("choice"))
                local.update(probs)
                ordered = sorted(w, key=lambda n: (-probs.get(n, 0.0), names_list.index(n)))
                finalist_names.extend(ordered[: self.finalists])
            final_options = {n: options[n] for n in finalist_names}
            state = dict(final_options) if self.gate else ""

        final = yield Round(build_asks(final_options, self.question, self.gate), self.name, self.version, state=state)
        usage, model = usage + final.usage, model or final.model
        probs, confidence, separation = route_answers(final.answers.get("choice"))
        gate_readings = {g: final.answers[f"{GATE_PREFIX}{g}"].noul for g in self.gate if f"{GATE_PREFIX}{g}" in final.answers}

        windowed = final_options is not options
        final_failed = not probs
        probability_of = {**local, **probs}  # the last judgment that covered an option wins
        order = sorted(
            names.values(),
            key=lambda n: (n not in final_options, -(probs.get(n, 0.0) if n in final_options else local.get(n, 0.0)), int(n[1:])),
        )
        rank_of = {n: r for r, n in enumerate(order)}
        position_option = [names[k] for k in keys]
        # A windowed ranking needs its final Choice: without it the finalists were never compared with each other, and options
        # outside the finals have probabilities on another scale, so nothing is ranked.
        have = [n in probability_of and not (windowed and final_failed) for n in position_option]
        eligible = [h and (not windowed or position_option[i] in final_options) for i, h in enumerate(have)]
        by_position = sorted(range(len(keys)), key=lambda i: (rank_of[position_option[i]], i))
        by_position = [i for i in by_position if eligible[i]]
        head = tuple(by_position[: self.top])
        in_head = set(head)
        tail = tuple(i for i in range(len(keys)) if i not in in_head)
        failed = tuple(i for i in range(len(keys)) if not have[i])
        return RankResult(
            items=list(candidates),
            model=model,
            failed=failed,
            plan=None,
            run=usage,
            head=head,
            tail=tail,
            probability=[probability_of.get(n) for n in position_option],
            confidence=confidence,
            separation=separation,
            gate=gate_readings,
        )


def rank(
    candidates: Iterable[T],
    question: ChoiceQ,
    *,
    backend: ExecutorLike,
    top: int = 10,
    gate: Mapping[str, NoulQ] | None = None,
    render: Callable[[T], str] | None = None,
    key: Callable[[T], str] | None = None,
    name: str | None = None,
    version: int = 0,
    journal_path: str | Path | None = None,
    resume: bool = False,
) -> RankResult[T]:
    """One-liner over `Rank`. A `journal_path` gives the call its own executor (and its own concurrency limiter);
    `resume=True` answers from that journal what it already holds instead of asking again."""
    runner = executor_for_call(backend, journal_path, resume)
    try:
        return Rank(question, top=top, gate=gate, render=render, key=key, name=name, version=version).run(candidates, runner)
    finally:
        if journal_path is not None:
            runner.close()  # type: ignore[union-attr]


__all__ = ["Rank", "RankResult", "build_asks", "rank", "route_answers"]
