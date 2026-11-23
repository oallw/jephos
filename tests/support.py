"""Test-only Backend implementations shared across test files. Not part of the public API."""

from __future__ import annotations

from collections.abc import Callable, Mapping

import anyio

from jephos.backend.base import AskResult, Limits
from jephos.schema import Answer, ChoiceA, ChoiceQ, JSONContent, NoulA, NoulQ, Question, ScoreA, ScoreQ


class DeterministicBackend:
    """Answers every ScoreQ/ChoiceQ deterministically from its instructions text, no network.

    Unlike ReplayBackend, `fail_when` lets a test control exactly which
    calls raise — what split-on-failure and the bootstrap-pack tests need.
    Every call's `(state, questions)` is kept in `received`, in order, so a
    test can assert on the actual content sent, not just how many calls
    happened.
    """

    def __init__(
        self,
        *,
        model: str = "jev-test",
        fail_when: Callable[[Mapping[str, Question]], bool] | None = None,
        limits: Limits | None = None,
    ) -> None:
        self.model = model
        self._fail_when = fail_when or (lambda questions: False)
        self._limits = limits or Limits(max_in_flight=4)
        self.calls = 0
        self.received: list[tuple[JSONContent, Mapping[str, Question]]] = []

    @property
    def limits(self) -> Limits:
        return self._limits

    async def ask(self, state: JSONContent, questions: Mapping[str, Question]) -> AskResult:
        self.calls += 1
        self.received.append((state, questions))
        if self._fail_when(questions):
            raise RuntimeError("DeterministicBackend: simulated failure")
        answers = {}
        for name, q in questions.items():
            text = q.instructions if isinstance(q.instructions, str) else repr(q.instructions)
            if isinstance(q, ScoreQ):
                level = len(text) % len(q.criteria)
                probabilities = {i: (1.0 if i == level else 0.0) for i in range(len(q.criteria))}
                answers[name] = ScoreA(score=float(level), confidence=0.9, probabilities=probabilities)
            elif isinstance(q, ChoiceQ):
                keys = list(q.criteria)
                chosen = keys[len(text) % len(keys)]
                probabilities = {k: (1.0 if k == chosen else 0.0) for k in keys}
                answers[name] = ChoiceA(choice=chosen, confidence=0.9, probabilities=probabilities)
            elif isinstance(q, NoulQ):
                answers[name] = NoulA(noul=(len(text) % 11) / 10.0)
            else:
                raise AssertionError(f"DeterministicBackend does not support {type(q).__name__}")
        return AskResult(
            answers=answers,
            model=self.model,
            request_id=f"req-{self.calls}",
            input_tokens=10 * len(questions),
            output_tokens=5 * len(questions),
        )


class LatencyBackend:
    """Like DeterministicBackend, but ask() sleeps `delay` seconds first —
    for exercising the packer's idle-timeout flush and completion-order
    behavior without real network latency. `delay` can be a float (every
    call sleeps the same amount) or a callable of the questions dict,
    for a backend whose latency varies per call (e.g. slower for a
    specific pack, to test that a faster pack's results arrive first).
    """

    def __init__(
        self,
        delay: float | Callable[[Mapping[str, Question]], float],
        *,
        model: str = "jev-test",
        limits: Limits | None = None,
    ) -> None:
        self._delegate = DeterministicBackend(model=model, limits=limits)
        self._delay = delay
        self.calls = 0
        self.received: list[tuple[JSONContent, Mapping[str, Question]]] = []

    @property
    def limits(self) -> Limits:
        return self._delegate.limits

    async def ask(self, state: JSONContent, questions: Mapping[str, Question]) -> AskResult:
        delay = self._delay(questions) if callable(self._delay) else self._delay
        await anyio.sleep(delay)
        self.calls += 1
        self.received.append((state, questions))
        return await self._delegate.ask(state, questions)


class TableBackend:
    """Answers each question from a table keyed by the item's text (`instructions["item"]`), so a test spells out the answer
    every item gets. A request containing any item in `bad_items` raises, which split-on-failure isolates to that item.
    Questions without an `item` payload (a Rank's Choice or gate) are answered from `table[None]` when given.
    """

    def __init__(
        self, table: Mapping[str | None, Answer], *, bad_items: tuple[str, ...] = (), model: str = "table-model"
    ) -> None:
        self.table = table
        self.bad_items = set(bad_items)
        self.model = model
        self.limits = Limits(max_in_flight=4)
        self.calls = 0
        self.received: list[tuple[JSONContent, Mapping[str, Question]]] = []

    async def ask(self, state: JSONContent, questions: Mapping[str, Question]) -> AskResult:
        self.calls += 1
        self.received.append((state, questions))
        items = {name: self._item(q) for name, q in questions.items()}
        if any(item in self.bad_items for item in items.values()):
            raise RuntimeError("TableBackend: simulated failure")
        answers = {name: self.table[item] for name, item in items.items() if item in self.table}
        return AskResult(
            answers=answers,
            model=self.model,
            request_id=f"req-{self.calls}",
            input_tokens=10 * len(questions),
            output_tokens=5 * len(questions),
        )

    @staticmethod
    def _item(question: Question) -> str | None:
        instructions = question.instructions
        return instructions.get("item") if isinstance(instructions, dict) else None


class WeightedChoiceBackend:
    """Answers a Rank's Choice by normalizing `weights` (rendered candidate text -> weight) over the options it was shown, and
    each gate (a Noul question, matched by its instructions text) from `gates`. Every request is kept in `received`.
    """

    def __init__(
        self, weights: Mapping[str, float], gates: Mapping[str, float] | None = None, *, limits: Limits | None = None
    ) -> None:
        self.weights = weights
        self.gates = gates or {}
        self.limits = limits or Limits(max_in_flight=4)
        self.calls = 0
        self.received: list[tuple[JSONContent, Mapping[str, Question]]] = []

    async def ask(self, state: JSONContent, questions: Mapping[str, Question]) -> AskResult:
        self.calls += 1
        self.received.append((state, questions))
        answers: dict[str, Answer] = {}
        for name, q in questions.items():
            if isinstance(q, ChoiceQ):
                total = sum(self.weights[text] for text in q.criteria.values())
                probabilities = {option: self.weights[text] / total for option, text in q.criteria.items()}
                best = max(probabilities, key=lambda option: probabilities[option])
                answers[name] = ChoiceA(choice=best, confidence=probabilities[best], probabilities=probabilities)
            elif isinstance(q, NoulQ):
                answers[name] = NoulA(noul=self.gates[str(q.instructions)])
        return AskResult(
            answers=answers, model="weighted-model", request_id=f"req-{self.calls}", input_tokens=100, output_tokens=20
        )
