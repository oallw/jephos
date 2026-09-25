"""Test-only Backend implementations shared across test files. Not part of the public API."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from jephos.backend.base import AskResult, Limits
from jephos.schema import ChoiceA, ChoiceQ, JSONContent, NoulA, NoulQ, Question, ScoreA, ScoreQ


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
