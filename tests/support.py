"""Test-only Backend implementations shared across test files. Not part of the public API."""

from __future__ import annotations

from collections.abc import Callable, Mapping

from jephos.backend import AskResult
from jephos.types import JSONContent, Limits, Question, ScoreA, ScoreQ


class DeterministicBackend:
    """Scores every ScoreQ from its instructions text, with no network and no fixture file.

    Unlike ReplayBackend, `fail_when` lets a test control exactly which
    calls raise — what split-on-failure and the bootstrap-pack tests need.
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
        self.received: list[Mapping[str, Question]] = []

    @property
    def limits(self) -> Limits:
        return self._limits

    async def ask(self, state: JSONContent, questions: Mapping[str, Question]) -> AskResult:
        self.calls += 1
        self.received.append(questions)
        if self._fail_when(questions):
            raise RuntimeError("DeterministicBackend: simulated failure")
        answers = {}
        for name, q in questions.items():
            assert isinstance(q, ScoreQ)
            text = q.instructions if isinstance(q.instructions, str) else repr(q.instructions)
            level = len(text) % len(q.criteria)
            probabilities = {i: (1.0 if i == level else 0.0) for i in range(len(q.criteria))}
            answers[name] = ScoreA(score=float(level), confidence=0.9, probabilities=probabilities)
        return AskResult(
            answers=answers,
            model=self.model,
            request_id=f"req-{self.calls}",
            input_tokens=10 * len(questions),
            output_tokens=5 * len(questions),
        )
