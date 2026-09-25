"""Named, versioned judgments — the unit criteria are written and reviewed at."""

from __future__ import annotations

from dataclasses import dataclass

from jephos.schema import ChoiceQ, JSONContent, NoulCriteria, NoulQ, Question, ScoreQ
from jephos.schema import digest as _digest


@dataclass(frozen=True)
class Probe:
    """A named, versioned question whose criteria live in the repository.

    `name` and `version` are part of every cache key (runner.py); bump
    `version` when `question`'s criteria change to invalidate judgments
    cached against the old wording. `digest` covers question content only —
    two probes with different names but identical questions share a digest.
    """

    name: str
    version: int
    question: Question

    @property
    def digest(self) -> str:
        return _digest(self.question)


def noul(
    instructions: JSONContent, *, true: JSONContent | None = None, false: JSONContent | None = None
) -> NoulQ:
    criteria = NoulCriteria(true=true, false=false) if (true is not None or false is not None) else None
    return NoulQ(instructions=instructions, criteria=criteria)


def choice(instructions: JSONContent, criteria: dict[str, JSONContent | None]) -> ChoiceQ:
    return ChoiceQ(instructions=instructions, criteria=criteria)


def score(instructions: JSONContent, criteria: list[JSONContent]) -> ScoreQ:
    return ScoreQ(instructions=instructions, criteria=criteria)
