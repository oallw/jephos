"""Backend protocol translating jephos questions to and from a Jev-compatible API.

Two implementations: TypeSafeBackend wraps an AsyncTypeSafeClient; ReplayBackend
replays a committed JSONL fixture — the test suite's network-free path, and
how a journal captured live gets reused. Not yet handled: the SDK's dict-form
questions (NoulModel/ChoiceModel/ScoreModel, tagged by a `type` key).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from typesafe_sdk import AsyncTypeSafeClient, Choice, Noul, Score
from typesafe_sdk import NoulCriteria as SdkNoulCriteria

from jephos.types import (
    Answer,
    ChoiceA,
    ChoiceQ,
    JSONContent,
    Limits,
    NoulA,
    NoulQ,
    Question,
    ScoreA,
    ScoreQ,
    answer_from_wire,
    digest,
)


@dataclass(frozen=True)
class AskResult:
    """One ask() call's answers plus the metadata the journal needs.

    `model` is the RESOLVED version, never an alias — deliberately the only
    place jephos learns it: a Backend.model_id property would need a value
    before any response exists, and "last call" state on a shared backend
    races once runner.py fires packs concurrently.
    """

    answers: Mapping[str, Answer]
    model: str
    request_id: str | None
    input_tokens: int | None
    output_tokens: int | None


class Backend(Protocol):
    @property
    def limits(self) -> Limits: ...

    async def ask(self, state: JSONContent, questions: Mapping[str, Question]) -> AskResult: ...


class TypeSafeBackend:
    """Wraps an existing AsyncTypeSafeClient — e.g. a pydantic-ai TypeSafeModel.client.

    Defers HTTP retry entirely to the client's own RetryPolicy; this backend does not retry.
    """

    def __init__(self, client: AsyncTypeSafeClient, *, limits: Limits | None = None) -> None:
        self._client = client
        self._limits = limits or Limits()

    @property
    def limits(self) -> Limits:
        return self._limits

    async def ask(self, state: JSONContent, questions: Mapping[str, Question]) -> AskResult:
        response = await self._client.system_one(
            state=state, questions={name: to_sdk_question(q) for name, q in questions.items()}
        )
        answers = {name: from_sdk_answer(answer) for name, answer in response.answers.items()}
        return AskResult(
            answers=answers,
            model=response.model,
            request_id=response.request_id,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )


def to_sdk_question(question: Question) -> Noul | Choice | Score:
    if isinstance(question, NoulQ):
        criteria = None
        if question.criteria is not None:
            criteria = SdkNoulCriteria(true=question.criteria.true, false=question.criteria.false)
        return Noul(instructions=question.instructions, criteria=criteria)
    if isinstance(question, ChoiceQ):
        return Choice(instructions=question.instructions, criteria=dict(question.criteria))
    return Score(instructions=question.instructions, criteria=list(question.criteria))


def from_sdk_answer(answer: object) -> Answer:
    if answer.type == "noul":
        return NoulA(noul=answer.noul)
    if answer.type == "choice":
        return ChoiceA(choice=answer.choice, confidence=answer.confidence, probabilities=dict(answer.probabilities))
    return ScoreA(score=answer.score, confidence=answer.confidence, probabilities=dict(answer.probabilities))


class ReplayBackend:
    """Replays a committed JSONL fixture instead of calling the network.

    Deterministic and free. Each line is matched by a content digest over
    its question's wire form (jephos.types.digest) — the digest runner.py's
    journal records per judgment, so a live-run journal doubles as a fixture.
    """

    def __init__(self, path: str | Path, *, limits: Limits | None = None) -> None:
        self._limits = limits or Limits()
        self.calls = 0
        self._fixture: dict[str, dict] = {}
        with open(path) as fixture_file:
            for line in fixture_file:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                self._fixture[record["question_digest"]] = record

    @property
    def limits(self) -> Limits:
        return self._limits

    async def ask(self, state: JSONContent, questions: Mapping[str, Question]) -> AskResult:
        self.calls += 1
        answers: dict[str, Answer] = {}
        model = ""
        request_id = None
        input_tokens = 0
        output_tokens = 0
        for name, question in questions.items():
            key = digest(question)
            if key not in self._fixture:
                raise KeyError(f"ReplayBackend fixture has no entry for question {name!r} (digest {key})")
            record = self._fixture[key]
            answers[name] = answer_from_wire(record["answer"])
            model = record["model"]
            request_id = record.get("request_id")
            input_tokens += record.get("input_tokens") or 0
            output_tokens += record.get("output_tokens") or 0
        return AskResult(
            answers=answers, model=model, request_id=request_id, input_tokens=input_tokens, output_tokens=output_tokens
        )
