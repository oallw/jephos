import json

import pytest

from jephos.backend import ReplayBackend, from_sdk_answer, to_sdk_question
from jephos.types import ChoiceQ, NoulA, NoulCriteria, NoulQ, ScoreA, ScoreQ, digest


def test_to_sdk_question_translates_score():
    from typesafe_sdk import Score

    q = ScoreQ(instructions="How urgent?", criteria=["low", "high"])
    sdk_q = to_sdk_question(q)
    assert isinstance(sdk_q, Score)
    assert sdk_q.instructions == "How urgent?"
    assert list(sdk_q.criteria) == ["low", "high"]


def test_to_sdk_question_translates_noul_with_and_without_criteria():
    from typesafe_sdk import Noul

    bare = to_sdk_question(NoulQ(instructions="Is this spam?"))
    assert isinstance(bare, Noul)
    assert bare.criteria is None

    described = to_sdk_question(NoulQ(instructions="Is this spam?", criteria=NoulCriteria(true="ads", false="not ads")))
    assert described.criteria is not None
    assert (described.criteria["true"], described.criteria["false"]) == ("ads", "not ads")


def test_to_sdk_question_translates_choice():
    from typesafe_sdk import Choice

    sdk_q = to_sdk_question(ChoiceQ(instructions="Which?", criteria={"a": None, "b": "the b one"}))
    assert isinstance(sdk_q, Choice)
    assert dict(sdk_q.criteria) == {"a": None, "b": "the b one"}


def test_from_sdk_answer_translates_each_type():
    from typesafe_sdk._core.response_types import ChoiceAnswer, NoulAnswer, ScoreAnswer

    noul = from_sdk_answer(NoulAnswer(noul=0.9))
    assert isinstance(noul, NoulA)
    assert noul.noul == 0.9

    choice = from_sdk_answer(ChoiceAnswer(choice="a", confidence=0.8, probabilities={"a": 0.8, "b": 0.2}))
    assert choice.choice == "a"
    assert choice.probabilities == {"a": 0.8, "b": 0.2}

    score = from_sdk_answer(ScoreAnswer(score=1.4, confidence=0.7, legend={0: "lo", 1: "mid", 2: "hi"}, probabilities={0: 0.1, 1: 0.6, 2: 0.3}))
    assert score.score == 1.4
    assert score.probabilities == {0: 0.1, 1: 0.6, 2: 0.3}


def _write_fixture(path, records):
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def test_replay_backend_returns_recorded_answers_and_counts_calls(tmp_path):
    q = ScoreQ(instructions="How urgent?", criteria=["low", "high"])
    fixture = tmp_path / "fixture.jsonl"
    _write_fixture(
        fixture,
        [
            {
                "question_digest": digest(q),
                "model": "jev-1.13.0",
                "request_id": "req-1",
                "answer": {"type": "score", "score": 1.0, "confidence": 0.9, "probabilities": {"0": 0.1, "1": 0.9}},
                "input_tokens": 42,
                "output_tokens": 7,
            }
        ],
    )
    backend = ReplayBackend(fixture)

    import anyio

    async def run():
        return await backend.ask("", {"only": q})

    result = anyio.run(run)

    assert backend.calls == 1
    assert result.model == "jev-1.13.0"
    assert result.request_id == "req-1"
    assert result.input_tokens == 42
    assert result.output_tokens == 7
    assert isinstance(result.answers["only"], ScoreA)
    assert result.answers["only"].score == 1.0


def test_replay_backend_raises_on_unrecorded_question(tmp_path):
    fixture = tmp_path / "fixture.jsonl"
    _write_fixture(fixture, [])
    backend = ReplayBackend(fixture)

    import anyio

    async def run():
        return await backend.ask("", {"only": ScoreQ(instructions="unseen", criteria=["a", "b"])})

    with pytest.raises(KeyError):
        anyio.run(run)
