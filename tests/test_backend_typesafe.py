"""Translation between jephos.schema and typesafe-sdk's own question/answer classes.

to_sdk_question/from_sdk_answer are private methods on TypeSafeBackend (not
free functions): the SDK's Noul/Choice/Score classes are an implementation
detail of this one backend, never something the rest of jephos imports.
Constructing TypeSafeBackend with client=object() is fine here — these
methods never touch self._client, so no real client (and no API key) is
needed to test translation in isolation.
"""

from jephos.backend.typesafe import TypeSafeBackend
from jephos.schema import ChoiceQ, NoulA, NoulCriteria, NoulQ, ScoreA, ScoreQ


def _backend() -> TypeSafeBackend:
    return TypeSafeBackend(client=object())


def test_to_sdk_question_translates_score():
    from typesafe_sdk import Score

    sdk_q = _backend()._to_sdk_question(ScoreQ(instructions="How urgent?", criteria=["low", "high"]))
    assert isinstance(sdk_q, Score)
    assert sdk_q.instructions == "How urgent?"
    assert list(sdk_q.criteria) == ["low", "high"]


def test_to_sdk_question_translates_noul_with_and_without_criteria():
    from typesafe_sdk import Noul

    backend = _backend()
    bare = backend._to_sdk_question(NoulQ(instructions="Is this spam?"))
    assert isinstance(bare, Noul)
    assert bare.criteria is None

    described = backend._to_sdk_question(NoulQ(instructions="Is this spam?", criteria=NoulCriteria(true="ads", false="not ads")))
    assert described.criteria is not None
    assert (described.criteria["true"], described.criteria["false"]) == ("ads", "not ads")


def test_to_sdk_question_translates_choice():
    from typesafe_sdk import Choice

    sdk_q = _backend()._to_sdk_question(ChoiceQ(instructions="Which?", criteria={"a": None, "b": "the b one"}))
    assert isinstance(sdk_q, Choice)
    assert dict(sdk_q.criteria) == {"a": None, "b": "the b one"}


def test_from_sdk_answer_translates_each_type():
    from typesafe_sdk._core.response_types import ChoiceAnswer, NoulAnswer, ScoreAnswer

    backend = _backend()

    noul = backend._from_sdk_answer(NoulAnswer(noul=0.9))
    assert isinstance(noul, NoulA)
    assert noul.noul == 0.9

    choice = backend._from_sdk_answer(ChoiceAnswer(choice="a", confidence=0.8, probabilities={"a": 0.8, "b": 0.2}))
    assert choice.choice == "a"
    assert choice.probabilities == {"a": 0.8, "b": 0.2}

    score = backend._from_sdk_answer(
        ScoreAnswer(score=1.4, confidence=0.7, legend={0: "lo", 1: "mid", 2: "hi"}, probabilities={0: 0.1, 1: 0.6, 2: 0.3})
    )
    assert isinstance(score, ScoreA)
    assert score.score == 1.4
    assert score.probabilities == {0: 0.1, 1: 0.6, 2: 0.3}


def test_default_client_is_jev_latest_when_none_given():
    import os

    from typesafe_sdk import AsyncTypeSafeClient

    os.environ.setdefault("TYPESAFE_API_KEY", "test-key-for-construction-only")
    backend = TypeSafeBackend()
    assert isinstance(backend._client, AsyncTypeSafeClient)
