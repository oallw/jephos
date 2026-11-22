from types import MappingProxyType

import pytest

from jephos.schema import ChoiceQ, Limits, NoulCriteria, NoulQ, ScoreQ, choice, digest, noul, score, to_wire


def test_score_q_rejects_fewer_than_two_levels():
    with pytest.raises(ValueError, match="at least two levels"):
        ScoreQ(instructions="rate it", criteria=[])
    with pytest.raises(ValueError, match="at least two levels"):
        ScoreQ(instructions="rate it", criteria=["only"])


def test_score_q_rejects_none_level():
    with pytest.raises(ValueError, match="may not be None"):
        ScoreQ(instructions="rate it", criteria=["low", None, "high"])


def test_score_q_criteria_is_immutable_tuple():
    q = ScoreQ(instructions="rate it", criteria=["low", "high"])
    assert q.criteria == ("low", "high")
    with pytest.raises(AttributeError):
        q.criteria = ("changed",)  # frozen dataclass


def test_choice_q_criteria_is_immutable_mapping():
    q = ChoiceQ(instructions="pick one", criteria={"a": None, "b": "desc"})
    assert isinstance(q.criteria, MappingProxyType)
    with pytest.raises(TypeError):
        q.criteria["c"] = "new"  # mapping proxy rejects writes


def test_noul_q_criteria_defaults_to_none():
    q = NoulQ(instructions="is this true?")
    assert q.criteria is None


def test_to_wire_score():
    q = ScoreQ(instructions="How old-sounding is this name?", criteria=["young", "middle", "old"])
    assert to_wire(q) == {
        "type": "score",
        "instructions": "How old-sounding is this name?",
        "criteria": ["young", "middle", "old"],
    }


def test_to_wire_noul_without_criteria_omits_the_field():
    q = NoulQ(instructions="Is this about billing?")
    assert to_wire(q) == {"type": "noul", "instructions": "Is this about billing?"}


def test_to_wire_noul_with_criteria_preserves_explicit_none():
    q = NoulQ(instructions="Is this about billing?", criteria=NoulCriteria(true="Billing question", false=None))
    assert to_wire(q) == {
        "type": "noul",
        "instructions": "Is this about billing?",
        "criteria": {"true": "Billing question", "false": None},
    }


def test_to_wire_choice_preserves_none_descriptions():
    q = ChoiceQ(instructions="Which one?", criteria={"a": None, "b": "the b option"})
    assert to_wire(q) == {
        "type": "choice",
        "instructions": "Which one?",
        "criteria": {"a": None, "b": "the b option"},
    }


def test_digest_is_deterministic_and_content_sensitive():
    a = ScoreQ(instructions="rate it", criteria=["low", "high"])
    b = ScoreQ(instructions="rate it", criteria=["low", "high"])
    c = ScoreQ(instructions="rate it", criteria=["low", "medium", "high"])
    assert digest(a) == digest(b)
    assert len(digest(a)) == 64  # sha256 hex
    assert digest(a) != digest(c)


def test_limits_holds_the_three_named_fields():
    limits = Limits(max_in_flight=8, max_state_bytes=28_000, max_options=255)
    assert (limits.max_in_flight, limits.max_state_bytes, limits.max_options) == (8, 28_000, 255)


def test_score_constructor_builds_score_q():
    q = score("How old-sounding is this name?", ["young", "middle", "old"])
    assert isinstance(q, ScoreQ)
    assert q.criteria == ("young", "middle", "old")


def test_noul_constructor_without_criteria():
    q = noul("Is this about billing?")
    assert isinstance(q, NoulQ)
    assert q.criteria is None


def test_noul_constructor_with_criteria():
    q = noul("Is this about billing?", true="Billing question", false="Not billing")
    assert q.criteria is not None
    assert (q.criteria.true, q.criteria.false) == ("Billing question", "Not billing")


def test_choice_constructor_builds_choice_q():
    q = choice("Which one?", {"a": None, "b": "the b option"})
    assert isinstance(q, ChoiceQ)
    assert dict(q.criteria) == {"a": None, "b": "the b option"}
