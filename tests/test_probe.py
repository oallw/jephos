import pytest

from jephos.probe import Probe, choice, noul, score
from jephos.schema import ChoiceQ, NoulQ, ScoreQ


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


def test_probe_score_serializes_to_wire_format():
    probe = Probe(
        name="era",
        version=1,
        question=score("How old-sounding is the name 'Mildred'?", ["young", "middle", "old"]),
    )
    assert probe.name == "era"
    assert probe.version == 1
    assert isinstance(probe.question, ScoreQ)


def test_probe_digest_is_deterministic_for_identical_content():
    a = Probe(name="era", version=1, question=score("q", ["young", "old"]))
    b = Probe(name="era", version=1, question=score("q", ["young", "old"]))
    assert a.digest == b.digest
    assert len(a.digest) == 64  # sha256 hex


def test_probe_digest_ignores_choice_dict_key_order():
    a = Probe(name="pick", version=1, question=choice("q", {"a": None, "b": "desc"}))
    b = Probe(name="pick", version=1, question=choice("q", {"b": "desc", "a": None}))
    assert a.digest == b.digest


def test_probe_digest_changes_when_criteria_changes():
    a = Probe(name="era", version=1, question=score("q", ["young", "old"]))
    b = Probe(name="era", version=1, question=score("q", ["young", "middle", "old"]))
    assert a.digest != b.digest


def test_probe_digest_ignores_name_and_version():
    # digest covers question content only; name/version are separate cache-key components (runner.py)
    a = Probe(name="era", version=1, question=score("q", ["young", "old"]))
    b = Probe(name="different_name", version=99, question=score("q", ["young", "old"]))
    assert a.digest == b.digest


def test_probe_is_frozen():
    probe = Probe(name="era", version=1, question=score("q", ["young", "old"]))
    with pytest.raises(AttributeError):
        probe.version = 2


def test_probe_name_and_version_default_to_inline_and_zero():
    probe = Probe(question=score("q", ["young", "old"]))
    assert probe.name == "inline"
    assert probe.version == 0
