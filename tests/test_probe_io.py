import json

import pytest

from jephos.probe_io import load_probe, probe_outcomes
from jephos.schema import ChoiceQ, NoulQ, ScoreQ


def _write(tmp_path, name, content):
    path = tmp_path / name
    path.write_text(json.dumps(content))
    return path


def test_load_probe_noul_without_criteria(tmp_path):
    path = _write(tmp_path, "p.json", {
        "name": "is_safe", "version": 1, "type": "noul",
        "instructions": "Is this fix safe?",
    })
    probe = load_probe(path)
    assert probe.name == "is_safe"
    assert probe.version == 1
    assert isinstance(probe.question, NoulQ)
    assert probe.question.criteria is None


def test_load_probe_noul_with_criteria(tmp_path):
    path = _write(tmp_path, "p.json", {
        "name": "is_safe", "version": 1, "type": "noul",
        "instructions": "Is this fix safe?",
        "criteria": {"true": "mechanical rename", "false": "changes behavior"},
    })
    probe = load_probe(path)
    assert probe.question.criteria.true == "mechanical rename"
    assert probe.question.criteria.false == "changes behavior"


def test_load_probe_score(tmp_path):
    path = _write(tmp_path, "p.json", {
        "name": "era", "version": 1, "type": "score",
        "instructions": "How old-sounding?",
        "criteria": ["young", "middle", "old"],
    })
    probe = load_probe(path)
    assert isinstance(probe.question, ScoreQ)
    assert probe.question.criteria == ("young", "middle", "old")


def test_load_probe_choice(tmp_path):
    path = _write(tmp_path, "p.json", {
        "name": "pick", "version": 1, "type": "choice",
        "instructions": "Which one?",
        "criteria": {"a": None, "b": "the b option"},
    })
    probe = load_probe(path)
    assert isinstance(probe.question, ChoiceQ)
    assert dict(probe.question.criteria) == {"a": None, "b": "the b option"}


def test_load_probe_rejects_an_unknown_type(tmp_path):
    path = _write(tmp_path, "p.json", {"name": "x", "version": 1, "type": "bogus", "instructions": "q"})
    with pytest.raises(ValueError, match="bogus"):
        load_probe(path)


def test_probe_outcomes_reads_the_outcomes_field(tmp_path):
    path = _write(tmp_path, "p.json", {
        "name": "era", "version": 1, "type": "score", "instructions": "q",
        "criteria": ["a", "b"], "outcomes": ["low", "high"],
    })
    assert probe_outcomes(path) == ["low", "high"]


def test_probe_outcomes_is_none_when_the_field_is_absent(tmp_path):
    path = _write(tmp_path, "p.json", {
        "name": "is_safe", "version": 1, "type": "noul", "instructions": "q",
    })
    assert probe_outcomes(path) is None


def test_load_probe_missing_required_field_is_a_clean_value_error(tmp_path):
    path = _write(tmp_path, "p.json", {"version": 1, "type": "noul", "instructions": "q"})  # no "name"
    with pytest.raises(ValueError, match=r"missing required field 'name'") as excinfo:
        load_probe(path)
    assert str(path) in str(excinfo.value)


def test_load_probe_missing_version_field_is_a_clean_value_error(tmp_path):
    path = _write(tmp_path, "p.json", {"name": "x", "type": "noul", "instructions": "q"})  # no "version"
    with pytest.raises(ValueError, match=r"missing required field 'version'") as excinfo:
        load_probe(path)
    assert str(path) in str(excinfo.value)


def test_load_probe_missing_type_field_is_a_clean_value_error(tmp_path):
    path = _write(tmp_path, "p.json", {"name": "x", "version": 1, "instructions": "q"})  # no "type"
    with pytest.raises(ValueError, match=r"missing required field 'type'"):
        load_probe(path)


def test_load_probe_missing_instructions_field_is_a_clean_value_error(tmp_path):
    path = _write(tmp_path, "p.json", {"name": "x", "version": 1, "type": "noul"})  # no "instructions"
    with pytest.raises(ValueError, match=r"missing required field 'instructions'"):
        load_probe(path)


def test_load_probe_choice_missing_criteria_field_is_a_clean_value_error(tmp_path):
    path = _write(tmp_path, "p.json", {"name": "x", "version": 1, "type": "choice", "instructions": "q"})
    with pytest.raises(ValueError, match=r"missing required field 'criteria'"):
        load_probe(path)


def test_probe_outcomes_rejects_a_non_list_outcomes_field(tmp_path):
    path = _write(tmp_path, "p.json", {
        "name": "era", "version": 1, "type": "score", "instructions": "q",
        "criteria": ["a", "b"], "outcomes": "low,high",  # a bare string, not a list
    })
    with pytest.raises(ValueError, match=r"must be a list"):
        probe_outcomes(path)


def test_load_probe_round_trips_with_the_probe_constructor(tmp_path):
    from jephos.probe import Probe, score

    path = _write(tmp_path, "p.json", {
        "name": "era", "version": 3, "type": "score", "instructions": "How old-sounding?",
        "criteria": ["young", "old"],
    })
    loaded = load_probe(path)
    direct = Probe(name="era", version=3, question=score("How old-sounding?", ["young", "old"]))
    assert loaded.digest == direct.digest
    assert (loaded.name, loaded.version) == (direct.name, direct.version)
