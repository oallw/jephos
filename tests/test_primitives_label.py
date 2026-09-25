import pytest
from support import DeterministicBackend

from jephos.backend.base import Limits
from jephos.orchestration.runner import Ask
from jephos.primitives.label import LabelResult, build_asks, label, route, route_answers
from jephos.probe import Probe, choice, noul, score
from jephos.schema import ChoiceA, ScoreA

LEVELS = ["young", "middle", "old"]
CRITERIA = {"young": "sounds young", "middle": "sounds middle-aged", "old": "sounds old"}


def _probe() -> Probe:
    return Probe(name="era", version=1, question=score("How old-sounding is this name?", LEVELS))


def _choice_probe() -> Probe:
    return Probe(name="era_choice", version=1, question=choice("How old-sounding is this name?", CRITERIA))


def test_route_rounds_to_nearest_level_and_a_half_rounds_up():
    assert route(0.0, 3) == 0
    assert route(0.4, 3) == 0
    assert route(0.5, 3) == 1
    assert route(1.49, 3) == 1
    assert route(1.5, 3) == 2


def test_route_clamps_above_the_top_level():
    assert route(5.0, 3) == 2
    assert route(2.999, 3) == 2


class _NeverCalledBackend:
    limits = Limits()

    async def ask(self, state, questions):
        raise AssertionError("backend must not be called when outcomes length is invalid")


def test_mismatched_outcomes_length_raises_at_call_time_not_access_time():
    with pytest.raises(ValueError, match="outcomes"):
        label(["Mildred"], _probe(), outcomes=["only_one"], backend=_NeverCalledBackend())


def test_label_rejects_a_noul_probe():
    noul_probe = Probe(name="billing", version=1, question=noul("Is this about billing?"))
    with pytest.raises(TypeError, match="Score or Choice probe"):
        label(["x"], noul_probe, backend=_NeverCalledBackend())


def test_label_routes_items_scores_and_confidences():
    names = ["Al", "Mildred and Gertrude"]
    backend = DeterministicBackend()

    result = label(names, _probe(), outcomes=LEVELS, backend=backend)

    assert isinstance(result, LabelResult)
    assert set(result.assignments) == set(names)
    for name in names:
        outcome = result.assignments[name]
        assert outcome in LEVELS
        assert name in result.routed[outcome]
        assert result.scores[name] == LEVELS.index(outcome)
        assert 0 <= result.confidences[name] <= 1
    assert result.run.judgments == len(names)


def test_label_deduplicates_identical_items_into_one_judgment():
    backend = DeterministicBackend()

    result = label(["Mildred", "Mildred", "Mildred"], _probe(), backend=backend)

    assert backend.calls == 1
    _state, questions = backend.received[0]
    assert len(questions) == 1  # one unique judgment, not three
    assert result.run.judgments == 1
    assert len(result.assignments) == 1  # dict keyed by item; identical strings collapse


def test_label_uses_custom_render_and_key():
    # items are (id, text) tuples: hashable, so they work directly as
    # assignments/scores/confidences keys (label() keys those by item).
    backend = DeterministicBackend()
    items = [("id1", "aaa"), ("id2", "aaaaaaaaaa")]

    result = label(items, _probe(), render=lambda item: item[1], key=lambda item: item[0], backend=backend)

    assert backend.calls == 1
    assert set(result.assignments) == set(items)


def test_label_outcomes_default_to_level_indices():
    backend = DeterministicBackend()
    result = label(["x"], _probe(), backend=backend)
    assert set(result.routed) == {"0", "1", "2"}


def test_label_writes_a_journal_when_journal_path_is_given(tmp_path):
    import json

    journal_path = tmp_path / "journal.jsonl"
    label(["Mildred", "Al"], _probe(), backend=DeterministicBackend(), journal_path=journal_path)

    with open(journal_path) as f:
        lines = [json.loads(line) for line in f]
    assert len(lines) == 2


def test_label_sends_the_combined_question_and_item_as_the_request_content():
    """Both transformations, asserted on the actual request content: (1) items
    -> Asks combines the probe's fixed instructions with each item's
    rendered text; (2) answers -> outcomes reads the routed result back.
    """
    probe = _probe()
    backend = DeterministicBackend()

    result = label(["Mildred"], probe, outcomes=LEVELS, backend=backend)

    assert backend.calls == 1
    state, questions = backend.received[0]
    assert state == ""
    assert len(questions) == 1
    sent = next(iter(questions.values()))
    assert sent.instructions == {"question": probe.question.instructions, "item": "Mildred"}
    assert list(sent.criteria) == LEVELS

    assert result.assignments["Mildred"] == LEVELS[route(result.scores["Mildred"], len(LEVELS))]


def test_build_asks_is_pure_no_backend_or_io_involved():
    asks, groups = build_asks(["Mildred", "Mildred", "Al"], _probe())

    assert isinstance(asks, list)
    assert all(isinstance(a, Ask) for a in asks)
    assert len(asks) == 2  # deduplicated
    assert set(groups) == {a.key for a in asks}
    assert groups[next(k for k in groups if groups[k] == ["Mildred", "Mildred"])] == ["Mildred", "Mildred"]


def test_build_asks_rejects_a_noul_probe():
    noul_probe = Probe(name="billing", version=1, question=noul("Is this about billing?"))
    with pytest.raises(TypeError, match="Score or Choice probe"):
        build_asks(["x"], noul_probe)


def test_route_answers_is_pure_and_composes_with_build_asks():
    probe = _probe()
    asks, groups = build_asks(["Mildred", "Al"], probe)

    # A caller with their own scheduling (no orchestration.runner, no
    # backend) could produce these answers however it likes; route_answers
    # only needs them keyed like build_asks's groups.
    answers = {ask.key: ScoreA(score=2.0, confidence=0.9, probabilities={0: 0.0, 1: 0.0, 2: 1.0}) for ask in asks}

    routed = route_answers(groups, answers, probe, LEVELS)

    assert routed.assignments == {"Mildred": "old", "Al": "old"}
    assert routed.routed["old"] == ["Mildred", "Al"]
    assert routed.scores == {"Mildred": 2.0, "Al": 2.0}


def test_route_answers_excludes_items_missing_from_answers():
    probe = _probe()
    _asks, groups = build_asks(["Mildred"], probe)

    routed = route_answers(groups, {}, probe, LEVELS)  # nothing answered (e.g. a failed judgment)

    assert routed.assignments == {}
    assert routed.routed == {outcome: [] for outcome in LEVELS}


def test_route_answers_rejects_mismatched_outcomes():
    probe = _probe()
    _asks, groups = build_asks(["Mildred"], probe)
    with pytest.raises(ValueError, match="outcomes"):
        route_answers(groups, {}, probe, outcomes=["only_one"])


# --- Choice form ---


def test_build_asks_builds_a_choice_question_with_no_rounding_needed():
    asks, _groups = build_asks(["Mildred"], _choice_probe())

    assert len(asks) == 1
    sent = asks[0].question
    assert dict(sent.criteria) == CRITERIA
    assert sent.instructions == {"question": "How old-sounding is this name?", "item": "Mildred"}


def test_label_choice_does_not_need_an_outcomes_argument():
    # ChoiceQ.criteria is already dict[name, description] -- the outcomes
    # are its keys, unlike Score where outcomes names an unnamed level list.
    backend = DeterministicBackend()

    result = label(["Mildred"], _choice_probe(), backend=backend)

    assert set(result.routed) == set(CRITERIA)
    assert result.assignments["Mildred"] in CRITERIA


def test_label_choice_leaves_scores_empty():
    backend = DeterministicBackend()
    result = label(["Mildred", "Al"], _choice_probe(), backend=backend)

    assert result.scores == {}
    assert set(result.confidences) == {"Mildred", "Al"}  # confidence still populated


def test_label_choice_rejects_outcomes_not_matching_criteria_keys():
    with pytest.raises(ValueError, match="outcomes"):
        label(["Mildred"], _choice_probe(), outcomes=["not_a_real_outcome"], backend=_NeverCalledBackend())


def test_route_answers_choice_uses_the_answer_directly_no_rounding():
    probe = _choice_probe()
    asks, groups = build_asks(["Mildred", "Al"], probe)

    probabilities = {"young": 0.0, "middle": 0.05, "old": 0.95}
    answers = {ask.key: ChoiceA(choice="old", confidence=0.95, probabilities=probabilities) for ask in asks}

    routed = route_answers(groups, answers, probe)

    assert routed.assignments == {"Mildred": "old", "Al": "old"}
    assert routed.routed["old"] == ["Mildred", "Al"]
    assert routed.scores == {}  # no ScoreA-shaped value to report
    assert routed.confidences == {"Mildred": 0.95, "Al": 0.95}
