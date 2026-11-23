import contextlib
import gc
import json
import warnings

import pytest
from support import TableBackend

from jephos.algorithm import BackendExecutor, RoundResult, Usage, drive_with
from jephos.backend.base import Limits
from jephos.orchestration.runner import Ask
from jephos.primitives.label import Label, LabeledItem, LabelResult, build_asks, label, route, route_answers
from jephos.schema import ChoiceA, ChoiceQ, ScoreA, ScoreQ, choice, noul, score

LEVELS = ["young", "middle", "old"]
CRITERIA = {"young": "sounds young", "middle": "sounds middle-aged", "old": "sounds old"}


def _score(level: float, confidence: float = 0.95) -> ScoreA:
    return ScoreA(score=level, confidence=confidence, probabilities={0: 0.1, 1: 0.2, 2: 0.7})


def _pick(name: str, confidence: float = 0.9) -> ChoiceA:
    return ChoiceA(choice=name, confidence=confidence, probabilities={"young": 0.0, "middle": 0.0, "old": 0.0, name: confidence})


SCORES = {"Al": _score(0.2), "Mildred": _score(1.5), "Gertrude": _score(2.0, confidence=0.3)}
PICKS = {"Al": _pick("young"), "Mildred": _pick("old"), "Gertrude": _pick("middle", confidence=0.4)}


def _question():
    return score("How old-sounding is this name?", LEVELS)


def _choice_question():
    return choice("How old-sounding is this name?", CRITERIA)


class _NeverCalledBackend:
    limits = Limits()

    async def ask(self, state, questions):
        raise AssertionError("backend must not be called")


# --- route ---


def test_route_rounds_to_nearest_level_and_a_half_rounds_up():
    assert route(0.0, 3) == 0
    assert route(0.4, 3) == 0
    assert route(0.5, 3) == 1
    assert route(1.49, 3) == 1
    assert route(1.5, 3) == 2


def test_route_clamps_above_the_top_level():
    assert route(5.0, 3) == 2
    assert route(2.999, 3) == 2


# --- construction ---


def test_mismatched_outcomes_length_raises_before_any_request():
    with pytest.raises(ValueError, match="outcomes"):
        label(["Mildred"], _question(), outcomes=["only_one"], backend=_NeverCalledBackend())


def test_label_rejects_a_noul_question():
    with pytest.raises(TypeError, match="Score or Choice"):
        Label(noul("Is this old?"))  # type: ignore[arg-type]


def test_a_choice_rejects_outcomes_not_matching_its_criteria_keys():
    with pytest.raises(ValueError, match="do not match criteria keys"):
        Label(_choice_question(), outcomes=["young", "old"])


def test_a_shortlist_only_applies_to_a_choice():
    with pytest.raises(ValueError, match="Choice"):
        Label(_question(), shortlist=lambda item, k: [])


# --- build_asks / route_answers: pure ---


def test_build_asks_builds_a_score_ask_per_distinct_key_with_the_item_in_the_question():
    asks = build_asks(["k1", "k1", "k2"], {"k1": "Mildred", "k2": "Al"}, _question())

    assert [ask.key for ask in asks] == ["k1", "k2"]
    assert all(isinstance(ask, Ask) for ask in asks)
    assert isinstance(asks[0].question, ScoreQ)
    assert asks[0].question.instructions == {"question": "How old-sounding is this name?", "item": "Mildred"}
    assert list(asks[0].question.criteria) == LEVELS


def test_build_asks_restricts_a_choices_options_to_those_given_in_sorted_order():
    asks = build_asks(["k1"], {"k1": "Al"}, _choice_question(), {"k1": ["old", "young"]})

    assert isinstance(asks[0].question, ChoiceQ)
    assert asks[0].question.criteria == {"old": "sounds old", "young": "sounds young"}
    assert list(asks[0].question.criteria) == ["old", "young"]


def test_route_answers_score_rounds_to_levels_and_reports_scores_confidences_and_uncertain_positions():
    keys = ["k1", "k2", "k3", "k1"]
    answers = {"k1": _score(0.2), "k2": _score(1.5), "k3": _score(2.0, confidence=0.3)}

    outcomes, confidences, scores, failed, uncertain, routed = route_answers(keys, answers, _question(), LEVELS, 0.5)

    assert outcomes == ["young", "old", "old", "young"]
    assert confidences == [0.95, 0.95, 0.3, 0.95]
    assert scores == [0.2, 1.5, 2.0, 0.2]
    assert failed == ()
    assert uncertain == (2,)
    assert routed == {"young": [0, 3], "middle": [], "old": [1, 2]}


def test_route_answers_choice_uses_the_choice_directly_and_has_no_scores():
    outcomes, confidences, scores, failed, uncertain, routed = route_answers(
        ["k1", "k2"], {"k1": _pick("old"), "k2": _pick("young", confidence=0.4)}, _choice_question(), list(CRITERIA), 0.5
    )

    assert outcomes == ["old", "young"]
    assert confidences == [0.9, 0.4]
    assert scores == [None, None]
    assert failed == ()
    assert uncertain == (1,)
    assert routed == {"young": [1], "middle": [], "old": [0]}


def test_route_answers_marks_unanswered_positions_failed():
    outcomes, confidences, scores, failed, uncertain, routed = route_answers(
        ["k1", "k2"], {"k1": _score(0.0)}, _question(), LEVELS, 0.5
    )

    assert outcomes == ["young", None]
    assert confidences == [0.95, None]
    assert scores == [0.0, None]
    assert failed == (1,)
    assert uncertain == ()
    assert routed == {"young": [0], "middle": [], "old": []}


def test_the_algorithm_runs_without_a_backend_when_driven_with_canned_answers():
    def send(round_):
        answers = {ask.key: _score(2.0) for ask in round_.asks}
        return RoundResult(answers=answers, failed=(), usage=Usage(requests=1, judgments=len(answers)), model="canned")

    result = drive_with(Label(_question(), outcomes=LEVELS).run_steps(["Al", "Al"]), send)

    assert result.outcomes == ["old", "old"]
    assert result.model == "canned"
    assert result.run.judgments == 1


# --- run: Score ---


def test_label_score_aligns_outcomes_scores_confidences_and_routing_to_input_positions():
    backend = TableBackend(SCORES)

    result = label(["Mildred", "Al", "Gertrude", "Mildred"], _question(), outcomes=LEVELS, backend=backend)

    assert isinstance(result, LabelResult)
    assert result.items == ["Mildred", "Al", "Gertrude", "Mildred"]
    assert result.outcomes == ["old", "young", "old", "old"]
    assert result.scores == [1.5, 0.2, 2.0, 1.5]
    assert result.confidences == [0.95, 0.95, 0.3, 0.95]
    assert result.uncertain == (2,)
    assert result.routed == {"young": [1], "middle": [], "old": [0, 2, 3]}
    assert result.assignments == [("Mildred", "old"), ("Al", "young"), ("Gertrude", "old"), ("Mildred", "old")]
    assert result.failed == ()
    assert result.model == "table-model"
    assert result.plan is None
    assert result.run.judgments == 3  # the duplicate Mildred shares one judgment
    assert result.run.requests == 1
    assert backend.calls == 1
    assert len(backend.received[0][1]) == 3


def test_label_sends_the_question_and_item_as_the_request_content():
    backend = TableBackend(SCORES)

    label(["Mildred"], _question(), outcomes=LEVELS, backend=backend)

    state, questions = backend.received[0]
    assert state == ""
    (sent,) = questions.values()
    assert sent.instructions == {"question": "How old-sounding is this name?", "item": "Mildred"}
    assert list(sent.criteria) == LEVELS


def test_label_outcomes_default_to_the_level_indices():
    result = label(["Al", "Mildred"], _question(), backend=TableBackend(SCORES))

    assert result.outcomes == ["0", "2"]
    assert result.routed == {"0": [0], "1": [], "2": [1]}


def test_label_works_with_unhashable_items_through_render():
    backend = TableBackend(SCORES)
    items = [{"name": "Al"}, {"name": "Mildred"}]

    result = label(items, _question(), outcomes=LEVELS, render=lambda item: item["name"], backend=backend)

    assert result.assignments == [({"name": "Al"}, "young"), ({"name": "Mildred"}, "old")]


def test_label_key_makes_items_with_the_same_key_share_one_judgment():
    backend = TableBackend({"aaa": _score(0.0), "bbb": _score(2.0)})
    items = [("id1", "aaa"), ("id1", "bbb"), ("id2", "bbb")]

    result = label(items, _question(), outcomes=LEVELS, render=lambda i: i[1], key=lambda i: i[0], backend=backend)

    assert result.run.judgments == 2
    assert result.outcomes == ["young", "young", "old"]


def test_label_packs_items_into_fewer_requests_than_one_per_item():
    items = [f"name_{i}" for i in range(10)]
    table = {item: _score(1.0) for item in items}
    packed, unpacked = TableBackend(table), TableBackend(table)

    label(items, _question(), backend=packed, pack_size=4)
    label(items, _question(), backend=unpacked, pack_size=1)

    assert [len(questions) for _state, questions in packed.received] == [4, 4, 2]
    assert unpacked.calls == 10


def test_label_isolates_one_bad_item_by_splitting_and_reports_it_in_failed():
    backend = TableBackend(SCORES, bad_items=("Al",))

    result = label(["Mildred", "Al", "Gertrude"], _question(), outcomes=LEVELS, backend=backend, pack_size=3)

    assert result.failed == (1,)
    assert result.outcomes == ["old", None, "old"]
    assert result.scores == [1.5, None, 2.0]
    assert result.confidences == [0.95, None, 0.3]
    assert result.routed == {"young": [], "middle": [], "old": [0, 2]}
    assert result.assignments == [("Mildred", "old"), ("Gertrude", "old")]
    assert result.run.failed == 1


def test_label_empty_items_sends_nothing():
    result = label([], _question(), outcomes=LEVELS, backend=_NeverCalledBackend())

    assert result.items == []
    assert result.outcomes == []
    assert result.routed == {"young": [], "middle": [], "old": []}
    assert result.model is None
    assert result.run.requests == 0
    assert result.run.wall_time == 0.0


def test_label_writes_a_journal_when_journal_path_is_given(tmp_path):
    journal_path = tmp_path / "journal.jsonl"

    label(["Mildred", "Al"], _question(), backend=TableBackend(SCORES), journal_path=journal_path)

    with open(journal_path) as f:
        assert len([json.loads(line) for line in f]) == 2


def test_label_accepts_an_executor_and_accumulates_its_totals():
    executor = BackendExecutor(TableBackend(SCORES))

    Label(_question()).run(["Al"], executor)
    Label(_question()).run(["Mildred", "Gertrude"], executor)

    assert executor.totals().judgments == 3
    assert executor.totals().requests == 2


# --- run: Choice and shortlist ---


def test_label_choice_needs_no_outcomes_argument_and_leaves_scores_none():
    result = label(["Al", "Mildred", "Gertrude"], _choice_question(), backend=TableBackend(PICKS))

    assert result.outcomes == ["young", "old", "middle"]
    assert result.scores == [None, None, None]
    assert result.confidences == [0.9, 0.9, 0.4]
    assert result.uncertain == (2,)
    assert result.routed == {"young": [0], "middle": [2], "old": [1]}


def test_label_choice_sends_every_option_without_a_shortlist():
    backend = TableBackend(PICKS)

    label(["Al"], _choice_question(), backend=backend)

    (sent,) = backend.received[0][1].values()
    assert sent.criteria == CRITERIA


def test_label_with_a_shortlist_shows_each_item_only_its_best_options():
    backend = TableBackend(PICKS)
    shortlist_calls = []

    def shortlist(item, k):
        shortlist_calls.append((item, k))
        return {"Al": ["young", "middle", "old"], "Mildred": ["old", "middle", "young"]}[item]

    result = Label(_choice_question(), shortlist=shortlist, options_per_judgment=2).run(["Al", "Mildred"], backend)

    assert shortlist_calls == [("Al", 2), ("Mildred", 2)]
    sent = sorted(backend.received[0][1].values(), key=lambda q: q.instructions["item"])
    assert [list(q.criteria) for q in sent] == [["middle", "young"], ["middle", "old"]]
    assert result.outcomes == ["young", "old"]


def test_label_shortlist_with_different_options_for_equal_items_makes_separate_judgments():
    backend = TableBackend(PICKS)
    options = iter([["young", "old"], ["old", "middle"]])

    result = Label(_choice_question(), shortlist=lambda item, k: next(options), options_per_judgment=2).run(["Al", "Al"], backend)

    assert result.run.judgments == 2
    assert [list(q.criteria) for q in backend.received[0][1].values()] == [["old", "young"], ["middle", "old"]]


def test_fit_needs_a_choice_and_a_shortlist():
    with pytest.raises(ValueError, match="shortlist"):
        Label(_choice_question()).fit(["Al", "Mildred"], TableBackend(PICKS))


# --- stream ---


@pytest.mark.anyio
async def test_stream_score_yields_labeled_items_with_scores_and_positions():
    results = [r async for r in Label(_question(), outcomes=LEVELS).stream(["Al", "Mildred", "Gertrude"], TableBackend(SCORES))]

    assert all(isinstance(r, LabeledItem) for r in results)
    assert sorted(results, key=lambda r: r.position) == [
        LabeledItem("Al", "young", 0.2, 0.95, 0),
        LabeledItem("Mildred", "old", 1.5, 0.95, 1),
        LabeledItem("Gertrude", "old", 2.0, 0.3, 2),
    ]


@pytest.mark.anyio
async def test_stream_choice_yields_the_choice_with_no_score():
    results = [r async for r in Label(_choice_question()).stream(["Al", "Mildred", "Gertrude"], TableBackend(PICKS))]

    assert sorted(results, key=lambda r: r.position) == [
        LabeledItem("Al", "young", None, 0.9, 0),
        LabeledItem("Mildred", "old", None, 0.9, 1),
        LabeledItem("Gertrude", "middle", None, 0.4, 2),
    ]


@pytest.mark.anyio
async def test_stream_judges_duplicates_once_and_answers_every_position():
    backend = TableBackend(SCORES)

    results = [r async for r in Label(_question(), outcomes=LEVELS).stream(["Mildred"] * 3, backend)]

    assert sorted(r.position for r in results) == [0, 1, 2]
    assert {r.outcome for r in results} == {"old"}
    assert backend.received[0][1].keys() == {"i0"}


@pytest.mark.anyio
async def test_stream_yields_a_failed_item_with_none_after_the_rest():
    backend = TableBackend(SCORES, bad_items=("Al",))

    results = [r async for r in Label(_question(), outcomes=LEVELS, pack_size=1).stream(["Al", "Mildred"], backend)]

    assert results == [LabeledItem("Mildred", "old", 1.5, 0.95, 1), LabeledItem("Al", None, None, None, 0)]


@pytest.mark.anyio
async def test_stream_applies_the_shortlist_per_item():
    backend = TableBackend(PICKS)

    results = [
        r
        async for r in Label(
            _choice_question(), shortlist=lambda item, k: ["old", "young", "middle"], options_per_judgment=2
        ).stream(["Al"], backend)
    ]

    assert results == [LabeledItem("Al", "young", None, 0.9, 0)]
    (sent,) = backend.received[0][1].values()
    assert list(sent.criteria) == ["old", "young"]


@pytest.mark.anyio
async def test_stream_records_its_usage_on_the_executor():
    executor = BackendExecutor(TableBackend(SCORES))

    _ = [r async for r in Label(_question()).stream(["Al", "Mildred"], executor)]

    assert executor.totals().judgments == 2


@pytest.mark.anyio
async def test_stream_on_empty_input_yields_nothing():
    assert [r async for r in Label(_question()).stream([], TableBackend(SCORES))] == []


@pytest.mark.anyio
async def test_stream_closes_cleanly_on_early_aclose():
    items = [f"name_{i}" for i in range(20)]
    backend = TableBackend({item: _score(1.0) for item in items})

    # A leaked memory stream only warns from __del__, so force a collection to make a regression fail this test.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stream = Label(_question(), pack_size=1).stream(items, backend)
        async with contextlib.aclosing(stream):
            first = await anext(stream)
        del stream
        gc.collect()

    assert first is not None
    leaks = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert not leaks, [str(w.message) for w in leaks]
