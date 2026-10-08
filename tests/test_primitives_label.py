import contextlib
import gc
import warnings

import anyio
import pytest
from support import DeterministicBackend

from jephos.backend.base import Limits
from jephos.orchestration.runner import Ask, RunStats
from jephos.primitives.label import (
    LabeledItem,
    LabelResult,
    build_asks,
    label,
    label_async,
    label_stream,
    route,
    route_answers,
)
from jephos.schema import ChoiceA, ScoreA, choice, noul, score

LEVELS = ["young", "middle", "old"]
CRITERIA = {"young": "sounds young", "middle": "sounds middle-aged", "old": "sounds old"}
PROBE_NAME = "era"


def _question():
    return score("How old-sounding is this name?", LEVELS)


def _choice_question():
    return choice("How old-sounding is this name?", CRITERIA)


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
        label(["Mildred"], _question(), outcomes=["only_one"], backend=_NeverCalledBackend())


def test_label_rejects_a_noul_probe():
    with pytest.raises(TypeError, match="Score or Choice question"):
        label(["x"], noul("Is this about billing?"), backend=_NeverCalledBackend())


def test_label_routes_items_scores_and_confidences():
    names = ["Al", "Mildred and Gertrude"]
    backend = DeterministicBackend()

    result = label(names, _question(), outcomes=LEVELS, backend=backend, name=PROBE_NAME, version=1)

    assert isinstance(result, LabelResult)
    assert set(result.assignments) == set(names)
    for name in names:
        outcome = result.assignments[name]
        assert outcome in LEVELS
        assert name in result.routed[outcome]
        assert result.scores[name] == LEVELS.index(outcome)
        assert 0 <= result.confidences[name] <= 1
    assert result.run.judgments == len(names)


def test_label_empty_items_is_a_fast_path_no_journal_file_zero_wall_time(tmp_path):
    journal_path = tmp_path / "journal.jsonl"

    result = label([], _question(), outcomes=LEVELS, backend=_NeverCalledBackend(), journal_path=journal_path)

    assert result.assignments == {}
    assert result.routed == {level: [] for level in LEVELS}  # every outcome pre-seeded, same shape as a non-empty call
    assert result.scores == {}
    assert result.confidences == {}
    assert result.run.wall_time == 0.0
    assert result.run.requests == 0
    assert not journal_path.exists()  # stream_judgments/Journal never touched, no stray empty file


def test_label_deduplicates_identical_items_into_one_judgment():
    backend = DeterministicBackend()

    result = label(["Mildred", "Mildred", "Mildred"], _question(), backend=backend)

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

    result = label(items, _question(), render=lambda item: item[1], key=lambda item: item[0], backend=backend)

    assert backend.calls == 1
    assert set(result.assignments) == set(items)


def test_label_outcomes_default_to_level_indices():
    backend = DeterministicBackend()
    result = label(["x"], _question(), backend=backend)
    assert set(result.routed) == {"0", "1", "2"}


def test_label_writes_a_journal_when_journal_path_is_given(tmp_path):
    import json

    journal_path = tmp_path / "journal.jsonl"
    label(["Mildred", "Al"], _question(), backend=DeterministicBackend(), journal_path=journal_path)

    with open(journal_path) as f:
        lines = [json.loads(line) for line in f]
    assert len(lines) == 2


def test_label_sends_the_combined_question_and_item_as_the_request_content():
    """Both transformations, asserted on the actual request content: (1) items
    -> Asks combines the question's fixed instructions with each item's
    rendered text; (2) answers -> outcomes reads the routed result back.
    """
    question = _question()
    backend = DeterministicBackend()

    result = label(["Mildred"], question, outcomes=LEVELS, backend=backend)

    assert backend.calls == 1
    state, questions = backend.received[0]
    assert state == ""
    assert len(questions) == 1
    sent = next(iter(questions.values()))
    assert sent.instructions == {"question": question.instructions, "item": "Mildred"}
    assert list(sent.criteria) == LEVELS

    assert result.assignments["Mildred"] == LEVELS[route(result.scores["Mildred"], len(LEVELS))]


def test_build_asks_is_pure_no_backend_or_io_involved():
    asks, groups = build_asks(["Mildred", "Mildred", "Al"], _question())

    assert isinstance(asks, list)
    assert all(isinstance(a, Ask) for a in asks)
    assert len(asks) == 2  # deduplicated
    assert set(groups) == {a.key for a in asks}
    assert groups[next(k for k in groups if groups[k] == ["Mildred", "Mildred"])] == ["Mildred", "Mildred"]


def test_build_asks_rejects_a_noul_probe():
    with pytest.raises(TypeError, match="Score or Choice question"):
        build_asks(["x"], noul("Is this about billing?"))


def test_route_answers_is_pure_and_composes_with_build_asks():
    question = _question()
    asks, groups = build_asks(["Mildred", "Al"], question)

    # A caller with their own scheduling (no orchestration.runner, no
    # backend) could produce these answers however it likes; route_answers
    # only needs them keyed like build_asks's groups.
    answers = {ask.key: ScoreA(score=2.0, confidence=0.9, probabilities={0: 0.0, 1: 0.0, 2: 1.0}) for ask in asks}

    routed = route_answers(groups, answers, question, LEVELS)

    assert routed.assignments == {"Mildred": "old", "Al": "old"}
    assert routed.routed["old"] == ["Mildred", "Al"]
    assert routed.scores == {"Mildred": 2.0, "Al": 2.0}


def test_route_answers_excludes_items_missing_from_answers():
    question = _question()
    _asks, groups = build_asks(["Mildred"], question)

    routed = route_answers(groups, {}, question, LEVELS)  # nothing answered (e.g. a failed judgment)

    assert routed.assignments == {}
    assert routed.routed == {outcome: [] for outcome in LEVELS}


def test_route_answers_rejects_mismatched_outcomes():
    question = _question()
    _asks, groups = build_asks(["Mildred"], question)
    with pytest.raises(ValueError, match="outcomes"):
        route_answers(groups, {}, question, outcomes=["only_one"])


# --- Choice form ---


def test_build_asks_builds_a_choice_question_with_no_rounding_needed():
    asks, _groups = build_asks(["Mildred"], _choice_question())

    assert len(asks) == 1
    sent = asks[0].question
    assert dict(sent.criteria) == CRITERIA
    assert sent.instructions == {"question": "How old-sounding is this name?", "item": "Mildred"}


def test_label_choice_does_not_need_an_outcomes_argument():
    # ChoiceQ.criteria is already dict[name, description] -- the outcomes
    # are its keys, unlike Score where outcomes names an unnamed level list.
    backend = DeterministicBackend()

    result = label(["Mildred"], _choice_question(), backend=backend)

    assert set(result.routed) == set(CRITERIA)
    assert result.assignments["Mildred"] in CRITERIA


def test_label_choice_leaves_scores_empty():
    backend = DeterministicBackend()
    result = label(["Mildred", "Al"], _choice_question(), backend=backend)

    assert result.scores == {}
    assert set(result.confidences) == {"Mildred", "Al"}  # confidence still populated


def test_label_choice_rejects_outcomes_not_matching_criteria_keys():
    with pytest.raises(ValueError, match="outcomes"):
        label(["Mildred"], _choice_question(), outcomes=["not_a_real_outcome"], backend=_NeverCalledBackend())


def test_route_answers_choice_uses_the_answer_directly_no_rounding():
    question = _choice_question()
    asks, groups = build_asks(["Mildred", "Al"], question)

    probabilities = {"young": 0.0, "middle": 0.05, "old": 0.95}
    answers = {ask.key: ChoiceA(choice="old", confidence=0.95, probabilities=probabilities) for ask in asks}

    routed = route_answers(groups, answers, question)

    assert routed.assignments == {"Mildred": "old", "Al": "old"}
    assert routed.routed["old"] == ["Mildred", "Al"]
    assert routed.scores == {}  # no ScoreA-shaped value to report
    assert routed.confidences == {"Mildred": 0.95, "Al": 0.95}


# --- label_stream ---


@pytest.mark.anyio
async def test_label_stream_populates_an_externally_supplied_stats_object():
    backend = DeterministicBackend()
    items = ["Al", "Mildred and Gertrude", "the longest name of the three by far"]
    external_stats = RunStats()

    results = [r async for r in label_stream(items, _question(), outcomes=LEVELS, backend=backend, stats=external_stats)]

    assert len(results) == 3
    assert external_stats.judgments == 3
    assert external_stats.requests >= 1


@pytest.mark.anyio
async def test_label_stream_yields_one_result_per_item_score_form():
    backend = DeterministicBackend()
    items = ["Al", "Mildred and Gertrude", "the longest name of the three by far"]

    results = [r async for r in label_stream(items, _question(), outcomes=LEVELS, backend=backend)]

    assert {r.item for r in results} == set(items)
    assert all(isinstance(r, LabeledItem) for r in results)
    assert all(r.outcome in LEVELS for r in results)
    assert all(r.score is not None for r in results)
    # Cross-check against the non-streaming path (same deterministic
    # backend, so the same rendered instructions land on the same level):
    # proves _route_one's ScoreQ branch actually rounds via route(), not
    # just that it returns something outcome-shaped.
    expected = await label_async(items, _question(), outcomes=LEVELS, backend=DeterministicBackend())
    assert {r.item: r.outcome for r in results} == expected.assignments
    assert {r.item: r.score for r in results} == expected.scores


@pytest.mark.anyio
async def test_label_stream_yields_one_result_per_item_choice_form():
    backend = DeterministicBackend()
    # Chosen so DeterministicBackend's text-length-based choice lands on
    # a different outcome per item (young/middle/old) - items that all
    # land on the same outcome would let a broken _route_one that always
    # returns the first outcome pass by coincidence.
    items = ["Al", "Dee", "Quin"]

    results = [r async for r in label_stream(items, _choice_question(), backend=backend)]

    assert len(results) == 3
    assert all(r.score is None for r in results)  # no continuous value for a Choice answer
    # Cross-check against the non-streaming path: proves _route_one's
    # ChoiceQ branch returns answer.choice itself, not just any known outcome.
    expected = await label_async(items, _choice_question(), backend=DeterministicBackend())
    assert {r.item: r.outcome for r in results} == expected.assignments


@pytest.mark.anyio
async def test_label_stream_emits_one_result_per_duplicate_item():
    backend = DeterministicBackend()
    results = [r async for r in label_stream(["Mildred"] * 3, _question(), outcomes=LEVELS, backend=backend)]

    assert len(results) == 3
    assert backend.calls == 1


@pytest.mark.anyio
async def test_label_stream_handles_a_late_duplicate():
    # A plain sleep() here races DEFAULT_IDLE_TIMEOUT (also 0.05s by
    # default): the duplicate could land in time to be batched into the
    # SAME pack as the original, in which case backend.calls stays 1 even
    # if the groups.done check in build_asks_stream is missing entirely -
    # this test would then pass vacuously. An anyio.Event set only once the
    # first result has actually streamed out, instead of sleep(), removes
    # the race: the duplicate provably cannot arrive until after the first
    # judgment's backend call completed. With no cache at all, a genuine
    # second Ask for the same key always reaches the backend for real, so
    # backend.calls == 1 only holds if the done-check actually worked.
    backend = DeterministicBackend()
    first_streamed = anyio.Event()

    async def source():
        yield "Mildred"
        await first_streamed.wait()
        yield "Mildred"

    results = []
    async for r in label_stream(source(), _question(), outcomes=LEVELS, backend=backend):
        results.append(r)
        first_streamed.set()

    assert len(results) == 2
    assert backend.calls == 1  # still one judgment; the late duplicate reused the known answer


@pytest.mark.anyio
async def test_label_stream_rejects_outcomes_that_dont_fit_the_probe_before_any_request():
    with pytest.raises(ValueError, match="outcomes"):
        async for _ in label_stream(["x"], _question(), outcomes=["only_one"], backend=_NeverCalledBackend()):
            pass


@pytest.mark.anyio
async def test_label_stream_on_empty_input_yields_nothing():
    results = [r async for r in label_stream([], _question(), outcomes=LEVELS, backend=DeterministicBackend())]
    assert results == []


@pytest.mark.anyio
async def test_label_stream_closes_cleanly_on_early_aclose():
    # Mirrors test_filter_stream_closes_cleanly_on_early_aclose in
    # tests/test_primitives_filter.py exactly - the naive version of this
    # structure raises BaseExceptionGroup([GeneratorExit])
    # instead of closing cleanly (anyio 4 wraps ANY exception escaping a
    # task group, including GeneratorExit from the generator's own
    # aclose()), and separately leaks the `asks_receive` memory stream
    # (only stream_judgments iterates it, nothing closes it) - a
    # ResourceWarning that a plain assert won't reliably catch, since it's
    # only raised via __del__ timing. Capture warnings explicitly and force
    # a GC pass so a regression here actually fails the test.
    backend = DeterministicBackend()
    items = [f"name_{i}" for i in range(20)]

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stream = label_stream(items, _question(), outcomes=LEVELS, backend=backend, pack_size=1)
        async with contextlib.aclosing(stream):
            first = await anext(stream)
        del stream
        gc.collect()

    assert first is not None
    leaks = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert not leaks, [str(w.message) for w in leaks]
