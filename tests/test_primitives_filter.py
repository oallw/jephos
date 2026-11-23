import contextlib
import gc
import json
import warnings

import pytest
from support import TableBackend

from jephos.algorithm import BackendExecutor, RoundResult, Usage, drive_with
from jephos.backend.base import Limits
from jephos.orchestration.runner import Ask
from jephos.primitives.filter import Filter, FilteredItem, FilterResult, build_asks, filter, route_answers
from jephos.schema import NoulA, NoulQ, noul, score

TABLE = {
    "fix_a": NoulA(noul=0.9),
    "fix_b": NoulA(noul=0.1),
    "fix_c": NoulA(noul=0.5),
    "fix_d": NoulA(noul=0.55),
}


def _question():
    return noul("Is this fix safe to apply automatically?")


class _NeverCalledBackend:
    limits = Limits()

    async def ask(self, state, questions):
        raise AssertionError("backend must not be called")


def test_filter_rejects_a_non_noul_question():
    with pytest.raises(TypeError, match="Noul question"):
        Filter(score("How old-sounding is this name?", ["young", "old"]))
    with pytest.raises(TypeError, match="Noul question"):
        filter(["x"], score("How old-sounding is this name?", ["young", "old"]), backend=_NeverCalledBackend())


# --- build_asks / route_answers: pure ---


def test_build_asks_returns_one_ask_per_distinct_key_and_puts_the_item_in_the_question():
    question = noul("Is this fix safe?", true="mechanical rename only", false="changes behavior")

    asks = build_asks(["k1", "k1", "k2"], {"k1": "rename foo to bar", "k2": "drop a column"}, question)

    assert [ask.key for ask in asks] == ["k1", "k2"]
    assert asks[0].question.instructions == {"question": "Is this fix safe?", "item": "rename foo to bar"}
    assert asks[1].question.instructions == {"question": "Is this fix safe?", "item": "drop a column"}
    assert asks[0].question.criteria == question.criteria
    assert all(isinstance(ask, Ask) for ask in asks)


def test_route_answers_partitions_positions_by_threshold_and_inclusive_boundary():
    keys = ["k1", "k2", "k3", "k1"]
    answers = {"k1": NoulA(noul=0.9), "k2": NoulA(noul=0.1), "k3": NoulA(noul=0.5)}

    p_yes, kept, discarded, failed, near = route_answers(keys, answers, threshold=0.5, band=0.1)

    assert p_yes == [0.9, 0.1, 0.5, 0.9]
    assert kept == (0, 2, 3)
    assert discarded == (1,)
    assert failed == ()
    assert near == (2,)


def test_route_answers_marks_a_position_without_an_answer_as_failed():
    p_yes, kept, discarded, failed, near = route_answers(["k1", "k2"], {"k1": NoulA(noul=0.8)}, threshold=0.5, band=0.1)

    assert p_yes == [0.8, None]
    assert kept == (0,)
    assert discarded == ()
    assert failed == (1,)
    assert near == ()


def test_the_algorithm_runs_without_a_backend_when_driven_with_canned_answers():
    sent = []

    def send(round_):
        sent.append(round_)
        answers = {ask.key: NoulA(noul=1.0) for ask in round_.asks}
        return RoundResult(answers=answers, failed=(), usage=Usage(requests=1, judgments=len(answers)), model="canned")

    result = drive_with(Filter(_question(), pack_size=7).run_steps(["fix_a", "fix_a", "fix_b"]), send)

    assert len(sent) == 1
    assert len(sent[0].asks) == 2
    assert sent[0].pack_size == 7
    assert result.kept == (0, 1, 2)
    assert result.model == "canned"
    assert result.run.judgments == 2


# --- run ---


def test_filter_aligns_results_to_input_positions_and_deduplicates_identical_items():
    backend = TableBackend(TABLE)

    result = filter(["fix_a", "fix_b", "fix_a", "fix_a"], _question(), backend=backend)

    assert isinstance(result, FilterResult)
    assert backend.calls == 1
    _state, questions = backend.received[0]
    assert len(questions) == 2  # two distinct items, four positions
    assert result.items == ["fix_a", "fix_b", "fix_a", "fix_a"]
    assert result.p_yes == [0.9, 0.1, 0.9, 0.9]
    assert result.kept == (0, 2, 3)
    assert result.discarded == (1,)
    assert result.kept_items == ["fix_a", "fix_a", "fix_a"]
    assert result.discarded_items == ["fix_b"]
    assert result.failed == ()
    assert result.model == "table-model"
    assert result.plan is None
    assert result.run.judgments == 2
    assert result.run.requests == 1
    assert result.run.failed == 0


def test_filter_threshold_decides_kept_and_near_threshold_lists_items_within_the_band():
    backend = TableBackend(TABLE)
    items = ["fix_a", "fix_b", "fix_c", "fix_d"]

    default = filter(items, _question(), backend=backend)
    strict = Filter(_question(), threshold=0.6, band=0.06).run(items, backend)

    assert default.kept == (0, 2, 3)
    assert default.near_threshold == (2, 3)  # 0.5 and 0.55 are within 0.1 of 0.5
    assert strict.kept == (0,)
    assert strict.discarded == (1, 2, 3)
    assert strict.near_threshold == (3,)  # only 0.55 is within 0.06 of 0.6


def test_filter_works_with_unhashable_items_through_render():
    backend = TableBackend({"fix_a": NoulA(noul=0.9), "fix_b": NoulA(noul=0.1)})
    items = [{"id": 1, "text": "fix_a"}, {"id": 2, "text": "fix_b"}]

    result = filter(items, _question(), render=lambda item: item["text"], backend=backend)

    assert result.kept_items == [{"id": 1, "text": "fix_a"}]
    assert result.discarded_items == [{"id": 2, "text": "fix_b"}]


def test_filter_key_makes_items_with_the_same_key_share_one_judgment():
    backend = TableBackend({"aaa": NoulA(noul=0.8), "bbb": NoulA(noul=0.2)})
    items = [("id1", "aaa"), ("id1", "bbb"), ("id2", "bbb")]

    result = filter(items, _question(), render=lambda item: item[1], key=lambda item: item[0], backend=backend)

    assert result.run.judgments == 2
    assert result.p_yes == [0.8, 0.8, 0.2]  # the second item shares id1's judgment, made from the first item's text


def test_filter_packs_items_into_fewer_requests_than_one_per_item():
    items = [f"fix_{i}" for i in range(10)]
    table = {item: NoulA(noul=0.7) for item in items}
    packed = TableBackend(table)
    unpacked = TableBackend(table)

    filter(items, _question(), backend=packed, pack_size=4)
    filter(items, _question(), backend=unpacked, pack_size=1)

    assert packed.calls == 3  # 4 + 4 + 2
    assert [len(questions) for _state, questions in packed.received] == [4, 4, 2]
    assert unpacked.calls == 10


def test_filter_isolates_one_bad_item_by_splitting_and_reports_it_in_failed():
    backend = TableBackend(TABLE, bad_items=("fix_b",))

    result = filter(["fix_a", "fix_b", "fix_c", "fix_d"], _question(), backend=backend, pack_size=4)

    assert result.failed == (1,)
    assert result.p_yes == [0.9, None, 0.5, 0.55]
    assert result.kept == (0, 2, 3)
    assert result.discarded == ()
    assert result.run.failed == 1
    assert result.run.judgments == 4
    assert backend.calls > 1  # the whole pack failed first, then halves


def test_filter_reports_an_item_the_backend_did_not_answer_in_failed():
    backend = TableBackend({"fix_a": NoulA(noul=0.9)})

    result = filter(["fix_a", "fix_missing"], _question(), backend=backend)

    assert result.failed == (1,)
    assert result.p_yes == [0.9, None]
    assert result.kept == (0,)
    assert result.discarded == ()


def test_filter_writes_a_journal_when_journal_path_is_given(tmp_path):
    journal_path = tmp_path / "journal.jsonl"

    filter(["fix_a", "fix_b"], _question(), backend=TableBackend(TABLE), journal_path=journal_path)

    with open(journal_path) as f:
        assert len([json.loads(line) for line in f]) == 2


def test_filter_empty_items_sends_nothing():
    result = filter([], _question(), backend=_NeverCalledBackend())

    assert result.items == []
    assert result.kept == ()
    assert result.discarded == ()
    assert result.p_yes == []
    assert result.model is None
    assert result.run.wall_time == 0.0
    assert result.run.requests == 0


def test_filter_accepts_an_executor_in_place_of_a_backend_and_accumulates_its_totals():
    executor = BackendExecutor(TableBackend(TABLE))

    Filter(_question()).run(["fix_a", "fix_b"], executor)
    Filter(_question()).run(["fix_c"], executor)

    assert executor.totals().judgments == 3
    assert executor.totals().requests == 2


def test_filter_fit_is_not_implemented():
    with pytest.raises(NotImplementedError):
        Filter(_question()).fit(["fix_a"], TableBackend(TABLE))


# --- stream ---


@pytest.mark.anyio
async def test_stream_yields_one_filtered_item_per_input_with_its_position():
    backend = TableBackend(TABLE)

    results = [r async for r in Filter(_question()).stream(["fix_a", "fix_b", "fix_c"], backend)]

    assert all(isinstance(r, FilteredItem) for r in results)
    assert sorted(results, key=lambda r: r.position) == [
        FilteredItem("fix_a", True, 0.9, 0),
        FilteredItem("fix_b", False, 0.1, 1),
        FilteredItem("fix_c", True, 0.5, 2),
    ]


@pytest.mark.anyio
async def test_stream_judges_duplicates_once_and_answers_every_position():
    backend = TableBackend(TABLE)

    results = [r async for r in Filter(_question()).stream(["fix_a", "fix_a", "fix_a"], backend)]

    assert sorted(r.position for r in results) == [0, 1, 2]
    assert [r.p_yes for r in results] == [0.9, 0.9, 0.9]
    assert backend.received[0][1].keys() == {"i0"}  # one judgment for the three identical items


@pytest.mark.anyio
async def test_stream_deduplicates_by_the_callers_key():
    backend = TableBackend(TABLE)

    results = [r async for r in Filter(_question(), key=lambda item: item[:4]).stream(["fix_a", "fix_b", "fix_c"], backend)]

    assert sorted(r.position for r in results) == [0, 1, 2]
    assert backend.received[0][1].keys() == {"i0"}  # all three share the key "fix_"


@pytest.mark.anyio
async def test_stream_yields_a_failed_item_with_none_after_the_rest():
    backend = TableBackend(TABLE, bad_items=("fix_b",))

    results = [r async for r in Filter(_question(), pack_size=1).stream(["fix_b", "fix_a", "fix_c"], backend)]

    assert results[-1] == FilteredItem("fix_b", None, None, 0)
    assert sorted(results[:-1], key=lambda r: r.position) == [
        FilteredItem("fix_a", True, 0.9, 1),
        FilteredItem("fix_c", True, 0.5, 2),
    ]


@pytest.mark.anyio
async def test_stream_records_its_usage_on_the_executor():
    executor = BackendExecutor(TableBackend(TABLE))

    _ = [r async for r in Filter(_question()).stream(["fix_a", "fix_b", "fix_c"], executor)]

    assert executor.totals().judgments == 3
    assert executor.totals().requests >= 1


@pytest.mark.anyio
async def test_stream_accepts_an_async_iterator_of_items():
    async def source():
        for item in ["fix_a", "fix_b"]:
            yield item

    results = [r async for r in Filter(_question()).stream(source(), TableBackend(TABLE))]

    assert sorted((r.position, r.item) for r in results) == [(0, "fix_a"), (1, "fix_b")]


@pytest.mark.anyio
async def test_stream_on_empty_input_yields_nothing():
    assert [r async for r in Filter(_question()).stream([], TableBackend(TABLE))] == []


@pytest.mark.anyio
async def test_stream_closes_cleanly_on_early_aclose():
    backend = TableBackend({f"fix_{i}": NoulA(noul=0.7) for i in range(20)})
    items = [f"fix_{i}" for i in range(20)]

    # A leaked memory stream only warns from __del__, so force a collection to make a regression fail this test.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stream = Filter(_question(), pack_size=1).stream(items, backend)
        async with contextlib.aclosing(stream):
            first = await anext(stream)
        del stream
        gc.collect()

    assert first is not None
    leaks = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert not leaks, [str(w.message) for w in leaks]


@pytest.mark.anyio
async def test_stream_warmup_is_not_implemented():
    with pytest.raises(NotImplementedError):
        async for _ in Filter(_question()).stream(["fix_a"], TableBackend(TABLE), warmup=5):
            pass


@pytest.mark.anyio
async def test_stream_needs_a_backend_or_backend_executor():
    class CustomExecutor:
        limits = Limits()

        async def run(self, round):
            raise AssertionError

        def totals(self):
            return Usage()

    with pytest.raises(TypeError, match="cannot stream"):
        async for _ in Filter(_question()).stream(["fix_a"], CustomExecutor()):
            pass


def test_the_noul_question_type_is_what_filter_sends():
    backend = TableBackend(TABLE)

    filter(["fix_a"], _question(), backend=backend)

    sent = next(iter(backend.received[0][1].values()))
    assert isinstance(sent, NoulQ)
    assert sent.instructions == {"question": "Is this fix safe to apply automatically?", "item": "fix_a"}
