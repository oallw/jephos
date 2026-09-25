import contextlib
import gc
import warnings

import anyio
import pytest
from support import DeterministicBackend

from jephos.backend.base import Limits
from jephos.orchestration.runner import Ask, RunStats
from jephos.primitives.filter import FilteredItem, FilterResult, build_asks, filter, filter_stream, route_answers
from jephos.probe import Probe, noul, score
from jephos.schema import NoulA


def _probe() -> Probe:
    return Probe(name="is_safe_fix", version=1, question=noul("Is this fix safe to apply automatically?"))


def _probe_with_criteria() -> Probe:
    return Probe(
        name="is_safe_fix",
        version=1,
        question=noul("Is this fix safe to apply automatically?", true="mechanical rename only", false="changes behavior"),
    )


class _NeverCalledBackend:
    limits = Limits()

    async def ask(self, state, questions):
        raise AssertionError("backend must not be called when the probe is rejected")


class _NoHitCache:
    """A Cache that never returns a hit, so a re-sent Ask always reaches the
    backend. Used to make test_filter_stream_handles_a_late_duplicate_...
    actually distinguish "the late duplicate was answered from
    groups.done" from "a second Ask went out but the run's own cache
    absorbed it" — with the default cache, both look identical from
    backend.calls alone.
    """

    async def get_many(self, keys):
        return {}

    async def set_many(self, items):
        pass


def test_build_asks_rejects_a_non_noul_probe():
    score_probe = Probe(name="era", version=1, question=score("How old-sounding is this name?", ["young", "old"]))
    with pytest.raises(TypeError, match="Noul probe"):
        build_asks(["x"], score_probe)


def test_filter_rejects_a_non_noul_probe():
    score_probe = Probe(name="era", version=1, question=score("How old-sounding is this name?", ["young", "old"]))
    with pytest.raises(TypeError, match="Noul probe"):
        filter(["x"], score_probe, backend=_NeverCalledBackend())


def test_build_asks_is_pure_no_backend_or_io_involved():
    asks, groups = build_asks(["fix_a", "fix_a", "fix_b"], _probe())

    assert isinstance(asks, list)
    assert all(isinstance(a, Ask) for a in asks)
    assert len(asks) == 2  # deduplicated
    assert set(groups) == {a.key for a in asks}
    assert groups[next(k for k in groups if groups[k] == ["fix_a", "fix_a"])] == ["fix_a", "fix_a"]


def test_build_asks_sends_the_combined_question_and_item_as_instructions():
    probe = _probe_with_criteria()
    asks, _groups = build_asks(["rename foo to bar"], probe)

    assert len(asks) == 1
    sent = asks[0].question
    assert sent.instructions == {"question": probe.question.instructions, "item": "rename foo to bar"}
    assert sent.criteria == probe.question.criteria


def test_route_answers_partitions_by_threshold():
    groups = {"k1": ["kept_item"], "k2": ["discarded_item"], "k3": ["boundary_item"]}
    answers = {
        "k1": NoulA(noul=0.9),
        "k2": NoulA(noul=0.1),
        "k3": NoulA(noul=0.5),  # exactly at the default threshold -> kept
    }

    routed = route_answers(groups, answers, threshold=0.5)

    assert routed.kept == ["kept_item", "boundary_item"]
    assert routed.discarded == ["discarded_item"]
    assert routed.noul == {"kept_item": 0.9, "discarded_item": 0.1, "boundary_item": 0.5}


def test_route_answers_excludes_items_missing_from_answers():
    _asks, groups = build_asks(["fix_a"], _probe())

    routed = route_answers(groups, {})  # nothing answered (e.g. a failed judgment)

    assert routed.kept == []
    assert routed.discarded == []
    assert routed.noul == {}


def test_route_answers_is_pure_and_composes_with_build_asks():
    probe = _probe()
    asks, groups = build_asks(["fix_a", "fix_b"], probe)

    # A caller with their own scheduling (no orchestration.runner, no
    # backend) could produce these answers however it likes; route_answers
    # only needs them keyed like build_asks's groups.
    answers = {ask.key: NoulA(noul=1.0) for ask in asks}

    routed = route_answers(groups, answers)

    assert set(routed.kept) == {"fix_a", "fix_b"}
    assert routed.discarded == []


def test_filter_deduplicates_identical_items_into_one_judgment():
    backend = DeterministicBackend()

    result = filter(["fix_a", "fix_a", "fix_a"], _probe(), backend=backend)

    assert backend.calls == 1
    _state, questions = backend.received[0]
    assert len(questions) == 1  # one unique judgment, not three
    assert result.run.judgments == 1
    assert len(result.noul) == 1  # dict keyed by item; identical strings collapse


def test_filter_uses_custom_render_and_key():
    # items are (id, text) tuples: hashable, so they work directly as
    # noul's keys (filter() keys those by item).
    backend = DeterministicBackend()
    items = [("id1", "aaa"), ("id2", "aaaaaaaaaa")]

    result = filter(items, _probe(), render=lambda item: item[1], key=lambda item: item[0], backend=backend)

    assert backend.calls == 1
    assert set(result.noul) == set(items)


def test_filter_writes_a_journal_when_journal_path_is_given(tmp_path):
    import json

    journal_path = tmp_path / "journal.jsonl"
    filter(["fix_a", "fix_b"], _probe(), backend=DeterministicBackend(), journal_path=journal_path)

    with open(journal_path) as f:
        lines = [json.loads(line) for line in f]
    assert len(lines) == 2


def test_filter_empty_items_is_a_fast_path_no_journal_file_zero_wall_time(tmp_path):
    journal_path = tmp_path / "journal.jsonl"

    result = filter([], _probe(), backend=_NeverCalledBackend(), journal_path=journal_path)

    assert result.kept == []
    assert result.discarded == []
    assert result.noul == {}
    assert result.run.wall_time == 0.0
    assert result.run.requests == 0
    assert not journal_path.exists()  # stream_judgments/Journal never touched, no stray empty file


def test_filter_partitions_kept_and_discarded_self_consistently_with_noul():
    backend = DeterministicBackend()
    items = ["fix_a", "fix_bcdefgh", "fix_ijklmnopqrst"]

    result = filter(items, _probe(), backend=backend)

    assert isinstance(result, FilterResult)
    assert set(result.kept) | set(result.discarded) == set(items)
    assert set(result.kept) & set(result.discarded) == set()
    for item in items:
        assert 0 <= result.noul[item] <= 1
        assert (item in result.kept) == (result.noul[item] >= 0.5)
    assert result.run.judgments == len(items)


def test_filter_custom_threshold_changes_partitioning():
    backend = DeterministicBackend()
    items = ["fix_a", "fix_bcdefgh", "fix_ijklmnopqrst"]

    keep_all = filter(items, _probe(), backend=backend, threshold=0.0)
    discard_all = filter(items, _probe(), backend=backend, threshold=1.1)

    assert set(keep_all.kept) == set(items)
    assert keep_all.discarded == []
    assert discard_all.kept == []
    assert set(discard_all.discarded) == set(items)


@pytest.mark.anyio
async def test_filter_stream_yields_one_result_per_item():
    backend = DeterministicBackend()
    items = ["fix_a", "fix_bcdefgh", "fix_ijklmnopqrst"]

    results = [r async for r in filter_stream(items, _probe(), backend=backend)]

    assert {r.item for r in results} == set(items)
    assert all(isinstance(r, FilteredItem) for r in results)
    for r in results:
        assert (r.kept) == (r.noul >= 0.5)


@pytest.mark.anyio
async def test_filter_stream_emits_one_result_per_duplicate_item_not_deduped_in_output():
    backend = DeterministicBackend()
    items = ["fix_a", "fix_a", "fix_a"]

    results = [r async for r in filter_stream(items, _probe(), backend=backend)]

    assert len(results) == 3  # one output per input item, even though it's one judgment
    assert backend.calls == 1


@pytest.mark.anyio
async def test_filter_stream_handles_a_late_duplicate_arriving_after_its_answer_already_streamed():
    backend = DeterministicBackend()
    # A plain sleep() here would race DEFAULT_IDLE_TIMEOUT (also 0.05s): the
    # duplicate could land in time to be batched into the *same* pack as the
    # original, in which case backend.calls stays 1 even if the done-check
    # in build_asks_stream is missing entirely (see _NoHitCache above for
    # the other half of that gap). An Event set only once the first result
    # has actually streamed out removes the race: the duplicate cannot
    # arrive until after the first judgment's backend call has completed.
    first_streamed = anyio.Event()

    async def source():
        yield "fix_a"
        await first_streamed.wait()
        yield "fix_a"

    # _NoHitCache (not the default InMemoryCache filter_stream would build
    # itself) so backend.calls actually proves the late duplicate was
    # answered from groups.done rather than merely landing on a warm cache:
    # a second Ask for the same key would be a guaranteed miss here.
    results = []
    async for r in filter_stream(source(), _probe(), backend=backend, cache=_NoHitCache()):
        results.append(r)
        first_streamed.set()

    assert len(results) == 2
    assert all(r.item == "fix_a" for r in results)
    assert backend.calls == 1  # still one judgment; the late duplicate reused the known answer


@pytest.mark.anyio
async def test_filter_stream_populates_an_externally_supplied_stats_object():
    # filter_stream itself yields plain FilteredItem results, not a (stats,
    # results) tuple like stream_judgments -- an external RunStats, passed
    # in and mutated in place, is how a caller (the CLI) still gets a final
    # requests/cache-hits/tokens summary without changing filter_stream's
    # AsyncIterator return shape for every other caller.
    backend = DeterministicBackend()
    items = ["fix_a", "fix_bcdefgh", "fix_ijklmnopqrst"]
    external_stats = RunStats()

    results = [r async for r in filter_stream(items, _probe(), backend=backend, stats=external_stats)]

    assert len(results) == 3
    assert external_stats.judgments == 3
    assert external_stats.requests >= 1


@pytest.mark.anyio
async def test_filter_stream_rejects_a_non_noul_probe_before_any_request():
    score_probe = Probe(name="era", version=1, question=score("How old-sounding is this name?", ["young", "old"]))

    with pytest.raises(TypeError, match="Noul probe"):
        async for _ in filter_stream(["x"], score_probe, backend=_NeverCalledBackend()):
            pass


@pytest.mark.anyio
async def test_filter_stream_on_empty_input_yields_nothing():
    results = [r async for r in filter_stream([], _probe(), backend=DeterministicBackend())]
    assert results == []


@pytest.mark.anyio
async def test_filter_stream_closes_cleanly_on_early_aclose():
    backend = DeterministicBackend()
    items = [f"fix_{i}" for i in range(20)]

    # "no warnings/exceptions" isn't just "the assert didn't blow up" - a
    # leaked resource (e.g. an unclosed anyio MemoryObjectReceiveStream)
    # only warns via __del__, which the refcounting GC may not run until
    # much later. record the warnings explicitly and force a collection so
    # a regression here actually fails this test instead of surfacing much
    # later (or only under -W error, or not at all in a normal run).
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        stream = filter_stream(items, _probe(), backend=backend, pack_size=1)
        async with contextlib.aclosing(stream):
            first = await anext(stream)
        del stream
        gc.collect()

    assert first is not None
    leaks = [w for w in caught if issubclass(w.category, ResourceWarning)]
    assert not leaks, [str(w.message) for w in leaks]
