import pytest
from support import DeterministicBackend

from jephos.backend.base import Limits
from jephos.orchestration.runner import Ask
from jephos.primitives.filter import FilterResult, build_asks, filter, route_answers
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
