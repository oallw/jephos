import pytest

from jephos.label import LabelResult, label, route
from jephos.probe import Probe, score
from jephos.types import Limits

from support import DeterministicBackend

LEVELS = ["young", "middle", "old"]


def _probe() -> Probe:
    return Probe(name="era", version=1, question=score("How old-sounding is this name?", LEVELS))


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


def test_label_rejects_a_non_score_probe():
    from jephos.probe import noul

    noul_probe = Probe(name="billing", version=1, question=noul("Is this about billing?"))
    with pytest.raises(TypeError, match="Score probe"):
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
    assert result.judgments == len(names)


def test_label_deduplicates_identical_items_into_one_judgment():
    backend = DeterministicBackend()

    result = label(["Mildred", "Mildred", "Mildred"], _probe(), backend=backend)

    assert backend.calls == 1
    assert len(backend.received[0]) == 1  # one unique judgment, not three
    assert result.judgments == 1
    assert len(result.assignments) == 1  # dict keyed by item; identical strings collapse


def test_label_uses_custom_render_and_key():
    # items are (id, text) tuples: hashable, so they work directly as
    # assignments/scores/confidences keys (label() keys those by item).
    backend = DeterministicBackend()
    items = [("id1", "aaa"), ("id2", "aaaaaaaaaa")]

    result = label(
        items,
        _probe(),
        render=lambda item: item[1],
        key=lambda item: item[0],
        backend=backend,
    )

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
