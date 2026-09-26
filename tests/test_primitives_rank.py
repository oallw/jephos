import math
from unittest.mock import ANY

import pytest
from support import DeterministicBackend

from jephos.backend.base import AskResult, Limits
from jephos.orchestration.cache import InMemoryCache
from jephos.orchestration.runner import Ask, RunResult
from jephos.primitives.rank import RankResult, build_asks, rank, rank_async, route_answers
from jephos.probe import Probe, choice, noul, score
from jephos.schema import ChoiceA, NoulA, to_wire


def _probe() -> Probe:
    return Probe(name="best_fix", version=1, question=choice("which of these best fixes the error?", {}))


class _NeverCalledBackend:
    limits = Limits()

    async def ask(self, state, questions):
        raise AssertionError("backend must not be called")


def test_build_asks_rejects_a_non_choice_probe():
    noul_probe = Probe(name="x", version=1, question=noul("is this a fix?"))
    with pytest.raises(TypeError, match="Choice probe"):
        build_asks(["a"], noul_probe)


def test_build_asks_rejects_a_probe_with_non_empty_criteria():
    bad_probe = Probe(name="x", version=1, question=choice("pick one", {"a": "desc"}))
    with pytest.raises(ValueError, match="criteria"):
        build_asks(["a"], bad_probe)


def test_build_asks_rejects_a_gate_probe_that_is_not_noul():
    bad_gate = Probe(name="bad", version=1, question=score("how good?", ["low", "high"]))
    with pytest.raises(TypeError, match="Noul probe"):
        build_asks(["a", "b"], _probe(), gate=[bad_gate])


def test_build_asks_rejects_two_gate_probes_sharing_a_name():
    gate1 = Probe(name="dup", version=1, question=noul("q1?"))
    gate2 = Probe(name="dup", version=1, question=noul("q2?"))
    with pytest.raises(ValueError, match="dup"):
        build_asks(["a", "b"], _probe(), gate=[gate1, gate2])


def test_build_asks_is_pure_and_returns_one_choice_ask_plus_one_gate_ask():
    gate_probe = Probe(name="worth_it", version=1, question=noul("worth it?"))

    asks, groups = build_asks(["x", "x", "y"], _probe(), gate=[gate_probe], key=lambda c: c)

    assert isinstance(asks, list)
    assert all(isinstance(a, Ask) for a in asks)
    assert asks[0].key == "choice"
    # The gate's key carries the candidate set's digest (asks[0].probe.digest)
    # too, not just the gate's name -- a gate's answer depends on the
    # candidates (read via shared state), so its cache key must too.
    assert asks[1].key == f"gate:worth_it:{asks[0].probe.digest}"
    assert asks[1].probe is gate_probe
    assert asks[1].question is gate_probe.question
    assert dict(asks[0].question.criteria) == {"x": "x", "y": "y"}  # deduplicated: "x" appears once
    assert groups == {"x": ["x", "x"], "y": ["y"]}


def test_build_asks_choice_ask_probe_wraps_the_fully_built_question():
    asks, _groups = build_asks(["a", "b"], _probe(), key=lambda c: c)
    choice_ask = asks[0]
    assert choice_ask.probe.name == "best_fix"
    assert choice_ask.probe.version == 1
    assert choice_ask.probe.question is choice_ask.question
    assert dict(choice_ask.probe.question.criteria) == {"a": "a", "b": "b"}


def test_build_asks_on_empty_candidates_returns_nothing():
    asks, groups = build_asks([], _probe())
    assert asks == []
    assert groups == {}


def test_build_asks_checks_max_options_against_deduplicated_count():
    # 4 raw candidates, 2 unique -- must NOT raise with max_options=2.
    build_asks(["a", "a", "a", "b"], _probe(), max_options=2)

    with pytest.raises(ValueError, match="max_options"):
        build_asks(["a", "b", "c"], _probe(), max_options=2)


def test_route_answers_is_pure_and_composes_with_build_asks():
    asks, groups = build_asks(["x", "y"], _probe(), key=lambda c: c)
    probabilities = {"x": 0.9, "y": 0.1}
    answers = {"choice": ChoiceA(choice="x", confidence=0.9, probabilities=probabilities)}

    ranked = route_answers(groups, answers)

    assert ranked.ordered == ["x", "y"]
    assert ranked.probabilities == probabilities
    assert ranked.confidence == 0.9
    assert ranked.separation == 9.0
    assert ranked.gate == {}


def test_route_answers_excludes_a_missing_choice_answer():
    _asks, groups = build_asks(["x", "y"], _probe(), key=lambda c: c)

    ranked = route_answers(groups, {})  # choice judgment failed (e.g. split-on-failure exhausted)

    assert ranked.ordered == []
    assert ranked.probabilities == {}
    assert ranked.confidence is None
    assert ranked.separation is None
    assert ranked.gate == {}


def test_route_answers_separation_is_none_for_a_single_candidate():
    _asks, groups = build_asks(["only"], _probe(), key=lambda c: c)
    answers = {"choice": ChoiceA(choice="only", confidence=0.99, probabilities={"only": 1.0})}

    ranked = route_answers(groups, answers)

    assert ranked.ordered == ["only"]
    assert ranked.separation is None


def test_route_answers_separation_is_infinite_when_the_second_probability_is_zero():
    _asks, groups = build_asks(["x", "y"], _probe(), key=lambda c: c)
    answers = {"choice": ChoiceA(choice="x", confidence=1.0, probabilities={"x": 1.0, "y": 0.0})}

    ranked = route_answers(groups, answers)

    assert ranked.separation == math.inf


def test_route_answers_gate_reports_each_gate_probes_own_noul_and_excludes_a_missing_one():
    gate_a = Probe(name="gate_a", version=1, question=noul("a?"))
    gate_b = Probe(name="gate_b", version=1, question=noul("b?"))
    asks, groups = build_asks(["x"], _probe(), gate=[gate_a, gate_b], key=lambda c: c)
    from jephos.schema import NoulA

    digest = asks[0].probe.digest
    answers = {
        "choice": ChoiceA(choice="x", confidence=1.0, probabilities={"x": 1.0}),
        f"gate:gate_a:{digest}": NoulA(noul=0.7),
        # gate_b's judgment is absent, e.g. it failed.
    }

    ranked = route_answers(groups, answers, gate=[gate_a, gate_b], candidate_digest=digest)

    assert ranked.gate == {"gate_a": 0.7}


def test_rank_orders_candidates_by_probability_descending():
    backend = DeterministicBackend()
    items = ["a", "bb", "ccc"]

    result = rank(items, _probe(), backend=backend)

    assert isinstance(result, RankResult)
    assert set(result.ordered) == set(items)
    assert result.ordered[0] == max(result.probabilities, key=lambda c: result.probabilities[c])
    assert abs(sum(result.probabilities.values()) - 1.0) < 1e-9
    assert result.confidence == 0.9  # DeterministicBackend's fixed ChoiceA confidence
    assert result.run.judgments == 1


def test_rank_deduplicates_identical_candidates_into_one_option():
    backend = DeterministicBackend()

    result = rank(["x", "x", "x"], _probe(), backend=backend)

    assert backend.calls == 1
    _state, questions = backend.received[0]
    sent = next(iter(questions.values()))
    assert len(sent.criteria) == 1
    assert set(result.ordered) == {"x"}


def test_rank_uses_custom_render_and_key():
    backend = DeterministicBackend()
    items = [("id1", "aaa"), ("id2", "aaaaaaaaaa")]

    result = rank(items, _probe(), render=lambda item: item[1], key=lambda item: item[0], backend=backend)

    assert backend.calls == 1
    assert set(result.ordered) == set(items)


def test_rank_empty_candidates_is_a_fast_path_no_journal_file_zero_wall_time(tmp_path):
    journal_path = tmp_path / "journal.jsonl"

    result = rank([], _probe(), backend=_NeverCalledBackend(), journal_path=journal_path)

    assert result.ordered == []
    assert result.probabilities == {}
    assert result.confidence is None
    assert result.separation is None
    assert result.gate == {}
    assert result.run.wall_time == 0.0
    assert result.run.requests == 0
    assert not journal_path.exists()


def test_rank_rejects_a_non_choice_probe():
    with pytest.raises(TypeError, match="Choice probe"):
        rank(["a"], Probe(name="x", version=1, question=noul("is this a fix?")), backend=_NeverCalledBackend())


def test_rank_gate_absent_returns_an_empty_mapping():
    backend = DeterministicBackend()
    result = rank(["a", "b"], _probe(), backend=backend)
    assert result.gate == {}


def test_rank_single_gate_reports_its_noul_value():
    backend = DeterministicBackend()
    gate_probe = Probe(name="worth_it", version=1, question=noul("is this worth acting on?"))

    result = rank(["a", "b"], _probe(), gate=gate_probe, backend=backend)

    assert set(result.gate) == {"worth_it"}
    assert 0 <= result.gate["worth_it"] <= 1


def test_rank_multiple_gates_all_travel_in_one_physical_request():
    backend = DeterministicBackend()
    gate_a = Probe(name="gate_a", version=1, question=noul("a?"))
    gate_b = Probe(name="gate_b", version=1, question=noul("b?"))

    result = rank(["a", "b", "c"], _probe(), gate=[gate_a, gate_b], backend=backend)

    assert set(result.gate) == {"gate_a", "gate_b"}
    assert backend.calls == 1
    _state, questions = backend.received[0]
    assert len(questions) == 3  # choice + 2 gates, one physical request


def test_rank_when_the_choice_judgment_fails_gate_still_resolves_via_split_on_failure():
    from jephos.schema import ChoiceQ as _ChoiceQ

    def fail_when(questions):
        return any(isinstance(q, _ChoiceQ) for q in questions.values())

    backend = DeterministicBackend(fail_when=fail_when)
    gate_probe = Probe(name="worth_acting_on", version=1, question=noul("is any candidate valid?"))

    result = rank(["a", "b"], _probe(), gate=gate_probe, backend=backend)

    assert result.ordered == []
    assert result.probabilities == {}
    assert result.confidence is None
    assert result.separation is None
    assert set(result.gate) == {"worth_acting_on"}
    assert result.run.failed == ("choice",)


def test_rank_validates_max_options_against_backend_limits_before_any_request():
    class _SmallLimitsBackend(DeterministicBackend):
        @property
        def limits(self):
            return Limits(max_in_flight=4, max_options=2)

    backend = _SmallLimitsBackend()
    with pytest.raises(ValueError, match="max_options"):
        rank(["a", "b", "c"], _probe(), backend=backend)
    assert backend.calls == 0


def test_rank_checks_max_options_against_deduplicated_count_not_raw_count():
    class _SmallLimitsBackend(DeterministicBackend):
        @property
        def limits(self):
            return Limits(max_in_flight=4, max_options=2)

    backend = _SmallLimitsBackend()

    result = rank(["a", "a", "a", "b"], _probe(), backend=backend)  # 4 raw, 2 deduplicated

    assert backend.calls == 1
    assert set(result.ordered) == {"a", "b"}


def test_rank_is_exported_from_the_top_level_package():
    import jephos

    assert jephos.rank is rank
    assert jephos.rank_async is rank_async
    assert jephos.RankResult is RankResult


def test_rank_gate_does_not_reuse_cached_answer_across_different_candidate_sets():
    """A gate probe's answer depends on the candidate set -- it reads them
    via the shared `state`, not via its own (fixed) instructions -- so a
    cache shared across two rank() calls with different candidates but the
    same gate probe must send a fresh gate judgment for the second call, not
    silently reuse the first call's gate reading just because the gate's own
    Ask key looks identical.
    """
    backend = DeterministicBackend()
    cache = InMemoryCache()
    gate_probe = Probe(name="worth_it", version=1, question=noul("is this worth acting on?"))

    rank(["a", "b"], _probe(), gate=gate_probe, backend=backend, cache=cache)
    backend.received.clear()
    backend.calls = 0

    rank(["x", "y", "z"], _probe(), gate=gate_probe, backend=backend, cache=cache)

    assert backend.calls == 1  # one physical request for the second call too
    _state, questions = backend.received[0]
    assert len(questions) == 2  # choice AND gate both freshly asked -- gate not silently reused from the first call


def test_rank_gate_version_bump_invalidates_independently_of_ranking_probe():
    """Spec requirement: bumping a gate probe's version must invalidate its
    cached answer independent of the ranking probe's version.
    """
    backend = DeterministicBackend()
    cache = InMemoryCache()
    gate_v1 = Probe(name="worth_it", version=1, question=noul("worth it?"))
    gate_v2 = Probe(name="worth_it", version=2, question=noul("worth it?!"))

    r1 = rank(["a", "b"], _probe(), gate=gate_v1, backend=backend, cache=cache)
    assert r1.run.cache_hits == 0
    backend.received.clear()
    backend.calls = 0

    r2 = rank(["a", "b"], _probe(), gate=gate_v2, backend=backend, cache=cache)

    assert backend.calls == 1
    _state, questions = backend.received[0]
    assert len(questions) == 1  # only the gate is re-asked; choice (same candidates+probe) is a cache hit
    assert r2.run.cache_hits == 1
    assert set(r2.gate) == {"worth_it"}


def test_rank_different_gate_probes_sharing_a_cache_do_not_collide():
    backend = DeterministicBackend()
    cache = InMemoryCache()
    gate_a = Probe(name="gate_a", version=1, question=noul("a?"))
    gate_b = Probe(name="gate_b", version=1, question=noul("b?"))

    r1 = rank(["a", "b"], _probe(), gate=gate_a, backend=backend, cache=cache)
    r2 = rank(["a", "b"], _probe(), gate=gate_b, backend=backend, cache=cache)

    assert set(r1.gate) == {"gate_a"}
    assert set(r2.gate) == {"gate_b"}


def test_rank_passes_candidate_state_to_backend_only_when_a_gate_is_present():
    backend = DeterministicBackend()
    gate_probe = Probe(name="worth_it", version=1, question=noul("worth it?"))

    rank(["a", "b"], _probe(), key=lambda c: c, backend=backend)  # no gate
    state_without_gate, _questions = backend.received[0]

    backend.received.clear()
    rank(["a", "b"], _probe(), gate=gate_probe, key=lambda c: c, backend=backend)
    state_with_gate, _questions = backend.received[0]

    assert state_without_gate == ""
    assert state_with_gate == {"a": "a", "b": "b"}


# --- exact wire request, and the exact result derived from it ---


def _root_cause_probe() -> Probe:
    return Probe(
        question=choice(
            instructions={
                "log": (
                    "2026-09-26T08:14:02Z Resolving dependencies...\n"
                    "2026-09-26T08:14:03Z httpx==0.27.0 (lockfile pins 0.26.0)\n"
                    "2026-09-26T08:14:06Z Running pytest...\n"
                    "2026-09-26T08:14:09Z ImportError: cannot import name 'AsyncClient' from 'httpx'\n"
                    "2026-09-26T08:14:09Z FAILED tests/test_client.py::test_fetch_retries - ImportError"
                ),
                "question": "given the log above, which of these is the most likely root cause of the failure?",
            },
            criteria={},
        ),
    )


class _RootCauseBackend:
    """Ignores whatever it's actually asked and always returns the same two
    canned answers. i1 (the gate's answer) is only looked up when a test's
    rank() call includes a gate, so returning it unconditionally is harmless
    for the no-gate test -- one backend, reused as-is by both tests below.
    """

    limits = Limits()

    def __init__(self):
        self.calls = 0
        self.received = []

    async def ask(self, state, questions):
        self.calls += 1
        self.received.append((state, questions))
        return AskResult(
            answers={
                "i0": ChoiceA(
                    choice="the cache is stale",
                    confidence=0.51,
                    probabilities={
                        "the cache is stale": 0.51,
                        "a dependency was bumped": 0.49,
                        "the test is flaky": 0.0,
                    },
                ),
                "i1": NoulA(noul=0.93),
            },
            model="jev-1.13.0",
            request_id="req-1",
            input_tokens=516,
            output_tokens=259,
        )


def test_rank_root_cause_triage_exact_request_and_result_no_gate():
    backend = _RootCauseBackend()

    result = rank(
        ["the cache is stale", "a dependency was bumped", "the test is flaky"],
        _root_cause_probe(),
        key=lambda c: c,
        render=lambda c: None,  # each candidate's text is already its own key; no separate description needed
        backend=backend,
    )

    assert backend.calls == 1
    state, questions = backend.received[0]
    assert state == ""
    assert to_wire(questions["i0"]) == {
        "type": "choice",
        "instructions": {
            "log": (
                "2026-09-26T08:14:02Z Resolving dependencies...\n"
                "2026-09-26T08:14:03Z httpx==0.27.0 (lockfile pins 0.26.0)\n"
                "2026-09-26T08:14:06Z Running pytest...\n"
                "2026-09-26T08:14:09Z ImportError: cannot import name 'AsyncClient' from 'httpx'\n"
                "2026-09-26T08:14:09Z FAILED tests/test_client.py::test_fetch_retries - ImportError"
            ),
            "question": "given the log above, which of these is the most likely root cause of the failure?",
        },
        "criteria": {
            "the cache is stale": None,
            "a dependency was bumped": None,
            "the test is flaky": None,
        },
    }

    assert result == RankResult(
        ordered=["the cache is stale", "a dependency was bumped", "the test is flaky"],
        probabilities={
            "the cache is stale": 0.51,
            "a dependency was bumped": 0.49,
            "the test is flaky": 0.0,
        },
        confidence=0.51,
        separation=pytest.approx(0.51 / 0.49),
        gate={},
        run=RunResult(
            answers=ANY,
            requests=1,
            cache_hits=ANY,
            judgments=1,
            input_tokens=ANY,
            output_tokens=ANY,
            failed=ANY,
            wall_time=ANY,
        ),
    )


def test_rank_root_cause_triage_exact_request_and_result_with_gate():
    backend = _RootCauseBackend()
    gate = Probe(name="explains_the_failure", version=1, question=noul("does any of these actually explain the failure?"))

    result = rank(
        ["the cache is stale", "a dependency was bumped", "the test is flaky"],
        _root_cause_probe(),
        gate=gate,
        key=lambda c: c,
        render=lambda c: None,  # each candidate's text is already its own key; no separate description needed
        backend=backend,
    )

    assert backend.calls == 1  # choice and gate travel together, one physical request
    state, questions = backend.received[0]
    assert state == {
        "the cache is stale": None,
        "a dependency was bumped": None,
        "the test is flaky": None,
    }
    assert to_wire(questions["i0"]) == {
        "type": "choice",
        "instructions": {
            "log": (
                "2026-09-26T08:14:02Z Resolving dependencies...\n"
                "2026-09-26T08:14:03Z httpx==0.27.0 (lockfile pins 0.26.0)\n"
                "2026-09-26T08:14:06Z Running pytest...\n"
                "2026-09-26T08:14:09Z ImportError: cannot import name 'AsyncClient' from 'httpx'\n"
                "2026-09-26T08:14:09Z FAILED tests/test_client.py::test_fetch_retries - ImportError"
            ),
            "question": "given the log above, which of these is the most likely root cause of the failure?",
        },
        "criteria": {
            "the cache is stale": None,
            "a dependency was bumped": None,
            "the test is flaky": None,
        },
    }
    assert to_wire(questions["i1"]) == {
        "type": "noul",
        "instructions": "does any of these actually explain the failure?",
    }

    assert result == RankResult(
        ordered=["the cache is stale", "a dependency was bumped", "the test is flaky"],
        probabilities={
            "the cache is stale": 0.51,
            "a dependency was bumped": 0.49,
            "the test is flaky": 0.0,
        },
        confidence=0.51,
        separation=pytest.approx(0.51 / 0.49),
        gate={"explains_the_failure": 0.93},
        run=RunResult(
            answers=ANY,
            requests=1,
            cache_hits=ANY,
            judgments=2,
            input_tokens=ANY,
            output_tokens=ANY,
            failed=ANY,
            wall_time=ANY,
        ),
    )
