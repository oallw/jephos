import math
from unittest.mock import ANY

import pytest
from support import DeterministicBackend

from jephos.backend.base import AskResult, Limits
from jephos.orchestration.runner import Ask, RunResult
from jephos.primitives.rank import RankResult, build_asks, rank, rank_async, route_answers
from jephos.schema import ChoiceA, NoulA, choice, noul, score, to_wire


def _question():
    return choice("which of these best fixes the error?", {})


class _NeverCalledBackend:
    limits = Limits()

    async def ask(self, state, questions):
        raise AssertionError("backend must not be called")


def test_build_asks_rejects_a_non_choice_probe():
    with pytest.raises(TypeError, match="Choice question"):
        build_asks(["a"], noul("is this a fix?"))


def test_build_asks_rejects_a_probe_with_non_empty_criteria():
    with pytest.raises(ValueError, match="criteria"):
        build_asks(["a"], choice("pick one", {"a": "desc"}))


def test_build_asks_rejects_a_gate_that_is_not_noul():
    with pytest.raises(TypeError, match="Noul question"):
        build_asks(["a", "b"], _question(), gate={"bad": score("how good?", ["low", "high"])})


def test_build_asks_gate_is_a_mapping_a_bare_question_is_rejected():
    # gate is always name -> NoulQ. A caller passing a bare NoulQ directly
    # (forgetting to wrap it in a one-entry dict) gets a TypeError naming
    # the expected mapping shape.
    with pytest.raises(TypeError, match="mapping of name"):
        build_asks(["a", "b"], _question(), gate=noul("worth it?"))


def test_build_asks_gate_type_is_checked_even_for_empty_candidates():
    # Gate validation happens before the dedup loop and the empty-groups
    # fast path, so a bad gate is rejected even when there are no
    # candidates at all -- same ordering as a bad `question`.
    with pytest.raises(TypeError, match="Noul question"):
        build_asks([], _question(), gate={"bad": score("how good?", ["low", "high"])})


def test_build_asks_is_pure_and_returns_one_choice_ask_plus_one_gate_ask():
    asks, groups = build_asks(["x", "x", "y"], _question(), gate={"worth_it": noul("worth it?")}, key=lambda c: c)

    assert isinstance(asks, list)
    assert all(isinstance(a, Ask) for a in asks)
    assert asks[0].key == "choice"
    assert asks[1].key == "gate:worth_it"
    assert asks[1].probe_name == "worth_it"
    assert dict(asks[0].question.criteria) == {"x": "x", "y": "y"}  # deduplicated: "x" appears once
    assert groups == {"x": ["x", "x"], "y": ["y"]}


def test_build_asks_choice_ask_carries_the_calls_own_name_and_version():
    asks, _groups = build_asks(["a", "b"], _question(), name="best_fix", version=1, key=lambda c: c)
    choice_ask = asks[0]
    assert choice_ask.probe_name == "best_fix"
    assert choice_ask.probe_version == 1
    assert dict(choice_ask.question.criteria) == {"a": "a", "b": "b"}


def test_build_asks_on_empty_candidates_returns_nothing():
    asks, groups = build_asks([], _question())
    assert asks == []
    assert groups == {}


def test_build_asks_checks_max_options_against_deduplicated_count():
    # 4 raw candidates, 2 unique -- must NOT raise with max_options=2.
    build_asks(["a", "a", "a", "b"], _question(), max_options=2)

    with pytest.raises(ValueError, match="max_options"):
        build_asks(["a", "b", "c"], _question(), max_options=2)


def test_route_answers_is_pure_and_composes_with_build_asks():
    asks, groups = build_asks(["x", "y"], _question(), key=lambda c: c)
    probabilities = {"x": 0.9, "y": 0.1}
    answers = {"choice": ChoiceA(choice="x", confidence=0.9, probabilities=probabilities)}

    ranked = route_answers(groups, answers)

    assert ranked.ordered == ["x", "y"]
    assert ranked.probabilities == probabilities
    assert ranked.confidence == 0.9
    assert ranked.separation == 9.0
    assert ranked.gate == {}


def test_route_answers_excludes_a_missing_choice_answer():
    _asks, groups = build_asks(["x", "y"], _question(), key=lambda c: c)

    ranked = route_answers(groups, {})  # choice judgment failed (e.g. split-on-failure exhausted)

    assert ranked.ordered == []
    assert ranked.probabilities == {}
    assert ranked.confidence is None
    assert ranked.separation is None
    assert ranked.gate == {}


def test_route_answers_separation_is_none_for_a_single_candidate():
    _asks, groups = build_asks(["only"], _question(), key=lambda c: c)
    answers = {"choice": ChoiceA(choice="only", confidence=0.99, probabilities={"only": 1.0})}

    ranked = route_answers(groups, answers)

    assert ranked.ordered == ["only"]
    assert ranked.separation is None


def test_route_answers_separation_is_infinite_when_the_second_probability_is_zero():
    _asks, groups = build_asks(["x", "y"], _question(), key=lambda c: c)
    answers = {"choice": ChoiceA(choice="x", confidence=1.0, probabilities={"x": 1.0, "y": 0.0})}

    ranked = route_answers(groups, answers)

    assert ranked.separation == math.inf


def test_route_answers_gate_reports_each_gates_own_noul_and_excludes_a_missing_one():
    gate = {"gate_a": noul("a?"), "gate_b": noul("b?")}
    asks, groups = build_asks(["x"], _question(), gate=gate, key=lambda c: c)

    answers = {
        "choice": ChoiceA(choice="x", confidence=1.0, probabilities={"x": 1.0}),
        "gate:gate_a": NoulA(noul=0.7),
        # gate_b's judgment is absent, e.g. it failed.
    }

    ranked = route_answers(groups, answers, gate=gate)

    assert ranked.gate == {"gate_a": 0.7}


def test_rank_orders_candidates_by_probability_descending():
    backend = DeterministicBackend()
    items = ["a", "bb", "ccc"]

    result = rank(items, _question(), backend=backend)

    assert isinstance(result, RankResult)
    assert set(result.ordered) == set(items)
    assert result.ordered[0] == max(result.probabilities, key=lambda c: result.probabilities[c])
    assert abs(sum(result.probabilities.values()) - 1.0) < 1e-9
    assert result.confidence == 0.9  # DeterministicBackend's fixed ChoiceA confidence
    assert result.run.judgments == 1


def test_rank_deduplicates_identical_candidates_into_one_option():
    backend = DeterministicBackend()

    result = rank(["x", "x", "x"], _question(), backend=backend)

    assert backend.calls == 1
    _state, questions = backend.received[0]
    sent = next(iter(questions.values()))
    assert len(sent.criteria) == 1
    assert set(result.ordered) == {"x"}


def test_rank_uses_custom_render_and_key():
    backend = DeterministicBackend()
    items = [("id1", "aaa"), ("id2", "aaaaaaaaaa")]

    result = rank(items, _question(), render=lambda item: item[1], key=lambda item: item[0], backend=backend)

    assert backend.calls == 1
    assert set(result.ordered) == set(items)


def test_rank_empty_candidates_is_a_fast_path_no_journal_file_zero_wall_time(tmp_path):
    journal_path = tmp_path / "journal.jsonl"

    result = rank([], _question(), backend=_NeverCalledBackend(), journal_path=journal_path)

    assert result.ordered == []
    assert result.probabilities == {}
    assert result.confidence is None
    assert result.separation is None
    assert result.gate == {}
    assert result.run.wall_time == 0.0
    assert result.run.requests == 0
    assert not journal_path.exists()


def test_rank_rejects_a_non_choice_probe():
    with pytest.raises(TypeError, match="Choice question"):
        rank(["a"], noul("is this a fix?"), backend=_NeverCalledBackend())


def test_rank_gate_absent_returns_an_empty_mapping():
    backend = DeterministicBackend()
    result = rank(["a", "b"], _question(), backend=backend)
    assert result.gate == {}


def test_rank_single_gate_reports_its_noul_value():
    backend = DeterministicBackend()

    result = rank(["a", "b"], _question(), gate={"worth_it": noul("is this worth acting on?")}, backend=backend)

    assert set(result.gate) == {"worth_it"}
    assert 0 <= result.gate["worth_it"] <= 1


def test_rank_multiple_gates_all_travel_in_one_physical_request():
    backend = DeterministicBackend()
    gate = {"gate_a": noul("a?"), "gate_b": noul("b?")}

    result = rank(["a", "b", "c"], _question(), gate=gate, backend=backend)

    assert set(result.gate) == {"gate_a", "gate_b"}
    assert backend.calls == 1
    _state, questions = backend.received[0]
    assert len(questions) == 3  # choice + 2 gates, one physical request


def test_rank_when_the_choice_judgment_fails_gate_still_resolves_via_split_on_failure():
    from jephos.schema import ChoiceQ as _ChoiceQ

    def fail_when(questions):
        return any(isinstance(q, _ChoiceQ) for q in questions.values())

    backend = DeterministicBackend(fail_when=fail_when)

    result = rank(["a", "b"], _question(), gate={"worth_acting_on": noul("is any candidate valid?")}, backend=backend)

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
        rank(["a", "b", "c"], _question(), backend=backend)
    assert backend.calls == 0


def test_rank_checks_max_options_against_deduplicated_count_not_raw_count():
    class _SmallLimitsBackend(DeterministicBackend):
        @property
        def limits(self):
            return Limits(max_in_flight=4, max_options=2)

    backend = _SmallLimitsBackend()

    result = rank(["a", "a", "a", "b"], _question(), backend=backend)  # 4 raw, 2 deduplicated

    assert backend.calls == 1
    assert set(result.ordered) == {"a", "b"}


def test_rank_is_exported_from_the_top_level_package():
    import jephos

    assert jephos.rank is rank
    assert jephos.rank_async is rank_async
    assert jephos.RankResult is RankResult


def test_rank_passes_candidate_state_to_backend_only_when_a_gate_is_present():
    backend = DeterministicBackend()

    rank(["a", "b"], _question(), key=lambda c: c, backend=backend)  # no gate
    state_without_gate, _questions = backend.received[0]

    backend.received.clear()
    rank(["a", "b"], _question(), gate={"worth_it": noul("worth it?")}, key=lambda c: c, backend=backend)
    state_with_gate, _questions = backend.received[0]

    assert state_without_gate == ""
    assert state_with_gate == {"a": "a", "b": "b"}


# --- exact wire request, and the exact result derived from it ---


def _root_cause_question():
    return choice(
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
        _root_cause_question(),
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
            judgments=1,
            input_tokens=ANY,
            output_tokens=ANY,
            failed=ANY,
            wall_time=ANY,
            attempts=ANY,
        ),
    )


def test_rank_root_cause_triage_exact_request_and_result_with_gate():
    backend = _RootCauseBackend()

    result = rank(
        ["the cache is stale", "a dependency was bumped", "the test is flaky"],
        _root_cause_question(),
        gate={"explains_the_failure": noul("does any of these actually explain the failure?")},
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
            judgments=2,
            input_tokens=ANY,
            output_tokens=ANY,
            failed=ANY,
            wall_time=ANY,
            attempts=ANY,
        ),
    )


def test_default_option_keys_are_short_opaque_names_not_hashes():
    asks, groups = build_asks(["a long candidate " * 20, "b", "b"], _question())

    assert list(groups) == ["c0", "c1"]
    assert list(asks[0].question.criteria) == ["c0", "c1"]
