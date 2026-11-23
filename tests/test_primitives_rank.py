import pytest
from support import TableBackend, WeightedChoiceBackend

from jephos.algorithm import BackendExecutor, RoundResult, Usage, drive_with
from jephos.backend.base import AskResult, Limits
from jephos.orchestration.runner import Ask
from jephos.primitives.rank import Rank, RankResult, build_asks, rank, route_answers
from jephos.schema import ChoiceA, NoulQ, choice, noul, score, to_wire

CAUSES = ["the cache is stale", "a dependency was bumped", "the test is flaky"]
CAUSE_WEIGHTS = {"the cache is stale": 3, "a dependency was bumped": 6, "the test is flaky": 1}


def _question():
    return choice("which of these best fixes the error?", {})


class _NeverCalledBackend:
    limits = Limits()

    async def ask(self, state, questions):
        raise AssertionError("backend must not be called")


# --- construction ---


def test_rank_rejects_a_non_choice_question():
    with pytest.raises(TypeError, match="Choice question"):
        Rank(noul("is this a fix?"))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="Choice question"):
        rank(["a"], noul("is this a fix?"), backend=_NeverCalledBackend())  # type: ignore[arg-type]


def test_rank_rejects_a_question_with_non_empty_criteria():
    with pytest.raises(ValueError, match="criteria"):
        Rank(choice("pick one", {"a": "desc"}))


def test_rank_rejects_a_gate_entry_that_is_not_noul():
    with pytest.raises(TypeError, match="Noul question"):
        Rank(_question(), gate={"bad": score("how good?", ["low", "high"])})  # type: ignore[dict-item]


# --- build_asks / route_answers: pure ---


def test_build_asks_returns_one_choice_ask_plus_one_ask_per_gate_all_sent_together():
    gate = {"worth_it": noul("worth it?"), "safe": noul("safe?")}

    asks = build_asks({"c0": "x", "c1": "y"}, _question(), gate)

    assert all(isinstance(ask, Ask) for ask in asks)
    assert [ask.key for ask in asks] == ["choice", "gate:worth_it", "gate:safe"]
    assert asks[0].question.criteria == {"c0": "x", "c1": "y"}
    assert asks[1].probe_name == "worth_it"
    assert [ask.together for ask in asks] == ["final", "final", "final"]


def test_route_answers_reads_probabilities_confidence_and_separation():
    answer = ChoiceA(choice="x", confidence=0.9, probabilities={"x": 0.9, "y": 0.1})

    assert route_answers(answer) == ({"x": 0.9, "y": 0.1}, 0.9, pytest.approx(9.0))


def test_route_answers_separation_is_none_for_a_single_candidate_or_a_zero_runner_up():
    only = ChoiceA(choice="only", confidence=0.99, probabilities={"only": 1.0})
    tied_at_zero = ChoiceA(choice="x", confidence=1.0, probabilities={"x": 1.0, "y": 0.0})

    assert route_answers(only) == ({"only": 1.0}, 0.99, None)
    assert route_answers(tied_at_zero) == ({"x": 1.0, "y": 0.0}, 1.0, None)


def test_route_answers_for_a_missing_answer_is_empty():
    assert route_answers(None) == ({}, None, None)


def test_the_algorithm_runs_without_a_backend_when_driven_with_canned_answers():
    sent = []

    def send(round_):
        sent.append(round_)
        answers = {"choice": ChoiceA(choice="c1", confidence=0.7, probabilities={"c0": 0.3, "c1": 0.7})}
        return RoundResult(answers=answers, failed=(), usage=Usage(requests=1, judgments=1), model="canned")

    result = drive_with(Rank(_question()).run_steps(["a", "b"]), send)

    assert len(sent) == 1
    assert result.head == (1, 0)
    assert result.probability == [0.3, 0.7]
    assert result.model == "canned"


# --- run ---


def test_rank_orders_candidates_by_probability_and_aligns_probability_to_positions():
    backend = WeightedChoiceBackend(CAUSE_WEIGHTS)

    result = rank(CAUSES, _question(), backend=backend)

    assert isinstance(result, RankResult)
    assert result.items == CAUSES
    assert result.head == (1, 0, 2)
    assert result.head_items == ["a dependency was bumped", "the cache is stale", "the test is flaky"]
    assert result.tail == ()
    assert result.probability == [pytest.approx(0.3), pytest.approx(0.6), pytest.approx(0.1)]
    assert result.confidence == pytest.approx(0.6)
    assert result.separation == pytest.approx(2.0)
    assert result.gate == {}
    assert result.failed == ()
    assert result.model == "weighted-model"
    assert result.plan is None
    assert result.run.requests == 1
    assert result.run.judgments == 1


def test_rank_promises_only_the_top_positions_and_returns_the_tail_in_input_order():
    weights = {"a": 1, "b": 5, "c": 2, "d": 7, "e": 3}

    result = rank(list(weights), _question(), top=2, backend=WeightedChoiceBackend(weights))

    assert result.head == (3, 1)
    assert result.tail == (0, 2, 4)
    assert result.probability == [
        pytest.approx(1 / 18),
        pytest.approx(5 / 18),
        pytest.approx(2 / 18),
        pytest.approx(7 / 18),
        pytest.approx(3 / 18),
    ]


def test_rank_deduplicates_identical_candidates_into_one_option_and_keeps_every_position():
    backend = WeightedChoiceBackend({"x": 3, "y": 1})

    result = rank(["y", "x", "y", "x"], _question(), backend=backend)

    _state, questions = backend.received[0]
    assert questions["i0"].criteria == {"c0": "y", "c1": "x"}
    assert result.head == (1, 3, 0, 2)  # both copies of the likelier candidate first, each in input order
    assert result.probability == [0.25, 0.75, 0.25, 0.75]


def test_rank_uses_custom_render_and_key():
    backend = WeightedChoiceBackend({"alpha": 3, "beta": 1})
    candidates = [{"id": 1, "text": "alpha"}, {"id": 2, "text": "beta"}, {"id": 1, "text": "ignored duplicate of id 1"}]

    result = rank(candidates, _question(), render=lambda c: c["text"], key=lambda c: str(c["id"]), backend=backend)

    assert backend.received[0][1]["i0"].criteria == {"c0": "alpha", "c1": "beta"}
    assert result.head_items == [candidates[0], candidates[2], candidates[1]]


def test_rank_empty_candidates_returns_an_empty_result():
    result = rank([], _question(), backend=_NeverCalledBackend())

    assert result.items == []
    assert result.head == ()
    assert result.tail == ()
    assert result.probability == []
    assert result.run.requests == 0


def test_rank_accepts_an_executor():
    executor = BackendExecutor(WeightedChoiceBackend(CAUSE_WEIGHTS))

    Rank(_question()).run(CAUSES, executor)

    assert executor.totals().requests == 1


def test_rank_when_the_choice_fails_every_position_is_failed():
    result = rank(["a", "b"], _question(), backend=TableBackend({}))

    assert result.failed == (0, 1)
    assert result.head == ()
    assert result.tail == (0, 1)
    assert result.probability == [None, None]
    assert result.confidence is None
    assert result.separation is None
    assert result.run.failed == 1


# --- gate ---


def test_rank_gate_reports_each_gates_own_value():
    backend = WeightedChoiceBackend(CAUSE_WEIGHTS, gates={"does any of these explain the failure?": 0.93})

    result = rank(CAUSES, _question(), gate={"explains": noul("does any of these explain the failure?")}, backend=backend)

    assert result.gate == {"explains": 0.93}
    assert backend.calls == 1  # the choice and the gate travel in one request
    assert result.run.judgments == 2


def test_rank_multiple_gates_travel_in_one_request_with_the_choice():
    backend = WeightedChoiceBackend({"a": 1, "b": 1}, gates={"g1?": 0.2, "g2?": 0.8})

    result = rank(["a", "b"], _question(), gate={"first": noul("g1?"), "second": noul("g2?")}, backend=backend)

    assert backend.calls == 1
    assert len(backend.received[0][1]) == 3
    assert result.gate == {"first": 0.2, "second": 0.8}


def test_rank_passes_the_candidates_as_state_only_when_a_gate_is_present():
    backend = WeightedChoiceBackend({"a": 1, "b": 1}, gates={"worth it?": 0.5})

    rank(["a", "b"], _question(), backend=backend)
    rank(["a", "b"], _question(), gate={"worth_it": noul("worth it?")}, backend=backend)

    assert backend.received[0][0] == ""
    assert backend.received[1][0] == {"c0": "a", "c1": "b"}


def test_rank_a_gate_the_backend_does_not_answer_is_left_out_and_the_ranking_is_kept():
    class OmitsGateBackend(WeightedChoiceBackend):
        async def ask(self, state, questions):
            result = await super().ask(state, questions)
            result.answers.pop("i1", None)
            return result

    backend = OmitsGateBackend({"a": 3, "b": 1}, gates={"worth it?": 0.5})

    result = rank(["a", "b"], _question(), gate={"worth_it": noul("worth it?")}, backend=backend)

    assert result.head == (0, 1)
    assert result.probability == [0.75, 0.25]
    assert result.gate == {}
    assert result.failed == ()
    assert result.run.failed == 1


# --- windows ---


def test_rank_orders_more_candidates_than_one_request_holds_through_windows():
    weights = {"a": 1, "b": 8, "c": 1, "d": 2, "e": 6, "f": 2}
    backend = WeightedChoiceBackend(weights, limits=Limits(max_options=4, max_in_flight=4))

    result = Rank(_question(), window=3, finalists=1).run(list(weights), backend)

    assert backend.calls == 3  # two windows, then the final over their winners
    windows = sorted([list(q["i0"].criteria.values()) for _s, q in backend.received[:2]])
    assert windows == [["a", "b", "c"], ["d", "e", "f"]]
    assert list(backend.received[2][1]["i0"].criteria.values()) == ["b", "e"]
    assert result.head[:2] == (1, 4)  # the finalists, ordered by the final Choice
    assert result.head == (1, 4)  # only the finalists were compared with each other
    assert result.tail == (0, 2, 3, 5)  # the rest, in input order: nothing is promised about their order
    assert result.probability == [
        pytest.approx(0.1),  # a, from its window
        pytest.approx(4 / 7),  # b, from the final
        pytest.approx(0.1),
        pytest.approx(0.2),
        pytest.approx(3 / 7),  # e, from the final
        pytest.approx(0.2),
    ]
    assert result.run.requests == 3


def test_rank_refuses_when_windows_would_need_more_than_two_stages():
    with pytest.raises(ValueError, match="two stages"):
        Rank(_question(), window=2, finalists=1).run(
            [str(i) for i in range(10)], WeightedChoiceBackend({str(i): 1 for i in range(10)}, limits=Limits(max_options=4))
        )


# --- exact request and result ---


def _root_cause_question():
    return choice(
        instructions={
            "log": "httpx==0.27.0 (lockfile pins 0.26.0)\nImportError: cannot import name 'AsyncClient' from 'httpx'",
            "question": "given the log above, which of these is the most likely root cause of the failure?",
        },
        criteria={},
    )


def test_rank_root_cause_triage_exact_request_and_result_with_gate():
    backend = WeightedChoiceBackend(CAUSE_WEIGHTS, gates={"does any of these actually explain the failure?": 0.93})

    result = rank(
        CAUSES,
        _root_cause_question(),
        gate={"explains_the_failure": noul("does any of these actually explain the failure?")},
        backend=backend,
    )

    state, questions = backend.received[0]
    assert state == {"c0": "the cache is stale", "c1": "a dependency was bumped", "c2": "the test is flaky"}
    assert to_wire(questions["i0"]) == {
        "type": "choice",
        "instructions": {
            "log": "httpx==0.27.0 (lockfile pins 0.26.0)\nImportError: cannot import name 'AsyncClient' from 'httpx'",
            "question": "given the log above, which of these is the most likely root cause of the failure?",
        },
        "criteria": {"c0": "the cache is stale", "c1": "a dependency was bumped", "c2": "the test is flaky"},
    }
    assert isinstance(questions["i1"], NoulQ)
    assert to_wire(questions["i1"]) == {"type": "noul", "instructions": "does any of these actually explain the failure?"}
    assert result.head_items == ["a dependency was bumped", "the cache is stale", "the test is flaky"]
    assert result.gate == {"explains_the_failure": 0.93}
    assert result.confidence == pytest.approx(0.6)
    assert result.separation == pytest.approx(2.0)
    assert (result.run.requests, result.run.judgments, result.run.input_tokens, result.run.output_tokens) == (1, 2, 100, 20)


class CountingBackend:
    def __init__(self, *, fail_when_options=None):
        self.limits = Limits(max_options=4, max_in_flight=4)
        self.calls = 0
        self._fail_when_options = fail_when_options

    async def ask(self, state, questions):
        self.calls += 1
        question = next(iter(questions.values()))
        if self._fail_when_options is not None and len(question.criteria) == self._fail_when_options:
            raise ValueError("bad request")
        names = list(question.criteria)
        probabilities = {n: (0.7 if i == 0 else 0.3 / (len(names) - 1)) for i, n in enumerate(names)}
        answers = {"i0": ChoiceA(choice=names[0], confidence=0.7, probabilities=probabilities)}
        return AskResult(answers=answers, model="m", request_id="r", input_tokens=1, output_tokens=0)


def test_rank_of_nothing_sends_no_request():
    backend = CountingBackend()

    result = Rank(_question()).run([], backend)

    assert backend.calls == 0
    assert result.head == ()
    assert result.failed == ()


def test_a_windowed_rank_whose_final_choice_fails_ranks_nothing_and_reports_every_position_failed():
    backend = CountingBackend(fail_when_options=2)  # two windows of three, then a final over two winners

    result = Rank(_question(), window=3, finalists=1).run(["a", "b", "c", "d", "e", "f"], backend)

    assert result.head == ()
    assert result.failed == (0, 1, 2, 3, 4, 5)
    assert result.run.failed == 1
