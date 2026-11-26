"""minimize: batched delta debugging, one round per step, and a confirmation round that re-judges the result."""

import pytest

from jephos.algorithm import RoundResult, Usage, drive_with
from jephos.backend.base import AskResult, Limits
from jephos.orchestration import runner
from jephos.primitives.minimize import LineChunker, Minimize, minimize
from jephos.schema import NoulA, choice, noul


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BASE_DELAY", 0.0)


QUESTION = noul("does this config still crash the parser?")
SOURCE = "line-a\nline-b\nline-c\nline-d\nline-e\nline-f\nline-g\nline-h"


def crashes(text):
    lines = text.split("\n")
    return 0.9 if "line-c" in lines and "line-f" in lines else 0.1


class OracleBackend:
    """Answers each Noul with `oracle(text, times_asked_before)`; returns None from the oracle to fail that judgment."""

    def __init__(self, oracle):
        self._oracle = oracle
        self._asked = {}
        self.limits = Limits(max_in_flight=4)
        self.calls = 0
        self.received = []

    async def ask(self, state, questions):
        self.calls += 1
        self.received.append(questions)
        answers = {}
        for name, q in questions.items():
            text = q.instructions["item"]
            p = self._oracle(text, self._asked.get(text, 0))
            self._asked[text] = self._asked.get(text, 0) + 1
            if p is not None:
                answers[name] = NoulA(noul=p)
        return AskResult(answers=answers, model="m", request_id="r", input_tokens=1, output_tokens=0)


def test_reduces_eight_lines_to_the_two_that_matter_and_confirms():
    backend = OracleBackend(lambda text, before: crashes(text))

    result = minimize(SOURCE, QUESTION, LineChunker(), backend=backend)

    assert result.minimal == "line-c\nline-f"
    assert result.removed == ["line-a\nline-b", "line-g\nline-h", "line-d", "line-e"]
    assert result.rounds == 6
    assert result.confirmed is True
    assert result.items == [SOURCE]
    assert result.failed == ()
    assert result.model == "m"
    assert backend.calls == 6
    assert [len(questions) for questions in backend.received] == [2, 8, 2, 8, 2, 3]


def test_each_step_is_one_round_and_no_reduction_is_asked_twice():
    rounds = []

    def send(round_):
        rounds.append(round_)
        answers = {ask.key: NoulA(noul=crashes(ask.question.instructions["item"])) for ask in round_.asks}
        return RoundResult(answers=answers, failed=(), usage=Usage(), model="m")

    result = drive_with(Minimize(QUESTION, LineChunker()).run_steps(SOURCE), send)

    assert [len(r.asks) for r in rounds] == [2, 8, 2, 8, 2, 3]
    reduction_texts = [ask.question.instructions["item"] for r in rounds[:-1] for ask in r.asks]
    assert len(reduction_texts) == 22
    assert len(set(reduction_texts)) == 22
    assert [ask.question.instructions["item"] for ask in rounds[-1].asks] == ["line-c\nline-f", "line-f", "line-c"]
    assert result.rounds == 6


def test_a_candidate_question_carries_the_text_and_the_question():
    backend = OracleBackend(lambda text, before: crashes(text))

    minimize("line-c\nline-f", QUESTION, LineChunker(), backend=backend)

    first = list(backend.received[0].values())
    assert [q.instructions for q in first] == [
        {"question": "does this config still crash the parser?", "item": "line-c"},
        {"question": "does this config still crash the parser?", "item": "line-f"},
    ]


def test_without_confirm_there_is_no_confirmation_round():
    backend = OracleBackend(lambda text, before: crashes(text))

    result = minimize(SOURCE, QUESTION, LineChunker(), backend=backend, confirm=False)

    assert result.minimal == "line-c\nline-f"
    assert result.rounds == 5
    assert result.confirmed is False
    assert [len(questions) for questions in backend.received] == [2, 8, 2, 8, 2]


def test_a_minimal_input_that_no_longer_passes_on_re_judging_is_not_confirmed():
    def noisy(text, before):
        if text == "line-c\nline-f" and before > 0:
            return 0.2
        return crashes(text)

    result = minimize(SOURCE, QUESTION, LineChunker(), backend=OracleBackend(noisy))

    assert result.minimal == "line-c\nline-f"
    assert result.rounds == 6
    assert result.confirmed is False


def test_a_removal_that_passes_on_re_judging_is_not_confirmed():
    def noisy(text, before):
        if text == "line-c" and before > 0:
            return 0.8
        return crashes(text)

    result = minimize(SOURCE, QUESTION, LineChunker(), backend=OracleBackend(noisy))

    assert result.minimal == "line-c\nline-f"
    assert result.confirmed is False


def test_max_rounds_stops_the_reduction_early_and_still_confirms():
    backend = OracleBackend(lambda text, before: crashes(text))

    result = minimize(SOURCE, QUESTION, LineChunker(), backend=backend, max_rounds=2)

    assert result.minimal == "line-c\nline-d\nline-e\nline-f\nline-g\nline-h"
    assert result.removed == ["line-a\nline-b"]
    assert result.rounds == 3
    assert result.confirmed is False
    assert [len(questions) for questions in backend.received] == [2, 8, 7]


def test_failed_judgments_count_as_not_misbehaving_and_the_run_still_ends():
    backend = OracleBackend(lambda text, before: None)

    result = minimize(SOURCE, QUESTION, LineChunker(), backend=backend)

    assert result.minimal == SOURCE
    assert result.removed == []
    assert result.rounds == 4
    assert result.confirmed is False
    assert [len(questions) for questions in backend.received] == [2, 8, 16, 9]


def test_a_single_line_has_nothing_to_remove():
    backend = OracleBackend(lambda text, before: 0.9)

    result = minimize("line-c", QUESTION, LineChunker(), backend=backend)

    assert result.minimal == "line-c"
    assert result.rounds == 1
    assert result.confirmed is True
    assert [len(questions) for questions in backend.received] == [1]


def test_one_flipped_verdict_misleads_a_single_vote_and_is_outvoted_by_three():
    def flips_once(text, before):
        if text == "line-a\nline-b\nline-c\nline-d" and before == 0:
            return 0.9  # a false "still crashes" on the first judgment of this half only
        return crashes(text)

    single = minimize(SOURCE, QUESTION, LineChunker(), backend=OracleBackend(flips_once))
    voted = minimize(SOURCE, QUESTION, LineChunker(), backend=OracleBackend(flips_once), votes=3)

    assert single.minimal == "line-a\nline-b\nline-c\nline-d"
    assert single.confirmed is False
    assert voted.minimal == "line-c\nline-f"
    assert voted.confirmed is True


def test_votes_are_averaged_before_the_accept_test():
    def by_vote(table):
        return lambda text, before: table[before] if text == "line-c" else 0.1

    passes = minimize("line-c\nline-f", QUESTION, LineChunker(), backend=OracleBackend(by_vote([0.9, 0.1, 0.9])), votes=3)
    fails = minimize("line-c\nline-f", QUESTION, LineChunker(), backend=OracleBackend(by_vote([0.9, 0.1, 0.1])), votes=3)

    assert passes.minimal == "line-c"
    assert fails.minimal == "line-c\nline-f"


def test_a_failed_vote_is_left_out_of_the_mean():
    def one_vote_fails(text, before):
        if text == "line-c":
            return [0.9, None, 0.2][before]  # mean of the answered votes is 0.55
        return 0.1

    result = minimize("line-c\nline-f", QUESTION, LineChunker(), backend=OracleBackend(one_vote_fails), votes=3)

    assert result.minimal == "line-c"


def test_every_vote_is_its_own_judgment_and_confirmation_votes_too():
    rounds = []

    def send(round_):
        rounds.append(round_)
        answers = {ask.key: NoulA(noul=crashes(ask.question.instructions["item"])) for ask in round_.asks}
        return RoundResult(answers=answers, failed=(), usage=Usage(judgments=len(round_.asks)), model="m")

    result = drive_with(Minimize(QUESTION, LineChunker(), votes=3).run_steps(SOURCE), send)

    assert result.minimal == "line-c\nline-f"
    assert result.rounds == 6
    assert result.run.judgments == 75
    assert [len(r.asks) for r in rounds] == [6, 24, 6, 24, 6, 9]
    assert [r.fresh for r in rounds] == [True, True, True, True, True, True]
    confirm = rounds[-1].asks
    assert [ask.key for ask in confirm] == [
        "minimal",
        "without:0",
        "without:1",
        "minimal:vote1",
        "without:0:vote1",
        "without:1:vote1",
        "minimal:vote2",
        "without:0:vote2",
        "without:1:vote2",
    ]
    assert [ask.question.instructions["item"] for ask in confirm] == ["line-c\nline-f", "line-f", "line-c"] * 3
    first = [ask.question.instructions["item"] for ask in rounds[0].asks]
    assert first == ["line-a\nline-b\nline-c\nline-d", "line-e\nline-f\nline-g\nline-h"] * 3
    assert len({ask.key for r in rounds for ask in r.asks}) == 75


def test_a_single_vote_reduction_round_may_be_answered_from_a_resumed_journal():
    rounds = []

    def send(round_):
        rounds.append(round_)
        answers = {ask.key: NoulA(noul=crashes(ask.question.instructions["item"])) for ask in round_.asks}
        return RoundResult(answers=answers, failed=(), usage=Usage(), model="m")

    drive_with(Minimize(QUESTION, LineChunker()).run_steps(SOURCE), send)

    assert {r.fresh for r in rounds[:-1]} == {False}  # the last round is the confirmation, which is always fresh


def test_votes_below_one_are_rejected():
    with pytest.raises(ValueError, match="votes must be at least 1"):
        Minimize(QUESTION, LineChunker(), votes=0)


def test_line_chunker_cuts_contiguous_runs_and_joins_them_back():
    chunker = LineChunker()

    assert chunker.split("a\nb\nc\nd\ne", 2) == ["a\nb\nc", "d\ne"]
    assert chunker.split("a\nb\nc\nd\ne", 3) == ["a\nb", "c\nd", "e"]
    assert chunker.split("a\nb\nc", 10) == ["a", "b", "c"]
    assert chunker.split("a", 2) == ["a"]
    assert chunker.join(["a\nb", "c"]) == "a\nb\nc"
    assert chunker.join(chunker.split("a\nb\n", 2)) == "a\nb\n"


def test_a_non_noul_question_is_rejected():
    with pytest.raises(TypeError, match="Noul question"):
        Minimize(choice("which?", {"a": None}), LineChunker())


def test_the_confirmation_round_is_always_fresh():
    rounds = []

    def send(round_):
        rounds.append(round_)
        answers = {ask.key: NoulA(noul=crashes(ask.question.instructions["item"])) for ask in round_.asks}
        return RoundResult(answers=answers, failed=(), usage=Usage(), model="m")

    drive_with(Minimize(QUESTION, LineChunker()).run_steps(SOURCE), send)

    assert rounds[-1].fresh is True
    assert {r.fresh for r in rounds[:-1]} == {False}
