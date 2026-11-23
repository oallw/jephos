"""group: pair judgments become edges, a pivot clustering turns them into clusters, and contradictions are counted."""

import pytest

from jephos.algorithm import RoundResult, Usage, drive_with
from jephos.backend.base import AskResult, Limits
from jephos.orchestration import runner
from jephos.primitives.group import Group, group
from jephos.schema import NoulA, choice, noul


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BASE_DELAY", 0.0)


QUESTION = noul("do these two describe the same animal?")


def same_species(a, b):
    return 0.9 if a.split(":")[0] == b.split(":")[0] else 0.1


class PairBackend:
    """Answers each pair question with `judge(a, b)`; a pair in `omit` gets no answer, so its judgment fails."""

    def __init__(self, judge, omit=()):
        self._judge = judge
        self._omit = {frozenset(pair) for pair in omit}
        self.limits = Limits(max_in_flight=4)
        self.calls = 0
        self.received = []

    async def ask(self, state, questions):
        self.calls += 1
        self.received.append(questions)
        answers = {}
        for name, q in questions.items():
            a, b = q.instructions["a"], q.instructions["b"]
            if frozenset((a, b)) not in self._omit:
                answers[name] = NoulA(noul=self._judge(a, b))
        return AskResult(answers=answers, model="m", request_id="r", input_tokens=1, output_tokens=0)


def test_every_pair_is_judged_without_neighbours_and_packed_into_requests():
    backend = PairBackend(same_species)

    result = group(["cat:1", "dog:1", "cat:2", "dog:2", "eel:1"], QUESTION, backend=backend, pack_size=4)

    assert result.clusters == [[0, 2], [1, 3], [4]]
    assert result.assignment == [0, 1, 0, 1, 2]
    assert result.violations == 0
    assert result.unjudged_pairs == 0
    assert result.failed == ()
    assert result.p_same[(0, 2)] == 0.9
    assert result.p_same[(0, 1)] == 0.1
    assert len(result.p_same) == 10
    assert result.cluster_items == [["cat:1", "cat:2"], ["dog:1", "dog:2"], ["eel:1"]]
    assert backend.calls == 3
    assert [len(questions) for questions in backend.received] == [4, 4, 2]
    assert result.run.judgments == 10
    assert result.model == "m"


def test_a_pair_question_carries_both_items_and_the_question():
    backend = PairBackend(same_species)

    group(["dog:1", "cat:1"], QUESTION, backend=backend)

    [questions] = backend.received
    [q] = questions.values()
    assert q.instructions == {"question": "do these two describe the same animal?", "a": "cat:1", "b": "dog:1"}


def test_a_blocker_limits_judgments_to_neighbour_pairs():
    backend = PairBackend(same_species)
    seen = []

    def blocker(items, k):
        seen.append((list(items), k))
        return [[2], [3], [0], [1]]

    result = Group(QUESTION, blocker=blocker, neighbours=1).run(["cat:1", "dog:1", "cat:2", "dog:2"], backend)

    assert seen == [(["cat:1", "dog:1", "cat:2", "dog:2"], 1)]
    assert result.clusters == [[0, 2], [1, 3]]
    assert result.assignment == [0, 1, 0, 1]
    assert result.unjudged_pairs == 4
    assert result.violations == 0
    assert backend.calls == 1
    assert [len(questions) for questions in backend.received] == [2]


def test_run_steps_with_neighbours_asks_the_union_of_neighbour_pairs_in_one_round():
    rounds = []

    def send(round_):
        rounds.append(round_)
        answers = {
            ask.key: NoulA(noul=same_species(ask.question.instructions["a"], ask.question.instructions["b"]))
            for ask in round_.asks
        }
        return RoundResult(answers=answers, failed=(), usage=Usage(), model="m")

    # (0, 1) is offered from both sides and judged once; (1, 2) is offered only by position 2.
    steps = Group(QUESTION).run_steps(["cat:1", "cat:2", "dog:1"], neighbours=[[1], [0], [1, 2]])
    result = drive_with(steps, send)

    assert len(rounds) == 1
    assert sorted((a.question.instructions["a"], a.question.instructions["b"]) for a in rounds[0].asks) == [
        ("cat:1", "cat:2"),
        ("cat:2", "dog:1"),
    ]
    assert result.clusters == [[0, 1], [2]]
    assert result.unjudged_pairs == 1


def test_neighbour_lists_must_cover_every_position():
    with pytest.raises(ValueError, match="neighbours has 1 entries for 2 items"):
        next(Group(QUESTION).run_steps(["a", "b"], neighbours=[[1]]))


def test_a_triple_with_exactly_two_edges_is_a_violation():
    table = {frozenset(("a", "b")): 0.9, frozenset(("b", "c")): 0.9, frozenset(("a", "c")): 0.1}
    backend = PairBackend(lambda a, b: table[frozenset((a, b))])

    result = group(["a", "b", "c"], QUESTION, backend=backend)

    assert result.violations == 1
    assert result.clusters == [[0, 1], [2]]
    assert result.assignment == [0, 0, 1]
    assert result.unjudged_pairs == 0


def test_a_consistent_triple_is_not_a_violation():
    backend = PairBackend(lambda a, b: 0.9)

    result = group(["a", "b", "c"], QUESTION, backend=backend)

    assert result.violations == 0
    assert result.clusters == [[0, 1, 2]]


def test_a_failed_pair_judgment_counts_as_unjudged_and_breaks_no_triple():
    table = {frozenset(("a", "b")): 0.9, frozenset(("b", "c")): 0.9}
    backend = PairBackend(lambda a, b: table[frozenset((a, b))], omit=[("a", "c")])

    result = group(["a", "b", "c"], QUESTION, backend=backend)

    assert result.unjudged_pairs == 1
    assert result.violations == 0
    assert result.p_same == {(0, 1): 0.9, (1, 2): 0.9}
    assert result.clusters == [[0, 1], [2]]
    assert result.failed == ()


def test_pairs_with_identical_text_share_one_judgment():
    backend = PairBackend(same_species)

    result = group(["cat:1", "cat:1", "dog:1"], QUESTION, backend=backend)

    assert [len(questions) for questions in backend.received] == [2]
    assert result.clusters == [[0, 1], [2]]
    assert result.p_same == {(0, 1): 0.9, (0, 2): 0.1, (1, 2): 0.1}


def test_one_item_sends_nothing():
    backend = PairBackend(same_species)

    result = group(["cat:1"], QUESTION, backend=backend)

    assert backend.calls == 0
    assert result.clusters == [[0]]
    assert result.assignment == [0]
    assert result.model is None


def test_same_above_sets_the_edge_threshold():
    backend = PairBackend(lambda a, b: 0.6)

    result = group(["a", "b"], QUESTION, backend=backend, same_above=0.7)

    assert result.clusters == [[0], [1]]


def test_a_blocker_without_neighbours_is_rejected():
    with pytest.raises(ValueError, match="neighbours"):
        Group(QUESTION, blocker=lambda items, k: [[] for _ in items])


def test_a_non_noul_question_is_rejected():
    with pytest.raises(TypeError, match="Noul question"):
        Group(choice("which?", {"a": None}))


def test_fitting_is_not_implemented():
    backend = PairBackend(same_species)

    with pytest.raises(NotImplementedError, match="not implemented"):
        Group(QUESTION).fit(["a", "b"], backend)
    with pytest.raises(NotImplementedError, match="not implemented"):
        Group(QUESTION).fit_steps(["a", "b"])
    with pytest.raises(NotImplementedError, match="not implemented"):
        group(["a", "b"], QUESTION, backend=backend, plan="auto")
