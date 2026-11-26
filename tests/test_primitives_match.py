"""match: pair judgments across two sets become weighted edges, and an assignment picks the partners."""

import itertools
import random
import time

import pytest

from jephos.algorithm import RoundResult, Usage, drive_with
from jephos.backend.base import AskResult, Limits
from jephos.orchestration import runner
from jephos.primitives.match import Match, assign, match
from jephos.schema import NoulA, choice, noul


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BASE_DELAY", 0.0)


QUESTION = noul("do these two records describe the same animal?")


def same_species(left, right):
    return 0.9 if left.split(":")[0] == right.split(":")[0] else 0.1


class PairBackend:
    """Answers each pair question with `judge(left, right)`; a (left, right) pair in `omit` gets no answer, so it fails."""

    def __init__(self, judge, omit=()):
        self._judge = judge
        self._omit = set(omit)
        self.limits = Limits(max_in_flight=4)
        self.calls = 0
        self.received = []

    async def ask(self, state, questions):
        self.calls += 1
        self.received.append(questions)
        answers = {}
        for name, q in questions.items():
            left, right = q.instructions["left"], q.instructions["right"]
            if (left, right) not in self._omit:
                answers[name] = NoulA(noul=self._judge(left, right))
        return AskResult(answers=answers, model="m", request_id="r", input_tokens=1, output_tokens=0)


def table_judge(table, other=0.1):
    return lambda left, right: table.get((left, right), other)


# L0-R0 is the strongest pair, but taking it leaves L1 without a partner; L0-R1 and L1-R0 together weigh more.
CONFLICT = {("L0", "R0"): 0.9, ("L0", "R1"): 0.8, ("L1", "R0"): 0.85}


def test_every_pair_is_judged_without_a_blocker_and_packed_into_requests():
    backend = PairBackend(same_species)

    result = match(["cat:L", "dog:L", "eel:L"], ["dog:R", "cat:R", "owl:R"], QUESTION, backend=backend, pack_size=4)

    assert result.pairs == ((0, 1), (1, 0))
    assert result.matched_items == [("cat:L", "cat:R"), ("dog:L", "dog:R")]
    assert result.partners == [1, 0, None]
    assert result.left_unmatched == (2,)
    assert result.right_unmatched == (2,)
    assert result.unjudged_pairs == 0
    assert result.failed == ()
    assert len(result.p_match) == 9
    assert result.p_match[(0, 1)] == 0.9
    assert result.p_match[(0, 0)] == 0.1
    assert result.items == ["cat:L", "dog:L", "eel:L"]
    assert result.right_items == ["dog:R", "cat:R", "owl:R"]
    assert backend.calls == 3
    assert [len(questions) for questions in backend.received] == [4, 4, 1]
    assert result.run.judgments == 9
    assert result.model == "m"


def test_a_pair_question_keeps_the_left_and_right_roles():
    backend = PairBackend(same_species)

    match(["zebra:L"], ["ant:R"], QUESTION, backend=backend)

    [questions] = backend.received
    [q] = questions.values()
    assert q.instructions == {"question": "do these two records describe the same animal?", "left": "zebra:L", "right": "ant:R"}


def test_a_swapped_pair_is_a_different_judgment():
    backend = PairBackend(table_judge({("a", "b"): 0.9}))

    result = match(["a", "b"], ["b", "a"], QUESTION, backend=backend)

    assert [len(questions) for questions in backend.received] == [4]
    assert result.p_match == {(0, 0): 0.9, (0, 1): 0.1, (1, 0): 0.1, (1, 1): 0.1}
    assert result.pairs == ((0, 0),)


def test_optimal_assignment_gives_up_the_strongest_pair_to_match_both_sides():
    backend = PairBackend(table_judge(CONFLICT))

    result = match(["L0", "L1"], ["R0", "R1"], QUESTION, backend=backend)

    assert result.pairs == ((0, 1), (1, 0))
    assert result.left_unmatched == ()
    assert result.right_unmatched == ()


def test_greedy_assignment_takes_the_strongest_pair_first_and_strands_the_other_left_item():
    backend = PairBackend(table_judge(CONFLICT))

    result = match(["L0", "L1"], ["R0", "R1"], QUESTION, backend=backend, assignment="greedy")

    assert result.pairs == ((0, 0),)
    assert result.left_unmatched == (1,)
    assert result.right_unmatched == (1,)


def test_many_to_one_gives_every_left_item_its_best_right_item():
    backend = PairBackend(table_judge(CONFLICT))

    result = match(["L0", "L1"], ["R0", "R1"], QUESTION, backend=backend, one_to_one=False)

    assert result.pairs == ((0, 0), (1, 0))
    assert result.matched_items == [("L0", "R0"), ("L1", "R0")]
    assert result.left_unmatched == ()
    assert result.right_unmatched == (1,)


def test_many_to_one_breaks_a_tie_by_the_lower_right_position():
    backend = PairBackend(lambda left, right: 0.7)

    result = match(["a"], ["x", "y", "z"], QUESTION, backend=backend, one_to_one=False)

    assert result.pairs == ((0, 0),)


def test_a_pair_exactly_at_match_above_is_an_edge_in_every_mode():
    backend = PairBackend(lambda left, right: 0.6)

    assert match(["a"], ["b"], QUESTION, backend=backend, match_above=0.6).pairs == ((0, 0),)
    assert match(["a"], ["b"], QUESTION, backend=backend, match_above=0.6, assignment="greedy").pairs == ((0, 0),)
    assert match(["a"], ["b"], QUESTION, backend=backend, match_above=0.6, one_to_one=False).pairs == ((0, 0),)


def test_match_above_sets_the_edge_threshold():
    backend = PairBackend(lambda left, right: 0.6)

    result = match(["a"], ["b"], QUESTION, backend=backend, match_above=0.7)

    assert result.pairs == ()
    assert result.left_unmatched == (0,)
    assert result.right_unmatched == (0,)
    assert result.p_match == {(0, 0): 0.6}


def test_unmatched_items_are_reported_on_both_sides():
    backend = PairBackend(same_species)

    result = match(["cat:L", "eel:L", "dog:L"], ["owl:R", "dog:R", "ant:R"], QUESTION, backend=backend)

    assert result.pairs == ((2, 1),)
    assert result.left_unmatched == (0, 1)
    assert result.right_unmatched == (0, 2)


def test_a_blocker_limits_judgments_to_each_left_items_listed_right_items():
    backend = PairBackend(same_species)
    seen = []

    def blocker(left, right, k):
        seen.append((list(left), list(right), k))
        return [[1], [0], [2]]

    result = Match(QUESTION, blocker=blocker, neighbours=1).run(["cat:L", "dog:L", "eel:L"], ["dog:R", "cat:R", "owl:R"], backend)

    assert seen == [(["cat:L", "dog:L", "eel:L"], ["dog:R", "cat:R", "owl:R"], 1)]
    assert result.pairs == ((0, 1), (1, 0))
    assert result.p_match == {(0, 1): 0.9, (1, 0): 0.9, (2, 2): 0.1}
    assert result.unjudged_pairs == 6
    assert result.failed == ()
    assert backend.calls == 1
    assert [len(questions) for questions in backend.received] == [3]


def test_run_steps_with_neighbours_asks_each_listed_pair_once_in_one_round():
    rounds = []

    def send(round_):
        rounds.append(round_)
        answers = {
            ask.key: NoulA(noul=same_species(ask.question.instructions["left"], ask.question.instructions["right"]))
            for ask in round_.asks
        }
        return RoundResult(answers=answers, failed=(), usage=Usage(), model="m")

    # Left 0 lists right 0 twice; left 1 lists nothing, so it is unmatched but not failed.
    steps = Match(QUESTION).run_steps(["cat:L", "dog:L"], ["cat:R", "dog:R"], neighbours=[[0, 0, 1], []])
    result = drive_with(steps, send)

    assert len(rounds) == 1
    assert [(a.question.instructions["left"], a.question.instructions["right"]) for a in rounds[0].asks] == [
        ("cat:L", "cat:R"),
        ("cat:L", "dog:R"),
    ]
    assert result.pairs == ((0, 0),)
    assert result.left_unmatched == (1,)
    assert result.right_unmatched == (1,)
    assert result.unjudged_pairs == 2
    assert result.failed == ()


def test_neighbour_lists_must_cover_every_left_position_and_stay_in_range():
    with pytest.raises(ValueError, match="neighbours has 1 entries for 2 left items"):
        next(Match(QUESTION).run_steps(["a", "b"], ["x"], neighbours=[[0]]))
    with pytest.raises(ValueError, match="neighbour 3 of left position 0 is out of range for 1 right items"):
        next(Match(QUESTION).run_steps(["a"], ["x"], neighbours=[[3]]))


def test_a_failed_pair_judgment_never_creates_a_match_and_counts_as_unjudged():
    # cat:L's true partner fails; dog:L's only pairs both fail, so it is failed; eel:L is answered and unmatched.
    omit = [("cat:L", "cat:R"), ("dog:L", "cat:R"), ("dog:L", "dog:R")]
    backend = PairBackend(same_species, omit=omit)

    result = match(["cat:L", "dog:L", "eel:L"], ["cat:R", "dog:R"], QUESTION, backend=backend)

    assert result.pairs == ()
    assert result.p_match == {(0, 1): 0.1, (2, 0): 0.1, (2, 1): 0.1}
    assert result.unjudged_pairs == 3
    assert result.failed == (1,)
    assert result.left_unmatched == (0, 1, 2)
    assert result.right_unmatched == (0, 1)


def test_more_left_items_than_right_items():
    backend = PairBackend(same_species)

    result = match(["cat:L", "dog:L", "eel:L", "owl:L"], ["owl:R", "cat:R"], QUESTION, backend=backend)

    assert result.pairs == ((0, 1), (3, 0))
    assert result.left_unmatched == (1, 2)
    assert result.right_unmatched == ()
    assert result.unjudged_pairs == 0


def test_more_right_items_than_left_items():
    backend = PairBackend(same_species)

    result = match(["owl:L", "cat:L"], ["cat:R", "dog:R", "eel:R", "owl:R"], QUESTION, backend=backend)

    assert result.pairs == ((0, 3), (1, 0))
    assert result.left_unmatched == ()
    assert result.right_unmatched == (1, 2)


def test_duplicate_left_items_share_one_judgment_and_one_to_one_matches_only_one_of_them():
    backend = PairBackend(same_species)

    result = match(["cat:L", "cat:L"], ["cat:R"], QUESTION, backend=backend)

    assert [len(questions) for questions in backend.received] == [1]
    assert result.p_match == {(0, 0): 0.9, (1, 0): 0.9}
    assert result.pairs == ((0, 0),)
    assert result.left_unmatched == (1,)
    assert match(["cat:L", "cat:L"], ["cat:R"], QUESTION, backend=backend, one_to_one=False).pairs == ((0, 0), (1, 0))


def test_duplicate_right_items_share_one_judgment():
    backend = PairBackend(same_species)

    result = match(["cat:L"], ["cat:R", "cat:R"], QUESTION, backend=backend)

    assert [len(questions) for questions in backend.received] == [1]
    assert result.p_match == {(0, 0): 0.9, (0, 1): 0.9}
    assert result.pairs == ((0, 0),)
    assert result.right_unmatched == (1,)


def test_an_empty_side_sends_nothing():
    backend = PairBackend(same_species)

    result = match(["cat:L", "dog:L"], [], QUESTION, backend=backend)

    assert backend.calls == 0
    assert result.pairs == ()
    assert result.left_unmatched == (0, 1)
    assert result.right_unmatched == ()
    assert result.unjudged_pairs == 0
    assert result.failed == ()
    assert result.model is None


def test_pack_size_one_sends_one_request_per_pair():
    backend = PairBackend(same_species)

    match(["cat:L", "dog:L"], ["cat:R", "dog:R"], QUESTION, backend=backend, pack_size=1)

    assert [len(questions) for questions in backend.received] == [1, 1, 1, 1]


def weight_of(pairs, p_match, match_above):
    return sum(p_match[pair] - match_above for pair in pairs)


def brute_force_best_weight(n_left, n_right, p_match, match_above):
    """The heaviest one-to-one matching by trying every injective assignment of the smaller side into the larger one."""
    edge = {pair: p - match_above for pair, p in p_match.items() if p >= match_above}
    best = 0.0
    if n_left <= n_right:
        for chosen in itertools.permutations(range(n_right), n_left):
            best = max(best, sum(edge.get((i, j), 0.0) for i, j in enumerate(chosen)))
    else:
        for chosen in itertools.permutations(range(n_left), n_right):
            best = max(best, sum(edge.get((i, j), 0.0) for j, i in enumerate(chosen)))
    return best


def test_optimal_assignment_reaches_the_brute_force_optimum_on_random_small_instances():
    for seed in range(300):
        rng = random.Random(seed)
        n_left, n_right = rng.randint(1, 5), rng.randint(1, 5)
        p_match = {(i, j): rng.random() for i in range(n_left) for j in range(n_right) if rng.random() < 0.7}

        pairs = assign(p_match, 0.4)

        assert len({i for i, _ in pairs}) == len(pairs)
        assert len({j for _, j in pairs}) == len(pairs)
        assert all(p_match[pair] >= 0.4 for pair in pairs)
        assert weight_of(pairs, p_match, 0.4) == pytest.approx(brute_force_best_weight(n_left, n_right, p_match, 0.4))


def test_optimal_assignment_on_300_by_300_items_with_sparse_edges_is_fast_and_beats_greedy():
    # Five random edges per left item, all above the threshold: one connected group of 1,500 edges.
    rng = random.Random(7)
    p_match = {(i, j): rng.uniform(0.5, 1.0) for i in range(300) for j in rng.sample(range(300), 5)}

    started = time.perf_counter()
    pairs = assign(p_match, 0.5)
    elapsed = time.perf_counter() - started

    greedy = assign(p_match, 0.5, assignment="greedy")
    assert elapsed < 10.0
    assert len({i for i, _ in pairs}) == len(pairs)
    assert len({j for _, j in pairs}) == len(pairs)
    assert weight_of(pairs, p_match, 0.5) > weight_of(greedy, p_match, 0.5)


def test_assign_without_edges_matches_nothing():
    assert assign({}, 0.5) == []
    assert assign({(0, 0): 0.2}, 0.5) == []


def test_an_unknown_assignment_is_rejected_even_when_many_to_one_would_ignore_it():
    with pytest.raises(ValueError, match="assignment must be one of"):
        Match(QUESTION, assignment="auction")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="assignment must be one of"):
        Match(QUESTION, one_to_one=False, assignment="auction")  # type: ignore[arg-type]


def test_a_blocker_without_neighbours_is_rejected_when_run():
    with pytest.raises(ValueError, match="neighbours"):
        Match(QUESTION, blocker=lambda left, right, k: [[] for _ in left]).run(["a"], ["b"], PairBackend(same_species))


def test_a_non_noul_question_is_rejected():
    with pytest.raises(TypeError, match="Noul question"):
        Match(choice("which?", {"a": None}))
