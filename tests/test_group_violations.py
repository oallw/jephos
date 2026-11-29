"""group's violation count: exact while its work fits the budget, a seeded sampled estimate above it."""

import importlib
import itertools
import json
import random

import pytest
from click.testing import CliRunner

from jephos.backend.base import AskResult, Limits
from jephos.cli.main import cli
from jephos.primitives.group import (
    EXACT_VIOLATION_WORK,
    Group,
    ViolationCount,
    count_violations,
    estimate_violations,
    violation_work,
)
from jephos.schema import NoulA, noul

group_module = importlib.import_module("jephos.primitives.group")


def _graph(n, seed, judged_share):
    """P(same) for a random subset of pairs: mostly agreeing with hidden classes, a tenth of them random."""
    rng = random.Random(seed)
    classes = [rng.randrange(max(1, n // 5)) for _ in range(n)]
    p_same = {}
    for i, j in itertools.combinations(range(n), 2):
        if rng.random() < judged_share:
            p_same[(i, j)] = (0.9 if classes[i] == classes[j] else 0.1) if rng.random() > 0.1 else rng.random()
    return p_same


def _brute_force(n, p_same, same_above):
    count = 0
    for i, j, k in itertools.combinations(range(n), 3):
        if (i, j) in p_same and (i, k) in p_same and (j, k) in p_same:
            edges = (p_same[(i, j)] >= same_above) + (p_same[(i, k)] >= same_above) + (p_same[(j, k)] >= same_above)
            count += edges == 2
    return count


@pytest.mark.parametrize("seed", range(8))
@pytest.mark.parametrize("judged_share", [0.3, 0.7, 1.0])
def test_the_exact_count_matches_enumerating_every_triple(seed, judged_share):
    p_same = _graph(25, seed, judged_share)

    assert count_violations(25, p_same, 0.5) == _brute_force(25, p_same, 0.5)
    assert estimate_violations(25, p_same, 0.5) == ViolationCount(_brute_force(25, p_same, 0.5), False, None)


def test_the_work_is_the_sum_over_judged_pairs_of_the_smaller_degree():
    # Degrees: 0 -> 3, 1 -> 2, 2 -> 2, 3 -> 1.
    p_same = {(0, 1): 0.9, (0, 2): 0.9, (1, 2): 0.1, (0, 3): 0.9}

    assert violation_work(4, p_same) == 2 + 2 + 2 + 1


def test_the_default_budget_counts_every_pair_of_300_items_exactly():
    assert EXACT_VIOLATION_WORK == 20_000_000
    p_same = {(i, j): 0.9 for i in range(300) for j in range(i + 1, 300)}

    assert violation_work(300, p_same) == 13_410_150
    assert estimate_violations(300, p_same, 0.5) == ViolationCount(0, False, None)


def test_a_budget_at_the_exact_work_still_counts_exactly_and_one_below_estimates():
    p_same = _graph(40, 0, 1.0)
    work = violation_work(40, p_same)

    assert estimate_violations(40, p_same, 0.5, work).estimated is False
    assert estimate_violations(40, p_same, 0.5, work - 1).estimated is True


def test_the_estimate_lands_near_the_exact_count_on_a_medium_graph():
    p_same = _graph(200, 1, 0.8)
    exact = count_violations(200, p_same, 0.5)

    found = estimate_violations(200, p_same, 0.5, violation_work(200, p_same) // 10)

    assert exact == 8_026
    assert found == ViolationCount(8_261, True, pytest.approx(492.3, abs=0.1))
    # Over 300 random graphs at a tenth of the exact work, (estimate - exact) / stderr had mean -0.03 and standard
    # deviation 1.00, so four standard errors is a wide bound; the estimate here is fixed by its seed and cannot flake.
    assert abs(found.count - exact) <= 4 * found.stderr
    assert abs(found.count - exact) / exact < 0.05


def test_the_estimate_is_the_same_on_every_call():
    p_same = _graph(120, 2, 1.0)
    budget = violation_work(120, p_same) // 20

    assert estimate_violations(120, p_same, 0.5, budget) == estimate_violations(120, p_same, 0.5, budget)


def test_a_negative_budget_is_refused():
    with pytest.raises(ValueError, match="work_budget must be at least 0"):
        estimate_violations(3, {(0, 1): 0.9}, 0.5, -1)


def test_no_judged_pairs_count_zero_violations_exactly():
    assert estimate_violations(5, {}, 0.5, 0) == ViolationCount(0, False, None)


class TableBackend:
    """P(same) is 0.9 for the pairs in `same` and 0.1 for every other pair."""

    def __init__(self, same):
        self.same = {frozenset(pair) for pair in same}
        self.limits = Limits(max_in_flight=4)

    async def ask(self, state, questions):
        answers = {
            name: NoulA(noul=0.9 if frozenset((q.instructions["a"], q.instructions["b"])) in self.same else 0.1)
            for name, q in questions.items()
        }
        return AskResult(answers=answers, model="m", request_id="r", input_tokens=1, output_tokens=0)


ITEMS = ["a", "b", "c", "d", "e", "f"]
# a ~ b, b ~ c, c ~ d: the triples (a, b, c) and (b, c, d) each have exactly two "same" pairs.
CHAIN = [("a", "b"), ("b", "c"), ("c", "d")]


def test_group_results_are_exact_by_default():
    result = Group(noul("same?")).run(ITEMS, TableBackend(CHAIN))

    assert result.violations == 2
    assert result.violations_estimated is False
    assert result.violations_stderr is None


def test_a_group_budget_override_forces_the_estimate():
    result = Group(noul("same?"), violations_work_budget=0).run(ITEMS, TableBackend(CHAIN))

    # Fifteen pairs, every one judged; a zero budget samples the minimum of two.
    assert result.violations_estimated is True
    assert result.violations == 2
    assert result.violations_stderr == pytest.approx(2.33, abs=0.01)


CLI_ITEMS = "a\nb\nc\nd\ne\nf\n"


@pytest.fixture
def chain_backend(monkeypatch):
    monkeypatch.setattr("jephos.cli.main._build_backend", lambda opts: TableBackend(CHAIN))


def _cli(args):
    return CliRunner().invoke(cli, ["group", "same?", *args], input=CLI_ITEMS)


def test_the_cli_prints_an_exact_count_plainly(chain_backend):
    result = _cli(["--format", "text"])

    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines()[-1] == "violations=2, unjudged_pairs=0"


def test_the_cli_marks_an_estimate_in_every_format(chain_backend, monkeypatch):
    monkeypatch.setattr(group_module, "EXACT_VIOLATION_WORK", 4)

    text = _cli(["--format", "text"])
    tsv = _cli(["--format", "tsv"])
    ndjson = _cli([])

    assert text.stdout.splitlines()[-1] == "violations=~2 (estimate, standard error 2), unjudged_pairs=0"
    assert tsv.stdout.splitlines()[-1] == "~2\t0"
    assert json.loads(ndjson.stdout.splitlines()[-1]) == {
        "unjudged_pairs": 0,
        "violations": 2,
        "violations_estimated": True,
        "violations_stderr": 2.3,
    }
