"""Search.fit: choosing the beam from a slice, by agreement with the widest beam."""

import pytest

from jephos.algorithm import RoundResult, Usage, drive_with
from jephos.backend.base import AskResult, Limits
from jephos.plan import Plan, PlanMismatchError
from jephos.primitives.search import Search, search
from jephos.schema import ChoiceA, choice

QUESTION = choice("which component owns this issue?", {})

WIDE = {"root": ["a", "b", "c"], "a": ["a1", "a2"], "b": ["b1", "b2"], "c": ["c1", "c2"]}
NARROW = {"root": ["a", "b"], "a": ["a1", "a2"], "b": ["b1", "b2"]}

# item kind -> option descriptions shown -> probability per option
CHOOSER = {
    # the first pick is misleading: the best leaf is under the second child
    "early": {
        ("a", "b", "c"): [0.40, 0.35, 0.25],
        ("a1", "a2"): [0.5, 0.5],
        ("b1", "b2"): [0.99, 0.01],
        ("c1", "c2"): [0.5, 0.5],
    },
    # the best leaf is under the third child, which only the widest beam keeps
    "deep": {
        ("a", "b", "c"): [0.34, 0.33, 0.33],
        ("a1", "a2"): [0.5, 0.5],
        ("b1", "b2"): [0.5, 0.5],
        ("c1", "c2"): [0.99, 0.01],
    },
    "easy": {
        ("a", "b", "c"): [0.90, 0.05, 0.05],
        ("a", "b"): [0.90, 0.10],
        ("a1", "a2"): [0.9, 0.1],
        ("b1", "b2"): [0.5, 0.5],
        ("c1", "c2"): [0.5, 0.5],
    },
}


class DictTree:
    def __init__(self, children):
        self._children = children

    def root(self):
        return "root"

    def children(self, node):
        return self._children.get(node, [])

    def describe(self, node):
        return node

    def is_leaf(self, node):
        return node not in self._children


def answer(question):
    kind = question.instructions["item"].split("-")[0]
    probs = CHOOSER[kind][tuple(question.criteria.values())]
    names = list(question.criteria)
    best = max(range(len(names)), key=lambda n: probs[n])
    return ChoiceA(choice=names[best], confidence=probs[best], probabilities=dict(zip(names, probs, strict=True)))


class ChooserBackend:
    """Answers each Choice from `CHOOSER` by the item's kind; ten input tokens per question."""

    def __init__(self, *, model="m-1"):
        self.limits = Limits(max_in_flight=4)
        self.model = model
        self.calls = 0

    async def ask(self, state, questions):
        self.calls += 1
        answers = {name: answer(q) for name, q in questions.items()}
        return AskResult(answers=answers, model=self.model, request_id="r", input_tokens=10 * len(questions), output_tokens=0)


def sample(**counts):
    return [f"{kind}-{i}" for kind, count in counts.items() for i in range(count)]


def test_fit_picks_beam_two_when_beam_one_disagrees_with_the_widest_beam_and_beam_two_agrees():
    fitted = Search(DictTree(WIDE), QUESTION).fit(sample(early=10, easy=20), ChooserBackend())

    plan = fitted.plan
    assert plan.knobs == {"beam": 2}
    assert fitted.beam == 2
    assert plan.primitive == "search"
    assert plan.metric == "agreement_with_widest_beam"
    assert plan.quality_kept == 1.0
    assert plan.quality_lower == 1.0
    assert plan.cost_ratio == 900 / 1200
    assert plan.model == "m-1"
    assert plan.shortlist_id is None
    assert plan.sample_size == 30
    assert [c.knobs for c in plan.candidates] == [{"beam": 1}, {"beam": 2}, {"beam": 3}]
    assert plan.candidates[0].quality_kept == 20 / 30
    assert plan.candidates[0].quality_lower < 0.97
    assert plan.candidates[0].cost_ratio == 600 / 1200
    assert plan.candidates[2].note == "reference: the widest beam"


def test_fit_keeps_the_reference_beam_when_no_narrower_beam_agrees():
    fitted = Search(DictTree(WIDE), QUESTION).fit(sample(deep=10, easy=20), ChooserBackend())

    plan = fitted.plan
    assert plan.knobs == {"beam": 3}
    assert fitted.beam == 3
    assert (plan.quality_kept, plan.quality_lower, plan.cost_ratio) == (1.0, 1.0, 1.0)
    assert [c.quality_kept for c in plan.candidates] == [20 / 30, 20 / 30, 1.0]


def test_the_reference_beam_is_capped_at_the_most_children_any_node_has():
    fitted = Search(DictTree(NARROW), QUESTION).fit(sample(easy=10), ChooserBackend())

    assert [c.knobs for c in fitted.plan.candidates] == [{"beam": 1}, {"beam": 2}]
    assert fitted.plan.knobs == {"beam": 1}


def test_every_round_the_fit_sends_is_fresh_and_the_run_rounds_are_not():
    sent = []

    def send(round_):
        sent.append((len(round_.asks), round_.fresh))
        answers = {ask.key: answer(ask.question) for ask in round_.asks}
        return RoundResult(answers=answers, failed=(), usage=Usage(input_tokens=10 * len(round_.asks)), model="m-1")

    fitted = drive_with(Search(DictTree(WIDE), QUESTION).fit_steps(sample(early=2, easy=2)), send)
    drive_with(fitted.run_steps(sample(early=2, easy=2)), send)

    assert sent == [(4, True), (4, True), (4, True), (4, True), (8, True), (12, True), (4, False), (8, False)]


def test_the_same_seed_gives_the_same_plan():
    search_ = Search(DictTree(WIDE), QUESTION)

    first = search_.fit(sample(early=3, easy=20), ChooserBackend(), seed=5)
    second = search_.fit(sample(early=3, easy=20), ChooserBackend(), seed=5)

    assert first.plan == second.plan


def test_fit_does_not_change_the_search_it_was_called_on():
    search_ = Search(DictTree(WIDE), QUESTION)

    fitted = search_.fit(sample(early=10, easy=20), ChooserBackend())

    assert search_.plan is None
    assert search_.beam == 1
    assert fitted.beam == 2


def test_a_plan_survives_save_and_load(tmp_path):
    fitted = Search(DictTree(WIDE), QUESTION).fit(sample(early=10, easy=20), ChooserBackend())
    path = tmp_path / "search.plan.json"

    fitted.plan.save(path)
    loaded = Plan.load(path)

    assert loaded == fitted.plan
    assert Search(DictTree(WIDE), QUESTION, plan=loaded).beam == 2


def test_a_plan_fitted_on_another_model_is_refused_after_the_first_level():
    fitted = Search(DictTree(WIDE), QUESTION).fit(sample(early=10, easy=20), ChooserBackend(model="m-1"))
    backend = ChooserBackend(model="m-2")

    with pytest.raises(PlanMismatchError, match="m-1"):
        fitted.run(sample(early=2), backend)

    assert backend.calls == 1


def test_fit_needs_two_items_the_reference_can_place():
    with pytest.raises(ValueError, match="enough of the sample"):
        Search(DictTree(WIDE), QUESTION).fit(sample(easy=1), ChooserBackend())


def test_plan_auto_fits_on_the_first_items_then_runs_them_all():
    items = sample(early=10, easy=20) + sample(early=5)

    result = search(items, DictTree(WIDE), QUESTION, backend=ChooserBackend(), plan="auto", fit_on=30)

    assert result.plan.knobs == {"beam": 2}
    assert result.plan.sample_size == 30
    assert result.leaves == ["b1"] * 10 + ["a1"] * 20 + ["b1"] * 5
