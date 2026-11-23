"""search: every item descends a tree in lockstep, one round per level, keeping its best `beam` paths."""

import pytest

from jephos.algorithm import RoundResult, Usage, drive_with
from jephos.backend.base import AskResult, Limits
from jephos.orchestration import runner
from jephos.primitives.search import Search, search
from jephos.schema import ChoiceA, choice, noul


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BASE_DELAY", 0.0)


QUESTION = choice("which category does this belong to?", {})

TAXONOMY = {"root": ["animals", "plants"], "animals": ["cat", "dog"], "plants": ["oak", "fern"]}

# item -> (option descriptions, in order) -> probability per option
PROBABILITIES = {
    "purring pet": {
        ("animals", "plants"): [0.4, 0.6],
        ("cat", "dog"): [0.95, 0.05],
        ("oak", "fern"): [0.5, 0.5],
    },
    "acorn tree": {
        ("animals", "plants"): [0.1, 0.9],
        ("cat", "dog"): [0.5, 0.5],
        ("oak", "fern"): [0.8, 0.2],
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


def answer(question, probabilities):
    descriptions = tuple(question.criteria.values())
    probs = probabilities[question.instructions["item"]][descriptions]
    names = list(question.criteria)
    best = max(range(len(names)), key=lambda n: probs[n])
    return ChoiceA(choice=names[best], confidence=probs[best], probabilities=dict(zip(names, probs, strict=True)))


class TreeBackend:
    """Answers each Choice from a probability table; a question in `omit` (item, descriptions) gets no answer."""

    def __init__(self, probabilities=PROBABILITIES, omit=()):
        self._probabilities = probabilities
        self._omit = set(omit)
        self.limits = Limits(max_in_flight=4)
        self.calls = 0
        self.received = []

    async def ask(self, state, questions):
        self.calls += 1
        self.received.append(questions)
        answers = {
            name: answer(q, self._probabilities)
            for name, q in questions.items()
            if (q.instructions["item"], tuple(q.criteria.values())) not in self._omit
        }
        return AskResult(answers=answers, model="m", request_id="r", input_tokens=1, output_tokens=0)


def test_beam_one_follows_the_first_pick_even_when_it_is_wrong():
    backend = TreeBackend()

    result = search(["purring pet", "acorn tree"], DictTree(TAXONOMY), QUESTION, backend=backend, beam=1)

    assert result.leaves == ["oak", "oak"]
    assert result.paths == [["root", "plants", "oak"], ["root", "plants", "oak"]]
    assert result.level_confidences == [[0.6, 0.5], [0.9, 0.8]]
    assert result.failed == ()
    assert result.assignments == [("purring pet", "oak"), ("acorn tree", "oak")]
    assert backend.calls == 2
    assert [len(questions) for questions in backend.received] == [2, 2]


def test_beam_two_recovers_from_a_wrong_first_pick():
    backend = TreeBackend()

    result = search(["purring pet", "acorn tree"], DictTree(TAXONOMY), QUESTION, backend=backend, beam=2)

    assert result.leaves == ["cat", "oak"]
    assert result.paths == [["root", "animals", "cat"], ["root", "plants", "oak"]]
    assert result.level_confidences == [[0.4, 0.95], [0.9, 0.8]]
    assert backend.calls == 2
    assert [len(questions) for questions in backend.received] == [2, 4]


def test_a_level_question_carries_the_item_and_describes_the_children():
    backend = TreeBackend()

    search(["acorn tree"], DictTree(TAXONOMY), QUESTION, backend=backend)

    [first] = backend.received[0].values()
    assert first.instructions == {"question": "which category does this belong to?", "item": "acorn tree"}
    assert dict(first.criteria) == {"c0": "animals", "c1": "plants"}
    [second] = backend.received[1].values()
    assert dict(second.criteria) == {"c0": "oak", "c1": "fern"}


def test_items_descend_in_lockstep_one_round_per_level_and_identical_items_share_questions():
    rounds = []

    def send(round_):
        rounds.append(round_)
        answers = {ask.key: answer(ask.question, PROBABILITIES) for ask in round_.asks}
        return RoundResult(answers=answers, failed=(), usage=Usage(), model="m")

    steps = Search(DictTree(TAXONOMY), QUESTION, beam=1).run_steps(["purring pet", "acorn tree", "purring pet"])
    result = drive_with(steps, send)

    assert [len(r.asks) for r in rounds] == [2, 2]
    assert result.leaves == ["oak", "oak", "oak"]


def test_a_failure_at_the_root_fails_only_that_item():
    backend = TreeBackend(omit=[("acorn tree", ("animals", "plants"))])

    result = search(["purring pet", "acorn tree"], DictTree(TAXONOMY), QUESTION, backend=backend)

    assert result.failed == (1,)
    assert result.leaves == ["oak", None]
    assert result.paths == [["root", "plants", "oak"], None]
    assert result.level_confidences == [[0.6, 0.5], None]
    assert [len(questions) for questions in backend.received] == [2, 1]


def test_a_failure_below_the_root_drops_only_that_path():
    backend = TreeBackend(omit=[("purring pet", ("cat", "dog"))])

    result = search(["purring pet"], DictTree(TAXONOMY), QUESTION, backend=backend, beam=2)

    assert result.leaves == ["oak"]
    assert result.level_confidences == [[0.6, 0.5]]
    assert result.failed == ()


def test_a_leaf_reached_early_is_carried_while_other_paths_descend():
    tree = DictTree({"root": ["misc", "animals"], "animals": ["cat", "dog"]})
    probabilities = {"odd thing": {("misc", "animals"): [0.7, 0.3], ("cat", "dog"): [0.9, 0.1]}}
    backend = TreeBackend(probabilities)

    result = search(["odd thing"], tree, QUESTION, backend=backend, beam=2)

    assert result.leaves == ["misc"]
    assert result.paths == [["root", "misc"]]
    assert result.level_confidences == [[0.7]]
    assert [len(questions) for questions in backend.received] == [1, 1]
    [second] = backend.received[1].values()
    assert dict(second.criteria) == {"c0": "cat", "c1": "dog"}


def test_a_root_that_is_a_leaf_sends_nothing():
    backend = TreeBackend()

    result = search(["anything"], DictTree({}), QUESTION, backend=backend)

    assert backend.calls == 0
    assert result.leaves == ["root"]
    assert result.paths == [["root"]]
    assert result.level_confidences == [[]]


def test_a_node_with_more_children_than_one_choice_holds_is_rejected():
    backend = TreeBackend()
    backend.limits = Limits(max_in_flight=4, max_options=1)

    with pytest.raises(ValueError, match="at most 1"):
        search(["acorn tree"], DictTree(TAXONOMY), QUESTION, backend=backend)


def test_question_must_be_a_choice_with_empty_criteria():
    with pytest.raises(TypeError, match="Choice question"):
        Search(DictTree(TAXONOMY), noul("is it?"))
    with pytest.raises(ValueError, match="empty criteria"):
        Search(DictTree(TAXONOMY), choice("which?", {"x": None}))


def test_fitting_is_not_implemented():
    backend = TreeBackend()

    with pytest.raises(NotImplementedError, match="not implemented"):
        Search(DictTree(TAXONOMY), QUESTION).fit(["acorn tree"], backend)
    with pytest.raises(NotImplementedError, match="not implemented"):
        Search(DictTree(TAXONOMY), QUESTION).fit_steps(["acorn tree"])
    with pytest.raises(NotImplementedError, match="not implemented"):
        search(["acorn tree"], DictTree(TAXONOMY), QUESTION, backend=backend, plan="auto")
