"""`resume=True` on the one-liners that take a `journal_path`."""

import pytest

from jephos.backend.base import AskResult, Limits
from jephos.primitives.filter import filter
from jephos.primitives.label import label
from jephos.primitives.minimize import LineChunker, minimize
from jephos.primitives.rank import rank
from jephos.primitives.search import search
from jephos.schema import ChoiceA, ChoiceQ, NoulA, NoulQ, choice, noul


class NeedleBackend:
    """P(yes) 0.95 for a text containing 'ERROR', 0.05 otherwise; a Choice picks its first option. Each request's
    questions are kept in `asked`."""

    limits = Limits(max_in_flight=4)

    def __init__(self):
        self.asked = []

    async def ask(self, state, questions):
        self.asked.append(questions)
        answers = {}
        for name, q in questions.items():
            if isinstance(q, ChoiceQ):
                first = next(iter(q.criteria))
                answers[name] = ChoiceA(choice=first, confidence=1.0, probabilities={o: float(o == first) for o in q.criteria})
            else:
                assert isinstance(q, NoulQ)
                text = q.instructions["item"] if isinstance(q.instructions, dict) else q.instructions
                answers[name] = NoulA(noul=0.95 if "ERROR" in text else 0.05)
        return AskResult(answers=answers, model="m-1", request_id="r", input_tokens=10, output_tokens=0)


class Tree:
    def root(self):
        return "root"

    def children(self, node):
        return ["a", "b"] if node == "root" else []

    def describe(self, node):
        return node


@pytest.mark.parametrize(
    "call",
    [
        lambda b: filter(["x"], noul("is it?"), backend=b, resume=True),
        lambda b: label(["x"], choice("which?", {"a": None, "b": None}), backend=b, resume=True),
        lambda b: rank(["x", "y"], choice("best?", {}), backend=b, resume=True),
        lambda b: search(["x"], Tree(), choice("where?", {}), backend=b, resume=True),
        lambda b: minimize("x\ny", noul("still?"), LineChunker(), backend=b, resume=True),
    ],
    ids=["filter", "label", "rank", "search", "minimize"],
)
def test_resume_without_a_journal_path_is_refused(call):
    backend = NeedleBackend()
    with pytest.raises(ValueError, match="resume=True needs a journal_path to resume from"):
        call(backend)
    assert backend.asked == []


def test_filter_resumed_from_its_journal_sends_no_request(tmp_path):
    journal = tmp_path / "j.jsonl"
    items = ["ok", "ERROR here", "fine"]
    first = filter(items, noul("is it broken?"), backend=NeedleBackend(), journal_path=journal)

    backend = NeedleBackend()
    again = filter(items, noul("is it broken?"), backend=backend, journal_path=journal, resume=True)

    assert backend.asked == []
    assert again.kept == first.kept == (1,)
    assert again.run.cached == 3


def test_minimize_writes_a_journal_and_a_resumed_run_asks_only_the_fresh_confirmation(tmp_path):
    journal = tmp_path / "j.jsonl"
    log = "start\nconnecting\nERROR: disk full\nretrying\ndone"
    first = minimize(log, noul("still failing?"), LineChunker(), backend=NeedleBackend(), journal_path=journal)

    backend = NeedleBackend()
    again = minimize(log, noul("still failing?"), LineChunker(), backend=backend, journal_path=journal, resume=True)

    assert again.minimal == first.minimal == "ERROR: disk full"
    assert [len(request) for request in backend.asked] == [1]
    assert again.confirmed is True
