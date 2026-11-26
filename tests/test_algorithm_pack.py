"""`pack`/`unpack`: the requests BackendExecutor sends, for a caller who sends them through their own request layer."""

import anyio
import pytest

from jephos import Request, pack, unpack
from jephos.algorithm import BackendExecutor, Round, RoundResult, Usage, drive, drive_with_async
from jephos.backend.base import AskResult
from jephos.orchestration.runner import Ask
from jephos.schema import Limits, NoulA, NoulQ


class Echo:
    """Answers each question with its instruction length / 10, leaves out questions in `missing`, raises on a request
    containing `poison`, and records every request's question texts by wire name."""

    def __init__(self, *, missing=(), poison=None):
        self.limits = Limits(max_in_flight=1)
        self.missing = set(missing)
        self.poison = poison
        self.requests: list[dict[str, str]] = []

    async def ask(self, state, questions):
        self.requests.append({n: str(q.instructions) for n, q in questions.items()})
        if self.poison is not None and any(str(q.instructions) == self.poison for q in questions.values()):
            raise ValueError("bad content")
        answers = {
            n: NoulA(noul=len(str(q.instructions)) / 10) for n, q in questions.items() if q.instructions not in self.missing
        }
        return AskResult(answers=answers, model="m-1", request_id="r", input_tokens=10, output_tokens=1)


def asks(*names, together=None):
    return [Ask(key=n, question=NoulQ(instructions=n), together=together) for n in names]


def keys(requests):
    return [[ask.key for ask in request.asks] for request in requests]


def test_pack_fills_requests_in_round_order_up_to_pack_size_with_wire_names():
    requests = pack(Round(asks("a", "b", "c", "d", "e"), state="shared", pack_size=2))

    assert requests == [
        Request(state="shared", questions={"i0": NoulQ("a"), "i1": NoulQ("b")}, asks=tuple(asks("a", "b"))),
        Request(state="shared", questions={"i0": NoulQ("c"), "i1": NoulQ("d")}, asks=tuple(asks("c", "d"))),
        Request(state="shared", questions={"i0": NoulQ("e")}, asks=tuple(asks("e"))),
    ]


def test_the_rounds_pack_size_wins_over_the_default_argument():
    round_asks = asks("a", "b", "c", "d")

    assert keys(pack(Round(round_asks, pack_size=3), pack_size=1)) == [["a", "b", "c"], ["d"]]
    assert keys(pack(Round(round_asks), pack_size=1)) == [["a"], ["b"], ["c"], ["d"]]
    assert keys(pack(Round(round_asks))) == [["a", "b", "c", "d"]]


def test_a_together_group_counts_by_its_size_and_is_never_split():
    round_ = Round(
        asks("x") + asks("g1", together="g") + asks("y", "z") + asks("g2", "g3", together="g") + asks("w"), pack_size=4
    )

    # The group travels where its first ask is: x plus the three of g fill one request, y z w the next.
    assert keys(pack(round_)) == [["x", "g1", "g2", "g3"], ["y", "z", "w"]]


def test_a_together_group_that_does_not_fit_starts_the_next_request_and_one_above_pack_size_goes_alone():
    round_ = Round(asks("x", "y") + asks("c", "g1", "g2", together="final") + asks("z"), pack_size=2)

    assert keys(pack(round_)) == [["x", "y"], ["c", "g1", "g2"], ["z"]]


def test_pack_takes_limits_without_changing_the_packing():
    round_ = Round(asks("a", "b", "c"), pack_size=2)

    assert keys(pack(round_, Limits(max_in_flight=1, max_options=2))) == [["a", "b"], ["c"]]


def test_pack_size_below_one_is_refused():
    with pytest.raises(ValueError, match="pack_size must be at least 1, got 0"):
        pack(Round(asks("a")), pack_size=0)


def test_pack_of_an_empty_round_has_no_requests():
    assert pack(Round([])) == []


def test_unpack_files_answers_by_ask_key_and_leaves_out_questions_the_response_lacks():
    request = pack(Round(asks("a", "b", "c")))[0]
    response = AskResult(
        answers={"i0": NoulA(0.1), "i2": NoulA(0.3)}, model="m", request_id=None, input_tokens=None, output_tokens=None
    )

    assert unpack(request, response) == {"a": NoulA(0.1), "c": NoulA(0.3)}


def own_send(backend, sizes):
    """A request layer of the caller's own, built from pack and unpack."""

    async def send(round_):
        answers = {}
        for request in pack(round_):
            sizes.append(len(request.questions))
            answers.update(unpack(request, await backend.ask(request.state, request.questions)))
        failed = tuple(ask.key for ask in round_.asks if ask.key not in answers)
        return RoundResult(answers=answers, failed=failed, usage=Usage(requests=len(sizes)), model="m-1")

    return send


def algorithm():
    first = yield Round(asks("aa", "bbb", "cccc", "missing", "e"), pack_size=2)
    second = yield Round(asks("choice", "gate-1", "gate-2", together="final") + asks("x", "y"), pack_size=2)
    return first, second


def test_driving_with_pack_and_unpack_matches_the_backend_executor():
    mine = Echo(missing=("missing",))
    sizes = []
    own_first, own_second = anyio.run(drive_with_async, algorithm(), own_send(mine, sizes))

    theirs = Echo(missing=("missing",))
    executor_first, executor_second = drive(algorithm(), BackendExecutor(theirs))

    assert sizes == [2, 2, 1, 3, 2]
    assert theirs.requests == mine.requests
    assert mine.requests == [
        {"i0": "aa", "i1": "bbb"},
        {"i0": "cccc", "i1": "missing"},
        {"i0": "e"},
        {"i0": "choice", "i1": "gate-1", "i2": "gate-2"},
        {"i0": "x", "i1": "y"},
    ]
    assert (
        own_first.answers == executor_first.answers == {"aa": NoulA(0.2), "bbb": NoulA(0.3), "cccc": NoulA(0.4), "e": NoulA(0.1)}
    )
    assert own_first.failed == executor_first.failed == ("missing",)
    assert (
        own_second.answers
        == executor_second.answers
        == {
            "choice": NoulA(0.6),
            "gate-1": NoulA(0.6),
            "gate-2": NoulA(0.6),
            "x": NoulA(0.1),
            "y": NoulA(0.1),
        }
    )


def test_a_failing_request_is_split_between_together_groups_never_inside_one():
    backend = Echo(poison="x")
    seen = []

    def one_round():
        seen.append((yield Round(asks("x") + asks("c", "g1", together="final") + asks("y"), pack_size=4)))

    drive(one_round(), BackendExecutor(backend))

    assert backend.requests == [
        {"i0": "x", "i1": "c", "i2": "g1", "i3": "y"},
        {"i0": "x"},
        {"i0": "c", "i1": "g1", "i2": "y"},
    ]
    assert seen[0].failed == ("x",)
    assert seen[0].answers == {"c": NoulA(0.1), "g1": NoulA(0.2), "y": NoulA(0.1)}
