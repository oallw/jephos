"""The sans-IO core: rounds, executors, drivers, gather."""

import anyio
import pytest

from jephos.algorithm import (
    BackendExecutor,
    Round,
    RoundResult,
    Usage,
    drive,
    drive_async,
    drive_with,
    drive_with_async,
    executor_for,
    gather,
)
from jephos.backend.base import AskResult
from jephos.orchestration.runner import Ask
from jephos.schema import Limits, NoulA, NoulQ


class Recorder:
    """Answers every question with 0.5 and records the size of each request."""

    def __init__(self, *, fail_if_contains=None):
        self.limits = Limits(max_in_flight=4)
        self.requests: list[list[str]] = []
        self._fail_if_contains = fail_if_contains

    async def ask(self, state, questions):
        self.requests.append(sorted(str(q.instructions) for q in questions.values()))
        if self._fail_if_contains and any(self._fail_if_contains in str(q.instructions) for q in questions.values()):
            raise ValueError("bad content")
        answers = {n: NoulA(noul=0.5) for n in questions}
        return AskResult(answers=answers, model="m-1", request_id="r", input_tokens=10, output_tokens=1, cost=0.5)


def asks(*names, together=None):
    return [Ask(key=n, question=NoulQ(instructions=n), together=together) for n in names]


def test_drive_runs_each_round_and_returns_the_algorithms_value():
    def algorithm():
        first = yield Round(asks("a", "b"))
        second = yield Round(asks("c"))
        return sorted(first.answers) + sorted(second.answers)

    assert drive(algorithm(), Recorder()) == ["a", "b", "c"]


def test_round_result_carries_that_rounds_usage_and_the_model():
    seen = []

    def algorithm():
        result = yield Round(asks("a", "b", "c"), pack_size=2)
        seen.append(result)

    drive(algorithm(), Recorder())

    assert seen[0].model == "m-1"
    assert seen[0].failed == ()
    assert seen[0].usage.requests == 2
    assert seen[0].usage.judgments == 3
    assert seen[0].usage.input_tokens == 20
    assert seen[0].usage.cost == 1.0


def test_pack_size_on_the_round_sets_how_many_questions_share_a_request():
    backend = Recorder()

    def algorithm():
        yield Round(asks("a", "b", "c", "d", "e"), pack_size=2)

    drive(algorithm(), backend)

    assert sorted(len(r) for r in backend.requests) == [1, 2, 2]


def test_a_list_of_rounds_comes_back_as_a_list_of_results_in_order():
    def algorithm():
        results = yield [Round(asks("a")), Round(asks("b", "c")), Round(asks("d"))]
        return [sorted(r.answers) for r in results]

    assert drive(algorithm(), Recorder()) == [["a"], ["b", "c"], ["d"]]


def test_asks_that_share_together_travel_in_one_request():
    backend = Recorder()

    def algorithm():
        yield Round(asks("choice", "gate-1", "gate-2", together="final") + asks("x", "y"), pack_size=1)

    drive(algorithm(), backend)

    assert ["choice", "gate-1", "gate-2"] in backend.requests
    assert sorted(len(r) for r in backend.requests) == [1, 1, 3]


def test_a_failing_together_group_fails_every_key_instead_of_being_split():
    backend = Recorder(fail_if_contains="gate-1")
    seen = []

    def algorithm():
        seen.append((yield Round(asks("choice", "gate-1", together="final"))))

    drive(algorithm(), backend)

    assert backend.requests == [["choice", "gate-1"]]
    assert sorted(seen[0].failed) == ["choice", "gate-1"]
    assert seen[0].answers == {}


def test_gather_runs_algorithms_side_by_side_in_shared_steps():
    backend = Recorder()
    steps_seen = []

    def one():
        first = yield Round(asks("a1"))
        second = yield Round(asks("a2"))
        return ("one", sorted(first.answers), sorted(second.answers))

    def two():
        result = yield [Round(asks("b1")), Round(asks("b2"))]
        return ("two", [sorted(r.answers) for r in result])

    merged = gather(one(), two())
    step = next(merged)
    steps_seen.append(len(step))
    results = [anyio.run(BackendExecutor(backend).run, r) for r in step]
    try:
        while True:
            step = merged.send(results)
            steps_seen.append(len(step))
            results = [anyio.run(BackendExecutor(backend).run, r) for r in step]
    except StopIteration as done:
        values = done.value

    assert steps_seen == [3, 1]
    assert values == [("one", ["a1"], ["a2"]), ("two", [["b1"], ["b2"]])]


def test_drive_with_uses_the_callers_own_request_layer():
    sent = []

    def send(round_):
        sent.append([a.key for a in round_.asks])
        return RoundResult(
            answers={a.key: NoulA(noul=0.25) for a in round_.asks}, failed=(), usage=Usage(requests=1), model="mine"
        )

    def algorithm():
        result = yield Round(asks("a", "b"))
        return (result.model, result.answers["a"].noul)

    assert drive_with(algorithm(), send) == ("mine", 0.25)
    assert sent == [["a", "b"]]


def test_drive_with_handles_an_algorithm_that_never_yields():
    def algorithm():
        return "nothing to ask"
        yield

    assert drive_with(algorithm(), lambda r: None) == "nothing to ask"


def test_drive_with_async_awaits_an_async_send():
    async def send(round_):
        await anyio.sleep(0)
        return RoundResult(answers={a.key: NoulA(noul=0.75) for a in round_.asks}, failed=(), usage=Usage(), model=None)

    def algorithm():
        result = yield Round(asks("a"))
        return result.answers["a"].noul

    assert anyio.run(drive_with_async, algorithm(), send) == 0.75


def test_drive_inside_a_running_event_loop_says_to_use_drive_async():
    def algorithm():
        yield Round(asks("a"))

    async def inside():
        with pytest.raises(RuntimeError, match="drive_async"):
            drive(algorithm(), Recorder())

    anyio.run(inside)


def test_drive_async_works_inside_a_running_event_loop():
    def algorithm():
        result = yield Round(asks("a"))
        return sorted(result.answers)

    assert anyio.run(drive_async, algorithm(), Recorder()) == ["a"]


def test_a_bare_backend_resolves_to_one_shared_executor():
    backend = Recorder()

    assert executor_for(backend) is executor_for(backend)
    assert executor_for(Recorder()) is not executor_for(backend)


def test_an_executor_passes_through_unchanged():
    executor = BackendExecutor(Recorder())

    assert executor_for(executor) is executor


def test_the_executor_totals_count_everything_run_through_it():
    executor = BackendExecutor(Recorder())

    def algorithm():
        yield Round(asks("a", "b"))
        yield Round(asks("c"))

    drive(algorithm(), executor)

    assert executor.totals().judgments == 3
    assert executor.totals().requests == 2


def test_usage_adds_fieldwise_and_keeps_none_cost_when_neither_side_reports_one():
    total = Usage(requests=1, judgments=2, wall_time=1.0) + Usage(requests=3, judgments=4, wall_time=2.0)

    assert total == Usage(requests=4, judgments=6, wall_time=3.0, cost=None)
    assert (Usage(cost=0.5) + Usage()).cost == 0.5


class ConcurrencyProbe:
    """Records how many requests are in flight at once."""

    def __init__(self, max_in_flight):
        self.limits = Limits(max_in_flight=max_in_flight)
        self.now = 0
        self.peak = 0

    async def ask(self, state, questions):
        self.now += 1
        self.peak = max(self.peak, self.now)
        await anyio.sleep(0.01)
        self.now -= 1
        return AskResult(
            answers={n: NoulA(noul=0.5) for n in questions}, model="m", request_id="r", input_tokens=1, output_tokens=0
        )


def test_rounds_running_side_by_side_share_one_concurrency_limit():
    backend = ConcurrencyProbe(max_in_flight=1)

    def algorithm():
        yield [Round(asks(f"r{i}")) for i in range(4)]

    drive(algorithm(), backend)

    assert backend.peak == 1


def test_separate_drive_calls_on_one_backend_share_the_limit():
    backend = ConcurrencyProbe(max_in_flight=2)

    def one(name):
        yield Round(asks(name))

    async def both():
        async with anyio.create_task_group() as tg:
            for i in range(6):
                tg.start_soon(drive_async, one(f"a{i}"), backend)

    anyio.run(both)

    assert backend.peak == 2


class Unauthorized:
    limits = Limits(max_in_flight=2)

    async def ask(self, state, questions):
        from jephos.backend.base import FatalBackendError

        raise FatalBackendError("401")


def test_a_fatal_backend_error_reaches_the_caller_as_itself_not_in_an_exception_group():
    from jephos.backend.base import FatalBackendError

    def single():
        yield Round(asks("a"))

    def listed():
        yield [Round(asks("a")), Round(asks("b"))]

    def together():
        yield Round(asks("a", "b", together="g"))

    for algorithm in (single, listed, together):
        with pytest.raises(FatalBackendError, match="401"):
            drive(algorithm(), Unauthorized())


def test_gather_does_not_wait_on_an_algorithm_that_yields_an_empty_step():
    def empty_then_value():
        results = yield []
        return ("empty", results)

    def normal():
        result = yield Round(asks("a"))
        return sorted(result.answers)

    assert drive(gather(empty_then_value(), normal()), Recorder()) == [("empty", []), ["a"]]


def test_usage_combined_in_parallel_adds_counts_and_keeps_the_slowest_wall_time():
    combined = Usage.parallel(
        [Usage(requests=1, wall_time=2.0), Usage(requests=2, wall_time=5.0), Usage(requests=3, wall_time=1.0)]
    )

    assert combined == Usage(requests=6, wall_time=5.0)
