"""How the runner treats failures: retry what is transient, split only what is bad, stop what is fatal."""

import anyio
import pytest

from jephos.backend.base import AskResult, FatalBackendError, Limits, RetryableError
from jephos.orchestration import runner
from jephos.orchestration.runner import Ask, run_judgments, stream_judgments
from jephos.schema import NoulA, NoulQ


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(runner, "RETRY_BASE_DELAY", 0.0)


def _asks(n: int) -> list[Ask]:
    return [Ask(key=f"item-{i}", question=NoulQ(instructions=f"item {i}")) for i in range(n)]


class ScriptedBackend:
    """Raises `error` on the first `failures` calls, then answers every question with 0.5, except any in `omit`."""

    def __init__(self, *, error=None, failures=0, omit=(), in_flight_limit=4):
        self._error = error
        self._failures = failures
        self._omit = set(omit)
        self.calls = 0
        self.limits = Limits(max_in_flight=in_flight_limit)

    async def ask(self, state, questions):
        self.calls += 1
        if self.calls <= self._failures:
            raise self._error
        answers = {n: NoulA(noul=0.5) for n in questions if n not in self._omit}
        return AskResult(answers=answers, model="m", request_id="r", input_tokens=1, output_tokens=0, cost=0.25)


def test_a_rate_limited_pack_is_retried_whole_not_split():
    backend = ScriptedBackend(error=RetryableError("429", retry_after=0.0), failures=2)

    result = run_judgments(_asks(8), backend=backend, pack_size=8)

    assert backend.calls == 3
    assert result.attempts == 3
    assert result.requests == 1
    assert result.failed == ()
    assert len(result.answers) == 8


def test_a_pack_that_never_stops_being_rate_limited_fails_every_key_after_max_attempts():
    backend = ScriptedBackend(error=RetryableError("429"), failures=100)

    result = run_judgments(_asks(8), backend=backend, pack_size=8)

    assert backend.calls == runner.MAX_ATTEMPTS
    assert result.attempts == runner.MAX_ATTEMPTS
    assert result.requests == 0
    assert sorted(result.failed) == sorted(f"item-{i}" for i in range(8))


def test_a_bad_request_still_splits_to_isolate_the_item():
    backend = ScriptedBackend(error=RuntimeError("422"), failures=1)

    result = run_judgments(_asks(4), backend=backend, pack_size=4)

    assert backend.calls == 3
    assert result.requests == 2
    assert len(result.answers) == 4


def test_a_question_the_backend_did_not_answer_fails_only_that_key():
    backend = ScriptedBackend(omit={"i1"})

    result = run_judgments(_asks(3), backend=backend, pack_size=3)

    assert result.failed == ("item-1",)
    assert sorted(result.answers) == ["item-0", "item-2"]


def test_a_fatal_error_stops_the_run_with_the_original_exception():
    backend = ScriptedBackend(error=FatalBackendError("401"), failures=100)

    with pytest.raises(FatalBackendError, match="401"):
        run_judgments(_asks(20), backend=backend, pack_size=5)

    assert backend.calls <= 4


def test_cost_is_summed_across_requests():
    backend = ScriptedBackend()

    result = run_judgments(_asks(6), backend=backend, pack_size=3)

    assert result.requests == 2
    assert result.cost == 0.5


def test_input_is_read_only_as_fast_as_it_is_answered():
    pulled = 0

    async def source():
        nonlocal pulled
        for i in range(10_000):
            pulled += 1
            yield Ask(key=f"item-{i}", question=NoulQ(instructions=f"item {i}"))

    class SlowBackend(ScriptedBackend):
        async def ask(self, state, questions):
            await anyio.sleep(0.2)
            return await super().ask(state, questions)

    backend = SlowBackend(in_flight_limit=2)

    async def run():
        async def watch(scope):
            await anyio.sleep(0.1)
            scope.cancel()

        async with (
            stream_judgments(source(), backend=backend, pack_size=5) as (_stats, results),
            anyio.create_task_group() as tg,
        ):
            tg.start_soon(watch, tg.cancel_scope)
            async for _ in results:
                pass
        return pulled

    assert anyio.run(run) < 200
