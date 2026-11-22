import anyio
import pytest
from support import DeterministicBackend

from jephos.backend.base import AskResult, FatalBackendError
from jephos.backend.budget import CostCappedBackend
from jephos.schema import NoulA, NoulQ

QUESTIONS = {"a": NoulQ(instructions="is this fine?")}


class _CostedBackend:
    limits = DeterministicBackend().limits

    def __init__(self, cost):
        self._cost = cost

    async def ask(self, state, questions):
        return AskResult(
            answers={n: NoulA(noul=0.5) for n in questions},
            model="m",
            request_id="r",
            input_tokens=1000,
            output_tokens=0,
            cost=self._cost,
        )


def test_spend_follows_the_services_reported_cost():
    backend = CostCappedBackend(_CostedBackend(cost=0.01), max_usd=1.0)

    anyio.run(lambda: backend.ask("", QUESTIONS))
    anyio.run(lambda: backend.ask("", QUESTIONS))

    assert backend.spent == pytest.approx(0.02)


def test_without_a_reported_cost_spend_is_input_tokens_at_the_given_price():
    backend = CostCappedBackend(_CostedBackend(cost=None), max_usd=1.0, price_per_mtok=1.0)

    anyio.run(lambda: backend.ask("", QUESTIONS))

    assert backend.spent == pytest.approx(0.001)


def test_a_request_that_would_cross_the_cap_is_refused_before_it_is_sent():
    inner = DeterministicBackend()
    backend = CostCappedBackend(inner, max_usd=0.0000001)

    with pytest.raises(FatalBackendError, match="cost cap"):
        anyio.run(lambda: backend.ask("x" * 10_000, QUESTIONS))

    assert inner.calls == 0


def test_once_spend_reaches_the_cap_the_next_request_is_refused():
    inner = _CostedBackend(cost=0.9)
    backend = CostCappedBackend(inner, max_usd=1.0)

    anyio.run(lambda: backend.ask("", QUESTIONS))
    with pytest.raises(FatalBackendError):
        anyio.run(lambda: backend.ask("", {"a": NoulQ(instructions="y" * 3_000_000)}))
