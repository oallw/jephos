"""CostCappedBackend: refuses requests once a dollar cap would be crossed."""

from __future__ import annotations

import json
from collections.abc import Mapping

from jephos.backend.base import AskResult, Backend, FatalBackendError
from jephos.schema import JSONContent, Limits, Question, to_wire

# Deliberately above every listed decision-model input price (dollars per million tokens), so an
# estimate made before a response exists errs towards stopping early.
DEFAULT_PRICE_PER_MTOK = 0.20
_CHARS_PER_TOKEN = 3


class CostCappedBackend(Backend):
    """Wraps a Backend and raises FatalBackendError rather than send a request that could exceed `max_usd`.

    Spend counts the service's own reported `cost` when the response has one,
    otherwise input tokens at `price_per_mtok`. Before each request the
    projected cost of the request itself (estimated from its serialized size)
    and of every request already in flight is added to what has been spent, so
    concurrency cannot overshoot the cap by more than the estimator's error.
    """

    def __init__(self, inner: Backend, *, max_usd: float, price_per_mtok: float = DEFAULT_PRICE_PER_MTOK) -> None:
        self._inner = inner
        self._max_usd = max_usd
        self._price = price_per_mtok / 1_000_000
        self.spent = 0.0
        self._in_flight = 0.0

    @property
    def limits(self) -> Limits:
        return self._inner.limits

    async def ask(self, state: JSONContent, questions: Mapping[str, Question]) -> AskResult:
        payload = json.dumps([state, {name: to_wire(q) for name, q in questions.items()}])
        estimate = len(payload) / _CHARS_PER_TOKEN * self._price
        if self.spent + self._in_flight + estimate > self._max_usd:
            raise FatalBackendError(
                f"cost cap ${self._max_usd:.4f} reached (spent ${self.spent:.4f}, next request ~${estimate:.5f})"
            )
        self._in_flight += estimate
        try:
            result = await self._inner.ask(state, questions)
        finally:
            self._in_flight -= estimate
        self.spent += result.cost if result.cost is not None else (result.input_tokens or 0) * self._price
        return result
