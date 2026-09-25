"""A Backend that talks to the Jev API directly over HTTP — no SDK dependency at all.

This is the second backend implementation, alongside backend.typesafe and
backend.replay: proof that jephos.schema's ChoiceQ/NoulQ/ScoreQ + to_wire()
are a real, SDK-independent abstraction rather than typesafe-sdk's own
question classes renamed. It uses only the standard library (urllib, run in
a worker thread) and anyio, already a hard dependency — no new dependency
for a second backend to exist.

No retry: TypeSafeBackend defers to the SDK's own RetryPolicy; this backend
has no equivalent layer, so prefer TypeSafeBackend for resilience against
transient failures.
"""

from __future__ import annotations

import json
import logging
import os
import urllib.error
import urllib.request
from collections.abc import Mapping
from typing import Any

import anyio

from jephos.backend.base import AskResult, Backend, Limits
from jephos.schema import JSONContent, Question, answer_from_wire, to_wire

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.typesafe.ai"


class DirectHttpBackend(Backend):
    """POSTs to {base_url}/v1/systemone directly; jephos.schema.to_wire() builds the request body."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str = "jev-latest",
        base_url: str = DEFAULT_BASE_URL,
        timeout: float = 30.0,
        limits: Limits | None = None,
    ) -> None:
        key = api_key or os.environ.get("TYPESAFE_API_KEY")
        if not key:
            raise ValueError("DirectHttpBackend needs an API key: pass api_key=, or set TYPESAFE_API_KEY.")
        self._api_key = key
        self._model = model
        self._base_url = base_url.rstrip("/")
        self._timeout = timeout
        self._limits = limits or Limits()

    @property
    def limits(self) -> Limits:
        return self._limits

    async def ask(self, state: JSONContent, questions: Mapping[str, Question]) -> AskResult:
        body = {"state": state, "model": self._model, "questions": {name: to_wire(q) for name, q in questions.items()}}
        logger.debug("jev request (direct HTTP): %r", body)
        status, request_id, payload = await anyio.to_thread.run_sync(self._post, body)
        logger.debug("jev response (direct HTTP): status=%s payload=%r", status, payload)
        if status >= 400:
            raise RuntimeError(f"Jev API error {status}: {payload}")
        answers = {name: answer_from_wire(raw) for name, raw in payload["answers"].items()}
        usage = payload.get("usage", {})
        return AskResult(
            answers=answers,
            model=payload["model"],
            request_id=request_id,
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
        )

    def _post(self, body: dict[str, Any]) -> tuple[int, str | None, dict[str, Any]]:
        request = urllib.request.Request(
            f"{self._base_url}/v1/systemone",
            data=json.dumps(body).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:  # noqa: S310 - fixed https:// base_url
                return response.status, response.headers.get("x-typesafe-request-id"), json.loads(response.read())
        except urllib.error.HTTPError as error:
            return error.code, error.headers.get("x-typesafe-request-id"), json.loads(error.read())
