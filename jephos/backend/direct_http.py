"""A Backend that talks to a System One-format HTTP API directly — no SDK dependency at all.

Proof that jephos.schema's ChoiceQ/NoulQ/ScoreQ + to_wire() are a real,
SDK-independent abstraction rather than typesafe-sdk's own question classes
renamed, and the way to reach any vendor that accepts the same request body
(see jephos.backend.vendors). It uses only the standard library (urllib, run
in a worker thread) and anyio, already a hard dependency.

No retry of its own: it raises `RetryableError` for rate limits, overload,
timeouts and dropped connections, and the runner backs off and retries.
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

from jephos.backend.base import AskResult, Backend, FatalBackendError, Limits, RetryableError
from jephos.backend.vendors import VENDORS, Vendor
from jephos.schema import Answer, JSONContent, Question, answer_from_wire, to_wire

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = VENDORS["typesafe"].base_url
_RETRYABLE_STATUSES = frozenset({408, 425, 429, 500, 502, 503, 504, 529})
_FATAL_STATUSES = frozenset({401, 403})


class DirectHttpBackend(Backend):
    """POSTs `{base_url}{path}` directly; jephos.schema.to_wire() builds the request body.

    Pass `vendor="openrouter"` (or any key of `jephos.backend.vendors.VENDORS`)
    for a preset; `base_url`, `path`, `api_key_env` and `model` override
    individual preset fields. Without a vendor it behaves as TypeSafe's own API.
    """

    def __init__(
        self,
        *,
        vendor: str = "typesafe",
        api_key: str | None = None,
        api_key_env: str | None = None,
        model: str | None = None,
        base_url: str | None = None,
        path: str | None = None,
        timeout: float = 30.0,
        limits: Limits | None = None,
    ) -> None:
        if vendor not in VENDORS:
            raise ValueError(f"unknown vendor {vendor!r}; choose from {sorted(VENDORS)}")
        preset: Vendor = VENDORS[vendor]
        key_env = api_key_env or preset.api_key_env
        key = api_key or os.environ.get(key_env)
        if not key:
            raise ValueError(f"DirectHttpBackend needs an API key: pass api_key=, or set {key_env}.")
        resolved_model = model or preset.default_model
        if not resolved_model:
            raise ValueError(f"vendor {vendor!r} has no default model; pass model=")
        self._api_key = key
        self._model = resolved_model
        self._url = (base_url or preset.base_url).rstrip("/") + (path or preset.path)
        self._request_id_header = preset.request_id_header
        self._timeout = timeout
        self._limits = limits or Limits()

    @property
    def limits(self) -> Limits:
        return self._limits

    async def ask(self, state: JSONContent, questions: Mapping[str, Question]) -> AskResult:
        body = {"state": state, "model": self._model, "questions": {name: to_wire(q) for name, q in questions.items()}}
        logger.debug("decision request (direct HTTP): %r", body)
        status, request_id, retry_after, payload = await anyio.to_thread.run_sync(self._post, body)
        logger.debug("decision response (direct HTTP): status=%s payload=%r", status, payload)
        if status in _FATAL_STATUSES:
            raise FatalBackendError(f"API error {status}: {payload}")
        if status in _RETRYABLE_STATUSES:
            raise RetryableError(f"API error {status}: {payload}", retry_after=retry_after)
        if status >= 400:
            raise RuntimeError(f"API error {status}: {payload}")
        answers: dict[str, Answer] = {}
        for name, raw in payload["answers"].items():
            try:
                answers[name] = answer_from_wire(raw)
            except (KeyError, ValueError):
                # A refusal, an unknown type, or a malformed answer: leave the
                # key out so the runner records exactly that judgment as failed.
                logger.warning("unusable answer for %r: %r", name, raw)
        usage = payload.get("usage") or {}
        return AskResult(
            answers=answers,
            model=payload["model"],
            request_id=request_id or payload.get("id"),
            input_tokens=usage.get("input_tokens"),
            output_tokens=usage.get("output_tokens"),
            cost=usage.get("cost"),
        )

    def _post(self, body: dict[str, Any]) -> tuple[int, str | None, float | None, dict[str, Any]]:
        request = urllib.request.Request(
            self._url,
            data=json.dumps(body).encode("utf-8"),
            method="POST",
            headers={
                "Authorization": f"Bearer {self._api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=self._timeout) as response:  # noqa: S310 - https:// base_url
                return response.status, self._request_id(response.headers), None, json.loads(response.read())
        except urllib.error.HTTPError as error:
            raw = error.read()
            try:
                payload = json.loads(raw)
            except ValueError:
                payload = {"body": raw[:200].decode("utf-8", "replace")}
            retry_after = error.headers.get("retry-after")
            return error.code, self._request_id(error.headers), _parse_retry_after(retry_after), payload
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:
            raise RetryableError(f"network error: {error!r}") from error

    def _request_id(self, headers: Any) -> str | None:
        return headers.get(self._request_id_header) if self._request_id_header else None


def _parse_retry_after(value: str | None) -> float | None:
    try:
        return float(value) if value is not None else None
    except ValueError:
        return None
