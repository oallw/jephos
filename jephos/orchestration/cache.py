"""Judgment-level cache: batched get/set of Answers keyed by model, probe, and item."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from typing import Protocol

from jephos.probe import Probe
from jephos.schema import Answer


class Cache(Protocol):
    async def get_many(self, keys: Sequence[str]) -> Mapping[str, Answer]: ...
    async def set_many(self, items: Mapping[str, Answer]) -> None: ...


class InMemoryCache:
    def __init__(self) -> None:
        self._store: dict[str, Answer] = {}
        self.model_id: str | None = None  # see orchestration.runner.run_judgments_async's docstring

    async def get_many(self, keys: Sequence[str]) -> Mapping[str, Answer]:
        return {k: self._store[k] for k in keys if k in self._store}

    async def set_many(self, items: Mapping[str, Answer]) -> None:
        self._store.update(items)


def cache_key(model: str, probe: Probe, item_key: str) -> str:
    payload = "\x1f".join((model, probe.name, str(probe.version), probe.digest, item_key))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()
