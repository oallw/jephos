"""Packs judgments, gates concurrency, and drives them through a backend.

Pipeline: judgments -> CACHE LOOKUP -> pack misses -> concurrency gate ->
backend.ask -> journal -> cache write-through -> merge. Cache lookup
precedes packing: a judgment lands in a different pack on a later run, so a
request-keyed cache would never hit — see run_judgments_async's docstring
for how that squares with model_id being unknowable up front. Caching
(orchestration.cache) and journaling (orchestration.journal) are their own
modules; this one only orchestrates.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import anyio

from jephos.backend.base import Backend
from jephos.orchestration.cache import Cache, cache_key
from jephos.orchestration.journal import Journal
from jephos.probe import Probe
from jephos.schema import Answer, JSONContent, Question


@dataclass(frozen=True)
class Ask:
    """One question, paired with the key its answer should be filed under.

    `label()` (and later primitives) build a list of these from the
    caller's items before handing them to run_judgments_async — the
    transformation from "N items, one render() each" to "one request per
    pack of N questions" happens there, not here; this module only runs
    whatever Asks it is given.
    """

    key: str
    question: Question


@dataclass(frozen=True)
class RunResult:
    answers: Mapping[str, Answer]
    requests: int
    cache_hits: int
    judgments: int
    input_tokens: int
    output_tokens: int
    failed: tuple[str, ...]
    wall_time: float


async def _ask_with_split(
    pack: list[Ask],
    probe: Probe,
    state: JSONContent,
    backend: Backend,
    journal: Journal,
    stats: dict[str, object],
    limiter: anyio.CapacityLimiter,
    failed: list[str],
) -> tuple[dict[str, Answer], str | None]:
    # A failing pack is halved and retried recursively, not resent as-is, so
    # one bad item can't poison the rest; a failing pack of one is recorded.
    names = {f"i{i}": ask for i, ask in enumerate(pack)}
    started = time.monotonic()
    try:
        async with limiter:
            result = await backend.ask(state, {name: ask.question for name, ask in names.items()})
    except Exception:  # noqa: BLE001 - Backend is a Protocol; any implementation may raise anything here
        if len(pack) == 1:
            failed.append(pack[0].key)
            return {}, None
        mid = len(pack) // 2
        left, left_model = await _ask_with_split(pack[:mid], probe, state, backend, journal, stats, limiter, failed)
        right, right_model = await _ask_with_split(pack[mid:], probe, state, backend, journal, stats, limiter, failed)
        return {**left, **right}, left_model or right_model

    latency = time.monotonic() - started
    stats["requests"] = stats["requests"] + 1
    stats["input_tokens"] = stats["input_tokens"] + (result.input_tokens or 0)
    stats["output_tokens"] = stats["output_tokens"] + (result.output_tokens or 0)
    answers: dict[str, Answer] = {}
    for name, ask in names.items():
        answer = result.answers[name]
        answers[ask.key] = answer
        journal.write(ask.key, ask.question, probe, answer, result, latency)
    return answers, result.model


async def run_judgments_async(
    asks: Sequence[Ask],
    probe: Probe,
    *,
    backend: Backend,
    cache: Cache,
    state: JSONContent = "",
    pack_size: int = 25,
    journal_path: str | Path | None = None,
) -> RunResult:
    """Run every Ask through backend, cached and packed.

    `cache.model_id`, when carried (InMemoryCache does), is a best-effort
    memo of the last resolved model_id seen — not part of the Cache
    protocol, but without it a second call sharing the cache could never
    look anything up (model_id isn't knowable before a response exists).
    """
    started = time.monotonic()
    asks = list(asks)
    if not asks:
        return RunResult(
            answers={}, requests=0, cache_hits=0, judgments=0, input_tokens=0, output_tokens=0, failed=(), wall_time=0.0
        )

    journal = Journal(journal_path)
    limiter = anyio.CapacityLimiter(backend.limits.max_in_flight)
    stats: dict[str, object] = {
        "requests": 0,
        "cache_hits": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "model": getattr(cache, "model_id", None),
    }
    failed: list[str] = []
    answers: dict[str, Answer] = {}
    try:
        # Phase 1: look up every Ask whose model_id is already known. What
        # comes back are the misses this run actually has to send.
        if stats["model"] is not None:
            keys = [cache_key(stats["model"], probe, ask.key) for ask in asks]
            hits = await cache.get_many(keys)
            answers.update({ask.key: hits[k] for ask, k in zip(asks, keys, strict=True) if k in hits})
            stats["cache_hits"] = len(hits)
            misses = [ask for ask, k in zip(asks, keys, strict=True) if k not in hits]
        else:
            misses = asks
        packs = [misses[i : i + pack_size] for i in range(0, len(misses), pack_size)]

        # Phase 2: send every miss, packed and concurrency-gated, splitting
        # and retrying any pack that fails (see _ask_with_split).
        async def _worker(pack: list[Ask]) -> None:
            pack_answers, model = await _ask_with_split(pack, probe, state, backend, journal, stats, limiter, failed)
            answers.update(pack_answers)
            if model is not None:
                stats["model"] = model
                sent = {ask.key for ask in pack if ask.key in pack_answers}
                await cache.set_many({cache_key(model, probe, key): pack_answers[key] for key in sent})

        async with anyio.create_task_group() as tg:
            for pack in packs:
                tg.start_soon(_worker, pack)

        # Phase 3: remember the resolved model_id for the next call sharing this cache.
        if stats["model"] is not None:
            with contextlib.suppress(AttributeError):
                cache.model_id = stats["model"]
    finally:
        journal.close()

    return RunResult(
        answers=answers,
        requests=stats["requests"],
        cache_hits=stats["cache_hits"],
        judgments=len(asks),
        input_tokens=stats["input_tokens"],
        output_tokens=stats["output_tokens"],
        failed=tuple(failed),
        wall_time=time.monotonic() - started,
    )


def run_judgments(
    asks: Sequence[Ask],
    probe: Probe,
    *,
    backend: Backend,
    cache: Cache,
    state: JSONContent = "",
    pack_size: int = 25,
    journal_path: str | Path | None = None,
) -> RunResult:
    """Thin sync façade over run_judgments_async."""
    return anyio.run(
        lambda: run_judgments_async(
            asks, probe, backend=backend, cache=cache, state=state, pack_size=pack_size, journal_path=journal_path
        )
    )
