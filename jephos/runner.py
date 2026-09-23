"""Packs judgments, gates concurrency, and drives them through a backend.

Pipeline: judgments -> CACHE LOOKUP -> pack misses -> concurrency gate ->
backend.ask -> journal -> cache write-through -> merge. Cache lookup
precedes packing: a judgment lands in a different pack on a later run, so a
request-keyed cache would never hit — see run_judgments_async's docstring
for how that squares with model_id being unknowable up front. Caching
(jephos.cache) and journaling (jephos.journal) are their own modules;
runner.py only orchestrates.
"""

from __future__ import annotations

import contextlib
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import anyio

from jephos.backend import Backend
from jephos.cache import Cache, cache_key
from jephos.journal import Journal
from jephos.probe import Probe
from jephos.types import Answer, JSONContent, Question


@dataclass(frozen=True)
class Judgment:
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


async def _ask_with_split(pack, probe, state, backend, journal, stats, limiter, failed):
    # A failing pack is halved and retried recursively, not resent as-is, so
    # one bad item can't poison the rest; a failing pack of one is recorded.
    names = {f"i{i}": j for i, j in enumerate(pack)}
    started = time.monotonic()
    try:
        async with limiter:
            result = await backend.ask(state, {name: j.question for name, j in names.items()})
    except Exception:
        if len(pack) == 1:
            failed.append(pack[0].key)
            return {}, None
        mid = len(pack) // 2
        left, left_model = await _ask_with_split(pack[:mid], probe, state, backend, journal, stats, limiter, failed)
        right, right_model = await _ask_with_split(pack[mid:], probe, state, backend, journal, stats, limiter, failed)
        return {**left, **right}, left_model or right_model

    latency = time.monotonic() - started
    stats["requests"] += 1
    stats["input_tokens"] += result.input_tokens or 0
    stats["output_tokens"] += result.output_tokens or 0
    answers: dict[str, Answer] = {}
    for name, j in names.items():
        answer = result.answers[name]
        answers[j.key] = answer
        journal.write(j.key, j.question, probe, answer, result, latency)
    return answers, result.model


async def run_judgments_async(
    judgments: Sequence[Judgment],
    probe: Probe,
    *,
    backend: Backend,
    cache: Cache,
    state: JSONContent = "",
    pack_size: int = 25,
    journal_path: str | Path | None = None,
) -> RunResult:
    """Run every judgment through backend, cached and packed.

    `cache.model_id`, when carried (InMemoryCache does), is a best-effort
    memo of the last resolved model_id seen — not part of the Cache
    protocol, but without it a second call sharing the cache could never
    look anything up (model_id isn't knowable before a response exists).
    """
    judgments = list(judgments)
    if not judgments:
        return RunResult(answers={}, requests=0, cache_hits=0, judgments=0, input_tokens=0, output_tokens=0, failed=())

    journal = Journal(journal_path)
    limiter = anyio.CapacityLimiter(backend.limits.max_in_flight)
    stats = {"requests": 0, "cache_hits": 0, "input_tokens": 0, "output_tokens": 0, "model": getattr(cache, "model_id", None)}
    failed: list[str] = []
    answers: dict[str, Answer] = {}
    try:
        if stats["model"] is not None:
            keys = [cache_key(stats["model"], probe, j.key) for j in judgments]
            hits = await cache.get_many(keys)
            answers.update({j.key: hits[k] for j, k in zip(judgments, keys) if k in hits})
            stats["cache_hits"] = len(hits)
            misses = [j for j, k in zip(judgments, keys) if k not in hits]
        else:
            misses = judgments
        packs = [misses[i : i + pack_size] for i in range(0, len(misses), pack_size)]

        async def _worker(pack: list[Judgment]) -> None:
            pack_answers, model = await _ask_with_split(pack, probe, state, backend, journal, stats, limiter, failed)
            answers.update(pack_answers)
            if model is not None:
                stats["model"] = model
                await cache.set_many({cache_key(model, probe, j.key): pack_answers[j.key] for j in pack if j.key in pack_answers})

        async with anyio.create_task_group() as tg:
            for pack in packs:
                tg.start_soon(_worker, pack)

        if stats["model"] is not None:
            with contextlib.suppress(AttributeError):
                cache.model_id = stats["model"]
    finally:
        journal.close()

    return RunResult(
        answers=answers, requests=stats["requests"], cache_hits=stats["cache_hits"], judgments=len(judgments),
        input_tokens=stats["input_tokens"], output_tokens=stats["output_tokens"], failed=tuple(failed),
    )


def run_judgments(
    judgments: Sequence[Judgment],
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
            judgments, probe, backend=backend, cache=cache, state=state, pack_size=pack_size, journal_path=journal_path
        )
    )
