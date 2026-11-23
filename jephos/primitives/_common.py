"""Helpers the primitives share: per-position keys, blocking-call wrappers, and per-item streaming."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import math
from collections.abc import AsyncIterator, Awaitable, Callable, Iterable, Sequence
from typing import Any, TypeVar

import anyio

from jephos.algorithm import BackendExecutor, ExecutorLike, Usage, executor_for
from jephos.orchestration.runner import DEFAULT_IDLE_TIMEOUT, Ask, RunStats, _leaves, stream_judgments
from jephos.schema import Answer, Question

T = TypeVar("T")
R = TypeVar("R")


def keyed(
    items: Sequence[T], render: Callable[[T], str] | None, key: Callable[[T], str] | None
) -> tuple[list[str], dict[str, str]]:
    """A key per input position, and the rendered text of each distinct key in first-seen order.

    Without a `key`, items with identical rendered text share one judgment. With one, items with the same key share one
    judgment even when their text differs, so a `key` must identify what the judgment depends on.
    """
    render_fn = render or str
    key_fn = key or (lambda item: hashlib.sha256(render_fn(item).encode("utf-8")).hexdigest())
    keys: list[str] = []
    rendered: dict[str, str] = {}
    for item in items:
        k = key_fn(item)
        keys.append(k)
        rendered.setdefault(k, render_fn(item))
    return keys, rendered


def run_blocking(make: Callable[[], Awaitable[R]]) -> R:
    """Run a coroutine from synchronous code; inside a running event loop, say so instead of failing obscurely."""
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return anyio.run(make)
    raise RuntimeError("this synchronous method was called inside a running event loop; use its async form instead")


async def call_hook(function: Callable[..., R], *args: Any) -> R:
    """Call a caller-supplied synchronous hook without blocking the event loop."""
    return await anyio.to_thread.run_sync(function, *args)


def backend_executor(runner: ExecutorLike) -> BackendExecutor:
    executor = executor_for(runner)
    if not isinstance(executor, BackendExecutor):
        raise TypeError("stream() needs a Backend or a BackendExecutor: a custom Executor cannot stream")
    return executor


async def stream_positions(
    items: Iterable[T] | AsyncIterator[T],
    prepare: Callable[[T], Awaitable[tuple[str, Question]]],
    runner: ExecutorLike,
    *,
    name: str | None = None,
    version: int = 0,
    pack_size: int | None = None,
    idle_timeout: float = DEFAULT_IDLE_TIMEOUT,
    check_model: Callable[[str | None], None] | None = None,
) -> AsyncIterator[tuple[int, T, Answer | None]]:
    """(position, item, answer) as each judgment completes; answer is None for a failed judgment, yielded after the rest.

    `prepare(item)` returns the item's judgment key and question; items with equal keys share one judgment. `check_model` is
    called once with the model id of the first response, before any result is yielded; what it raises propagates. Close the
    generator with `contextlib.aclosing` when it may not be exhausted, so in-flight requests are cancelled.
    """
    executor = backend_executor(runner)
    items_iter: AsyncIterator[T] = items if hasattr(items, "__aiter__") else _as_async(items)  # type: ignore[assignment]
    waiting: dict[str, list[tuple[int, T]]] = {}
    done: dict[str, Answer] = {}
    failed_keys: set[str] = set()
    asks_send, asks_receive = anyio.create_memory_object_stream[Ask](0)
    out_send, out_receive = anyio.create_memory_object_stream[tuple[int, T, Answer | None]](math.inf)
    stats = RunStats()

    async def feed() -> None:
        with contextlib.suppress(anyio.BrokenResourceError, anyio.ClosedResourceError):
            async with asks_send, out_send.clone() as late:
                position = 0
                async for item in items_iter:
                    key, question = await prepare(item)
                    here, position = position, position + 1
                    if key in done:
                        await late.send((here, item, done[key]))
                    elif key in failed_keys:
                        await late.send((here, item, None))
                    elif key in waiting:
                        waiting[key].append((here, item))
                    else:
                        waiting[key] = [(here, item)]
                        await asks_send.send(Ask(key=key, question=question, probe_name=name, probe_version=version))

    async def drain() -> None:
        checked = check_model is None
        async with (
            asks_receive,
            stream_judgments(
                asks_receive,
                backend=executor.backend,
                pack_size=pack_size or executor.pack_size,
                idle_timeout=idle_timeout,
                stats=stats,
                journal=executor.journal,
                limiter=executor.limiter(),
            ) as (_, results),
            out_send,
        ):
            async for key, answer in results:
                if not checked:
                    checked = True
                    check_model(stats.models[0] if stats.models else None)  # type: ignore[misc]
                done[key] = answer
                for position, item in waiting.pop(key, []):
                    await out_send.send((position, item, answer))
            for key in stats.failed:
                failed_keys.add(key)
                for position, item in waiting.pop(key, []):
                    await out_send.send((position, item, None))

    body_exc: BaseException | None = None
    try:
        async with anyio.create_task_group() as tg:
            tg.start_soon(feed)
            tg.start_soon(drain)
            try:
                async with contextlib.aclosing(out_receive) as results_stream:
                    async for result in results_stream:
                        yield result
            except BaseException as exc:  # noqa: BLE001 - stashed and re-raised unwrapped below: anyio would wrap it in a group
                body_exc = exc
                tg.cancel_scope.cancel()
    except BaseExceptionGroup as group:
        leaves = list(_leaves(group))
        if len(leaves) == 1:
            raise leaves[0] from None
        raise
    finally:
        executor.record(Usage.from_stats(stats))
    if body_exc is not None:
        raise body_exc


async def _as_async(items: Iterable[T]) -> AsyncIterator[T]:
    for item in items:
        yield item
