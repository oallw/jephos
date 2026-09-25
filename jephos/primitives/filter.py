"""filter: selection. Keep the items that match; discard the rest.

Typical uses: auto-applying the mechanically-safe fixes from a dependency
bump while sending the rest to review, keeping only the log lines that
match an incident, narrowing a candidate list down to the ones worth a
closer, more expensive look. (Choosing among several known *outcomes* is
`label`, not `filter`.)

One form: the probe's question must be a yes/no `Noul`. An item is kept
when its answer's `noul` (P(yes)) clears `threshold`, discarded otherwise
— no outcome set, no rubric, no rounding. `FilterResult.noul` carries
every item's raw probability, including discarded ones, so a caller can
re-threshold locally without re-querying.

Naive approach: one Jev request per item, synchronously, no cache. For n
items that is O(n) requests and O(n) judgments, with no reuse across
identical items and no protection against one bad item losing the whole
run. `filter()` instead:

- packs several items into one request (question-carried payload; see
  orchestration.runner), cutting requests toward O(n / q) for q items per
  request;
- deduplicates identical items to one judgment before sending anything;
- caches every judgment, so a second run over overlapping items costs
  O(1) requests for whatever was already answered;
- isolates a failing item via split-on-failure, rather than losing an
  entire batch to one bad request.

`build_asks`/`route_answers` are filter_async's item transformations, split
out as their own functions: a caller with their own scheduling — not
orchestration.runner — can still reuse the item->question and
answer->outcome logic. Neither touches a backend or does I/O.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

import anyio

from jephos.backend.base import Backend
from jephos.orchestration.cache import Cache, InMemoryCache
from jephos.orchestration.runner import Ask, RunResult, run_judgments_async
from jephos.probe import Probe
from jephos.schema import Answer, NoulQ

T = TypeVar("T")


@dataclass(frozen=True)
class FilterResult:
    """kept/discarded/noul are filter()'s own; run-level stats (requests,
    cache hits, tokens, wall time, failures) are in `run`.

    `noul` has no confidence counterpart: a Noul answer carries only
    P(yes), unlike a Score or Choice answer's `confidence`.
    """

    kept: Sequence[Any]
    discarded: Sequence[Any]
    noul: Mapping[Any, float]
    run: RunResult


class FilteredItems(NamedTuple):
    kept: list[Any]
    discarded: list[Any]
    noul: dict[Any, float]


def build_asks(
    items: Iterable[T],
    probe: Probe,
    *,
    render: Callable[[T], str] | None = None,
    key: Callable[[T], str] | None = None,
) -> tuple[list[Ask], dict[str, list[T]]]:
    """items -> Asks, deduplicated by key.

    Each Ask's question is the probe's fixed instructions plus this item's
    rendered content — the item goes in the question, not state. Also
    returns the key -> items groups `route_answers()` needs afterward.
    """
    question = probe.question
    if not isinstance(question, NoulQ):
        raise TypeError("filter() requires a Noul probe")
    render_fn = render or str
    key_fn = key or (lambda item: hashlib.sha256(render_fn(item).encode("utf-8")).hexdigest())

    groups: dict[str, list[T]] = {}
    rendered: dict[str, str] = {}
    for item in items:
        k = key_fn(item)
        groups.setdefault(k, []).append(item)
        rendered.setdefault(k, render_fn(item))
    asks = [
        Ask(
            key=k,
            question=NoulQ(
                instructions={"question": question.instructions, "item": rendered[k]}, criteria=question.criteria
            ),
        )
        for k in groups
    ]
    return asks, groups


def route_answers(
    groups: Mapping[str, Sequence[T]],
    answers: Mapping[str, Answer],
    threshold: float = 0.5,
) -> FilteredItems:
    """answers (keyed like build_asks's groups) -> kept/discarded/noul.

    A key missing from `answers` (a failed judgment) is excluded silently,
    matching label's route_answers.
    """
    kept: list[Any] = []
    discarded: list[Any] = []
    noul: dict[Any, float] = {}
    for k, group_items in groups.items():
        answer = answers.get(k)
        if answer is None:
            continue
        for item in group_items:
            noul[item] = answer.noul
            (kept if answer.noul >= threshold else discarded).append(item)

    return FilteredItems(kept=kept, discarded=discarded, noul=noul)


async def filter_async(
    items: Iterable[T],
    probe: Probe,
    *,
    threshold: float = 0.5,
    render: Callable[[T], str] | None = None,
    key: Callable[[T], str] | None = None,
    pack_size: int = 25,
    backend: Backend,
    cache: Cache | None = None,
    journal_path: str | Path | None = None,
) -> FilterResult:
    asks, groups = build_asks(items, probe, render=render, key=key)
    run = await run_judgments_async(
        asks, probe, backend=backend, cache=cache or InMemoryCache(), pack_size=pack_size, journal_path=journal_path
    )
    return FilterResult(*route_answers(groups, run.answers, threshold), run=run)


def filter(
    items: Iterable[T],
    probe: Probe,
    *,
    threshold: float = 0.5,
    render: Callable[[T], str] | None = None,
    key: Callable[[T], str] | None = None,
    pack_size: int = 25,
    backend: Backend,
    cache: Cache | None = None,
    journal_path: str | Path | None = None,
) -> FilterResult:
    """Thin sync façade over filter_async."""
    return anyio.run(
        lambda: filter_async(
            items,
            probe,
            threshold=threshold,
            render=render,
            key=key,
            pack_size=pack_size,
            backend=backend,
            cache=cache,
            journal_path=journal_path,
        )
    )
