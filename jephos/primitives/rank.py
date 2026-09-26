"""rank: ranking. Put candidates in order by how well each answers one question, via one Choice over the whole set.

Typical uses: sorting compiler-suggested typo fixes by which one actually
addresses the error, ordering candidate root causes among a pile of
cascading diagnostics, ranking dependency-bump fixes where several apply.
(Picking one outcome per item from a fixed, known set is `label`, not
`rank` — rank recovers an order over the whole set from a single judgment,
not a class per item.)

One method: a single Choice question whose options are the candidates and
whose criteria are their rendered descriptions — the resulting probability
distribution over options is the ranking, read directly, with no further
aggregation. An optional gate (one or more Noul probes) travels in the same
request and reports whether the ranking is worth acting on at all: a Choice
always picks something, even when nothing actually fits, so a caller checks
the gate before trusting the top of the order.

Naive approach: one Jev request per pair, or a Score request per candidate
against a fixed rubric, either way costing O(n) or worse requests with no
way to tell a decisive pick from a coin flip. `rank()` instead:

- sends the whole candidate set as one Choice request — one physical call
  regardless of how many candidates, not one request per candidate or per
  pair;
- deduplicates identical candidates to one option before sending anything;
- caches the choice judgment, and each gate's independently, so a rerun
  over the same candidates and gate costs nothing;
- isolates a failing gate from a succeeding choice (or vice versa) via
  split-on-failure, rather than losing the whole request to one bad
  question;
- reports `separation` (top probability over second) alongside the order,
  so a caller can tell a decisive pick from a near-tie.

`build_asks`/`route_answers` are rank_async's own transformations, split
out as their own functions: a caller with their own scheduling — not
orchestration.runner — can still reuse the candidate-set→Ask and
answer→ranking logic. Neither touches a backend or does I/O. Unlike a
per-item transformation, `build_asks` returns a small, fixed-size Ask list
regardless of candidate count — one for the Choice, one per gate probe —
since the whole candidate set is judged in a single request rather than
one request per candidate.
"""

from __future__ import annotations

import hashlib
import math
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, NamedTuple, TypeVar

import anyio

from jephos.backend.base import Backend
from jephos.orchestration.cache import Cache, InMemoryCache
from jephos.orchestration.runner import Ask, RunResult, run_judgments_async
from jephos.probe import Probe
from jephos.schema import Answer, ChoiceA, ChoiceQ, NoulQ

T = TypeVar("T")


@dataclass(frozen=True)
class RankResult:
    """ordered/probabilities/confidence/separation/gate are rank()'s own;
    run-level stats (requests, cache hits, tokens, wall time, failures) are
    in `run`.

    confidence/separation are both None when the choice judgment itself
    failed — there is no distribution to read. `gate` omits any gate probe
    whose own judgment failed, rather than raising.
    """

    ordered: Sequence[Any]
    probabilities: Mapping[Any, float]
    confidence: float | None
    separation: float | None
    gate: Mapping[str, float]
    run: RunResult


class RankedItems(NamedTuple):
    ordered: list[Any]
    probabilities: dict[Any, float]
    confidence: float | None
    separation: float | None
    gate: dict[str, float]


def _resolve_gates(gate: Probe | Sequence[Probe] | None) -> list[Probe]:
    if gate is None:
        return []
    if isinstance(gate, Probe):
        return [gate]
    return list(gate)


def build_asks(
    candidates: Iterable[T],
    probe: Probe,
    *,
    gate: Sequence[Probe] = (),
    render: Callable[[T], str] | None = None,
    key: Callable[[T], str] | None = None,
    max_options: int = 255,
) -> tuple[list[Ask], dict[str, list[T]]]:
    """candidates -> a small, fixed-size Ask list: one Choice ask over the
    whole deduplicated candidate set, plus one Noul ask per gate probe.
    Also returns the key -> candidates groups route_answers() needs
    afterward to fan a deduplicated option's answer back out to every
    candidate that shared its key.
    """
    question = probe.question
    if not isinstance(question, ChoiceQ):
        raise TypeError("rank() requires a Choice probe")
    if question.criteria:
        raise ValueError(
            f"rank() probe {probe.name!r} must have empty criteria at authoring time; "
            "rank builds criteria from the candidate set at call time"
        )
    for g in gate:
        if not isinstance(g.question, NoulQ):
            raise TypeError(f"rank() gate probe {g.name!r} must be a Noul probe")

    render_fn = render or str
    key_fn = key or (lambda item: hashlib.sha256(render_fn(item).encode("utf-8")).hexdigest())

    groups: dict[str, list[T]] = {}
    rendered: dict[str, str] = {}
    for candidate in candidates:
        k = key_fn(candidate)
        groups.setdefault(k, []).append(candidate)
        rendered.setdefault(k, render_fn(candidate))

    if not groups:
        return [], {}

    if len(groups) > max_options:
        raise ValueError(f"rank() got {len(groups)} candidates after deduplication, exceeding max_options={max_options}")

    choice_q = ChoiceQ(instructions=question.instructions, criteria=dict(rendered))
    choice_probe = Probe(name=probe.name, version=probe.version, question=choice_q)
    asks = [Ask(key="choice", question=choice_q, probe=choice_probe)]

    # A gate's answer depends on the candidate set (it reads them via the
    # shared `state`, not via its own fixed instructions), so its cache key
    # must carry the candidate set's identity too -- otherwise a cache
    # shared across calls with the same gate probe but different candidates
    # would silently reuse a stale reading. choice_probe.digest already
    # covers exactly the built candidate set, so it doubles as that marker.
    candidate_digest = choice_probe.digest
    seen_gate_names: set[str] = set()
    for g in gate:
        if g.name in seen_gate_names:
            raise ValueError(f"rank() got two gate probes named {g.name!r}; gate probe names must be unique")
        seen_gate_names.add(g.name)
        asks.append(Ask(key=f"gate:{g.name}:{candidate_digest}", question=g.question, probe=g))

    return asks, groups


def route_answers(
    groups: Mapping[str, Sequence[T]],
    answers: Mapping[str, Answer],
    gate: Sequence[Probe] = (),
    candidate_digest: str = "",
) -> RankedItems:
    """answers (keyed like build_asks's groups, plus one "gate:<name>:<candidate_digest>"
    key per gate probe -- candidate_digest must be build_asks's own choice
    ask's probe.digest for the same call) -> the ranking, its diagnostics,
    and the gate readings.

    A missing "choice" answer (a failed judgment) leaves
    ordered/probabilities/confidence/separation empty/None; a missing gate
    answer is excluded from `gate` silently, matching route_answers's usual
    "a key missing from answers is excluded silently" convention.
    """
    choice_answer = answers.get("choice")
    probabilities: dict[Any, float] = {}
    ordered: list[Any] = []
    confidence: float | None = None
    separation: float | None = None

    if isinstance(choice_answer, ChoiceA):
        probabilities = {
            candidate: choice_answer.probabilities[option_key]
            for option_key, candidates in groups.items()
            for candidate in candidates
        }
        ordered = sorted(probabilities, key=lambda c: probabilities[c], reverse=True)
        confidence = choice_answer.confidence
        ranked_probs = sorted(choice_answer.probabilities.values(), reverse=True)
        if len(ranked_probs) >= 2:
            separation = math.inf if ranked_probs[1] == 0 else ranked_probs[0] / ranked_probs[1]

    gate_readings: dict[str, float] = {}
    for g in gate:
        answer = answers.get(f"gate:{g.name}:{candidate_digest}")
        if answer is not None:
            gate_readings[g.name] = answer.noul

    return RankedItems(
        ordered=ordered, probabilities=probabilities, confidence=confidence, separation=separation, gate=gate_readings
    )


async def rank_async(
    candidates: Iterable[T],
    probe: Probe,
    *,
    gate: Probe | Sequence[Probe] | None = None,
    render: Callable[[T], str] | None = None,
    key: Callable[[T], str] | None = None,
    backend: Backend,
    cache: Cache | None = None,
    journal_path: str | Path | None = None,
) -> RankResult:
    gate_probes = _resolve_gates(gate)
    asks, groups = build_asks(candidates, probe, gate=gate_probes, render=render, key=key, max_options=backend.limits.max_options)
    if not asks:
        return RankResult(
            ordered=[],
            probabilities={},
            confidence=None,
            separation=None,
            gate={},
            run=RunResult(
                answers={}, requests=0, cache_hits=0, judgments=0, input_tokens=0, output_tokens=0, failed=(), wall_time=0.0
            ),
        )

    choice_ask = next(a for a in asks if a.key == "choice")
    state = dict(choice_ask.question.criteria) if gate_probes else ""

    run_result = await run_judgments_async(
        asks, probe, backend=backend, cache=cache or InMemoryCache(), state=state, journal_path=journal_path
    )
    ranked = route_answers(groups, run_result.answers, gate_probes, choice_ask.probe.digest)
    return RankResult(
        ordered=ranked.ordered,
        probabilities=ranked.probabilities,
        confidence=ranked.confidence,
        separation=ranked.separation,
        gate=ranked.gate,
        run=run_result,
    )


def rank(
    candidates: Iterable[T],
    probe: Probe,
    *,
    gate: Probe | Sequence[Probe] | None = None,
    render: Callable[[T], str] | None = None,
    key: Callable[[T], str] | None = None,
    backend: Backend,
    cache: Cache | None = None,
    journal_path: str | Path | None = None,
) -> RankResult:
    """Thin sync façade over rank_async."""
    return anyio.run(
        lambda: rank_async(
            candidates, probe, gate=gate, render=render, key=key, backend=backend, cache=cache, journal_path=journal_path
        )
    )
