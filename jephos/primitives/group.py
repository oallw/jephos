"""group: partition. Split items into classes nobody named in advance.

Typical uses: collapsing duplicate bug reports, clustering log lines by root cause, merging records that describe the same
entity. (Putting items into *known* classes is `label`, not `group`.)

One form: a yes/no Noul question asked of a pair ("are these two the same?"). A pair is an edge when P(same) clears
`same_above`, and a pivot clustering turns the edges into clusters: the first unclustered item in input order takes every
unclustered item it has an edge to, and that repeats until every item is placed. The result is deterministic for a given set of
answers. It reports `violations` (judged triples with exactly two edges, which no partition satisfies) and `unjudged_pairs`
(pairs never offered, or whose judgment failed, both treated as "not the same"), so the caller sees where the structure is
untrustworthy. Fitting `neighbours` is not implemented yet.

Naive approach: one request per pair, every pair, so n items cost n(n-1)/2 requests. `Group` instead:

- with a caller's `blocker` (their own nearest-neighbour search), judges only each item's `neighbours` nearest candidates;
- packs many pair judgments into one request, all in one round;
- deduplicates pairs with identical text to one judgment;
- isolates a failing pair through split-on-failure and counts it as unjudged rather than losing the run.

`build_asks` and `route_answers` are the algorithm's transformations (pairs to questions, answers to clusters), kept as their own
functions: a caller with their own scheduling can reuse them without a backend. Neither does I/O.
"""

from __future__ import annotations

import copy
import hashlib
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Literal, Self, TypeVar

from jephos.algorithm import Algorithm, BackendExecutor, ExecutorLike, Round, Usage, drive_async
from jephos.candidates import Blocker
from jephos.orchestration.runner import Ask
from jephos.plan import DEFAULT_TOLERANCE, Plan
from jephos.primitives._common import call_hook, run_blocking
from jephos.results import Result
from jephos.schema import Answer, NoulQ, digest

T = TypeVar("T")


@dataclass(frozen=True)
class GroupResult(Result[T]):
    clusters: Sequence[Sequence[int]]  # input positions, ascending; largest cluster first, ties by first position
    assignment: Sequence[int]  # index into `clusters` per input position; every position is placed
    p_same: Mapping[tuple[int, int], float]  # (i, j) with i < j -> P(same), for every pair that was answered
    violations: int  # judged triples with exactly two edges: no partition agrees with all three answers
    unjudged_pairs: int  # pairs not offered or whose judgment failed; 0 when every pair was answered

    @property
    def cluster_items(self) -> list[list[T]]:
        return [[self.items[i] for i in cluster] for cluster in self.clusters]


def candidate_pairs(n: int, neighbours: Sequence[Sequence[int]] | None = None) -> list[tuple[int, int]]:
    """Every pair (i, j), i < j, when `neighbours` is None; else the union of each position's neighbour pairs."""
    if neighbours is None:
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    if len(neighbours) != n:
        raise ValueError(f"neighbours has {len(neighbours)} entries for {n} items")
    pairs: set[tuple[int, int]] = set()
    for i, near in enumerate(neighbours):
        for j in near:
            if not 0 <= j < n:
                raise ValueError(f"neighbour {j} of position {i} is out of range for {n} items")
            if j != i:
                pairs.add((min(i, j), max(i, j)))
    return sorted(pairs)


def _pair_key(a: str, b: str) -> str:
    return hashlib.sha256((a + "\x00" + b).encode("utf-8")).hexdigest()


def build_asks(
    texts: Sequence[str], pairs: Sequence[tuple[int, int]], question: NoulQ
) -> tuple[list[Ask], dict[tuple[int, int], str]]:
    """One Ask per distinct pair of texts (the two texts in a fixed order, so a swapped pair is the same judgment), and the
    ask key of every position pair."""
    asks: dict[str, Ask] = {}
    key_of: dict[tuple[int, int], str] = {}
    for i, j in pairs:
        a, b = sorted((texts[i], texts[j]))
        k = _pair_key(a, b)
        key_of[(i, j)] = k
        if k not in asks:
            payload = {"question": question.instructions, "a": a, "b": b}
            asks[k] = Ask(key=k, question=NoulQ(instructions=payload, criteria=question.criteria))
    return list(asks.values()), key_of


def route_answers(
    n: int, key_of: Mapping[tuple[int, int], str], answers: Mapping[str, Answer], same_above: float
) -> tuple[list[list[int]], list[int], dict[tuple[int, int], float], int, int]:
    """Clusters, assignment, P(same) per answered pair, violations and unjudged pairs."""
    p_same = {pair: answers[k].noul for pair, k in key_of.items() if k in answers}
    edges: dict[int, set[int]] = {i: set() for i in range(n)}
    judged: dict[int, set[int]] = {i: set() for i in range(n)}
    for (i, j), p in p_same.items():
        judged[i].add(j)
        judged[j].add(i)
        if p >= same_above:
            edges[i].add(j)
            edges[j].add(i)

    placed = [False] * n
    found: list[list[int]] = []
    for pivot in range(n):
        if placed[pivot]:
            continue
        members = [pivot] + [j for j in sorted(edges[pivot]) if not placed[j]]
        for j in members:
            placed[j] = True
        found.append(sorted(members))
    clusters = sorted(found, key=lambda c: (-len(c), c[0]))
    assignment = [0] * n
    for index, cluster in enumerate(clusters):
        for i in cluster:
            assignment[i] = index

    violations = 0
    for i, j in p_same:
        for k in judged[i] & judged[j]:
            if k > j:
                positive = (j in edges[i]) + (k in edges[i]) + (k in edges[j])
                violations += positive == 2
    unjudged = n * (n - 1) // 2 - len(p_same)
    return clusters, assignment, p_same, violations, unjudged


class Group(Generic[T]):
    """Knobs a plan may set: `neighbours` (needs a blocker) and `pack_size`. Fitting them is not implemented yet."""

    plan: Plan | None

    def __init__(
        self,
        question: NoulQ,
        *,
        blocker: Blocker | None = None,
        blocker_id: str | None = None,
        neighbours: int | None = None,
        same_above: float = 0.5,
        pack_size: int = 25,
        render: Callable[[T], str] | None = None,
        name: str | None = None,
        version: int = 0,
        plan: Plan | None = None,
    ) -> None:
        """`blocker(items, neighbours)` is called once on all items before any request is sent; without one every pair is
        judged. `blocker_id` fingerprints it so a plan fitted with a different one is refused."""
        if not isinstance(question, NoulQ):
            raise TypeError("Group requires a Noul question")
        self.question = question
        self.blocker = blocker
        self.blocker_id = blocker_id
        self.same_above = same_above
        self._render = render
        self.name = name
        self.version = version
        self.plan = plan
        self.neighbours = neighbours
        self.pack_size = pack_size
        if plan is not None:
            self._apply(plan)
        if blocker is not None and self.neighbours is None:
            raise ValueError("a blocker needs `neighbours`, the number of candidates per item to judge")

    def _apply(self, plan: Plan) -> None:
        self.neighbours = plan.knobs.get("neighbours", self.neighbours)
        if "pack_size" in plan.knobs:
            self.pack_size = int(plan.knobs["pack_size"])

    def with_plan(self, plan: Plan) -> Self:
        clone = copy.copy(self)
        clone.plan = plan
        clone._apply(plan)
        return clone

    def fit(
        self,
        items: Sequence[T],
        executor: ExecutorLike,
        *,
        tolerance: float = DEFAULT_TOLERANCE,
        anchors: int = 100,
        max_neighbours: int = 50,
        seed: int = 0,
    ) -> Self:
        raise NotImplementedError("fitting group's neighbours is not implemented yet; pass neighbours explicitly")

    def fit_steps(
        self,
        items: Sequence[T],
        neighbours: Sequence[Sequence[int]] | None = None,
        *,
        tolerance: float = DEFAULT_TOLERANCE,
        anchors: int = 100,
        max_neighbours: int = 50,
        seed: int = 0,
    ) -> Algorithm[Self]:
        raise NotImplementedError("fitting group's neighbours is not implemented yet; pass neighbours explicitly")

    def run(self, items: Iterable[T], executor: ExecutorLike) -> GroupResult[T]:
        return run_blocking(lambda: self.run_async(items, executor))

    async def run_async(self, items: Iterable[T], executor: ExecutorLike) -> GroupResult[T]:
        items = list(items)
        neighbours = None
        if self.blocker is not None and self.neighbours is not None:
            neighbours = await call_hook(self.blocker, items, self.neighbours)
        return await drive_async(self.run_steps(items, neighbours), executor)

    def run_steps(self, items: Sequence[T], neighbours: Sequence[Sequence[int]] | None = None) -> Algorithm[GroupResult[T]]:
        """The algorithm with no I/O. `neighbours` are the blocker's per-position candidates, already computed; None judges
        every pair. With a plan, one question is asked first so the plan can be checked against the model that answers."""
        render = self._render or str
        texts = [render(item) for item in items]
        asks, key_of = build_asks(texts, candidate_pairs(len(items), neighbours), self.question)
        answers: dict[str, Answer] = {}
        usage = Usage()
        model: str | None = None
        rest = asks
        if self.plan is not None and asks:
            first = yield Round(asks[:1], self.name, self.version, pack_size=1)
            model, usage = first.model, usage + first.usage
            answers.update(first.answers)
            self.plan.check(model=model, question_digest=digest(self.question), shortlist_id=self.blocker_id, primitive="group")
            rest = asks[1:]
        if rest:
            result = yield Round(rest, self.name, self.version, pack_size=self.pack_size)
            model = model or result.model
            usage = usage + result.usage
            answers.update(result.answers)
        clusters, assignment, p_same, violations, unjudged = route_answers(len(items), key_of, answers, self.same_above)
        return GroupResult(
            items=list(items),
            model=model,
            failed=(),
            plan=self.plan,
            run=usage,
            clusters=clusters,
            assignment=assignment,
            p_same=p_same,
            violations=violations,
            unjudged_pairs=unjudged,
        )


def group(
    items: Iterable[T],
    question: NoulQ,
    *,
    backend: ExecutorLike,
    blocker: Blocker | None = None,
    blocker_id: str | None = None,
    neighbours: int | None = None,
    same_above: float = 0.5,
    plan: Plan | Literal["auto"] | None = None,
    pack_size: int = 25,
    render: Callable[[T], str] | None = None,
    name: str | None = None,
    version: int = 0,
    journal_path: str | Path | None = None,
) -> GroupResult[T]:
    """One-liner over `Group`. A `journal_path` gives the call its own executor (and its own concurrency limiter)."""
    if plan == "auto":
        raise NotImplementedError("plan='auto' is not implemented for group yet")
    runner = BackendExecutor(backend, pack_size=pack_size, journal_path=journal_path) if journal_path is not None else backend  # type: ignore[arg-type]
    try:
        return Group(
            question,
            blocker=blocker,
            blocker_id=blocker_id,
            neighbours=neighbours,
            same_above=same_above,
            pack_size=pack_size,
            render=render,
            name=name,
            version=version,
            plan=plan,
        ).run(items, runner)
    finally:
        if journal_path is not None:
            runner.close()  # type: ignore[union-attr]


__all__ = ["Group", "GroupResult", "build_asks", "candidate_pairs", "group", "route_answers"]
