"""group: partition. Split items into classes nobody named in advance.

Typical uses: collapsing duplicate bug reports, clustering log lines by root cause, merging records that describe the same
entity. (Putting items into *known* classes is `label`, not `group`.)

One form: a yes/no Noul question asked of a pair ("are these two the same?"). Each judged pair weighs P(same) - `same_above`,
and the default clustering looks for the partition with the least total weight against it: kept-together pairs judged
"different" and split pairs judged "same". Pairs never offered, or whose judgment failed, weigh nothing either way: blocking
leaves most pairs unjudged, and treating them as "different" would split true clusters the blocker only partly connected.
`clustering` picks the method:

- `local_search` (default): starts from `pivot`, then alternates greedy merges (the two clusters whose judged pairs have the
  largest positive total weight) with moves of single items to the cluster that suits them best, until neither helps. Each
  merge or move lowers the total weight against the partition, so it ends. One pass is O(E log E) in E judged pairs; on
  synthetic data the clustering of all 499,500 pairs of 1,000 items takes well under a second.
- `average`: average-linkage merging, the pair of clusters with the highest mean P(same) over their judged pairs first, while
  that mean is at least `same_above`. Independent of input order, but an early merge on one false "same" is never undone.
- `pivot`: the first unplaced item in input order takes every unplaced item it has an edge (P(same) >= `same_above`) to.
  Fast, and the most fragmented.

Every method is deterministic for a given input order and set of answers; `local_search` and `pivot` can change when the
order does. The result reports `violations` (judged triples with exactly two edges, which no partition satisfies) and
`unjudged_pairs`, so the caller sees where the structure is untrustworthy. Counting violations exactly costs about the sum
over judged pairs of the smaller endpoint's degree: roughly n^3 when every pair is judged (about 20 s for 1,000 items, far more
than the clustering) and about n * k^2 with k neighbours each. Within `EXACT_VIOLATION_WORK` steps (about 0.75 s; every pair
of 300 items, or 3,000 items at k = 50) the count is exact; above it, a seeded sample of judged pairs gives an unbiased
estimate, flagged by `violations_estimated`, with its standard error in `violations_stderr`.

`neighbours` is the knob `fit` tunes, and it needs the blocker. The fit runs the blocker on all the items, not a slice: an
item's neighbour at rank 10 in a small slice is not its neighbour at rank 10 in the full set. It judges a seeded sample of
`anchors` items (at most half of all items) against their neighbours up to rank `max_neighbours`, in one round, then clusters
those pairs with only the pairs within rank k and compares the result with the clustering from all of them (adjusted Rand index,
over the anchors). The smallest k whose lower bound (the second lowest of 20 draws of 80% of the anchors) reaches the tolerance
is chosen; the default tolerance is 0.9, lower than for the other primitives because agreement between two clusterings is a
harsher measure. The reference is the clustering at `max_neighbours`, which is not the truth, pairs beyond it are never audited,
and few anchors make the clusterings sparse and the agreement optimistic. When no k reaches the tolerance, or no audited pair is
judged "same", the plan keeps `max_neighbours`.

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
import heapq
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Literal, Self, TypeVar

from jephos.algorithm import Algorithm, ExecutorLike, Round, Usage, drive_async
from jephos.candidates import Blocker
from jephos.orchestration.runner import Ask
from jephos.plan import CandidateEstimate, Plan, current_version
from jephos.primitives._common import call_hook, executor_for_call, run_blocking
from jephos.results import Result
from jephos.schema import Answer, NoulQ, digest

T = TypeVar("T")
LADDER = (3, 6, 12, 25, 50)
BOOTSTRAPS = 1000
GROUP_TOLERANCE = 0.9  # agreement between two clusterings is a harsher scale than the other primitives' quality measures
DRAWS = 20
DRAW_SHARE = 0.8
EXACT_VIOLATION_WORK = 20_000_000  # neighbour steps for an exact violation count; about 0.75 s in CPython on a laptop


@dataclass(frozen=True)
class GroupResult(Result[T]):
    clusters: Sequence[Sequence[int]]  # input positions, ascending; largest cluster first, ties by first position
    assignment: Sequence[int]  # index into `clusters` per input position; every position is placed
    p_same: Mapping[tuple[int, int], float]  # (i, j) with i < j -> P(same), for every pair that was answered
    violations: int  # judged triples with exactly two edges: no partition agrees with all three answers
    unjudged_pairs: int  # pairs not offered or whose judgment failed; 0 when every pair was answered
    violations_estimated: bool = False  # True when `violations` is a sampled estimate, not an exact count
    violations_stderr: float | None = None  # standard error of the estimate; None when the count is exact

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


Clustering = Literal["pivot", "average", "local_search"]
CLUSTERINGS: tuple[Clustering, ...] = ("pivot", "average", "local_search")


def _pivot(n: int, p_same: Mapping[tuple[int, int], float], same_above: float) -> list[list[int]]:
    edges: list[set[int]] = [set() for _ in range(n)]
    for (i, j), p in p_same.items():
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
        found.append(members)
    return found


def _average(n: int, p_same: Mapping[tuple[int, int], float], same_above: float) -> list[list[int]]:
    # A cluster is named by its smallest member. links[a][b] = [sum of P(same), judged pairs] between clusters a and b; the heap
    # holds (-average, a, b, version of a, version of b) and drops entries whose cluster has merged since they were pushed.
    links: dict[int, dict[int, list[float]]] = {i: {} for i in range(n)}
    for (i, j), p in p_same.items():
        links[i][j] = [p, 1]
        links[j][i] = [p, 1]
    members: dict[int, list[int]] = {i: [i] for i in range(n)}
    version = [0] * n
    heap = [(-p, i, j, 0, 0) for (i, j), p in p_same.items() if p >= same_above]
    heapq.heapify(heap)
    while heap:
        _, a, b, va, vb = heapq.heappop(heap)
        if a not in members or b not in members or version[a] != va or version[b] != vb:
            continue
        keep, gone = (a, b) if len(links[a]) >= len(links[b]) else (b, a)
        merged = links.pop(gone)
        del links[keep][gone]
        for c, (total, count) in merged.items():
            if c == keep:
                continue
            del links[c][gone]
            link = links[keep].setdefault(c, [0.0, 0])
            link[0] += total
            link[1] += count
            links[c][keep] = link
        new = min(a, b)
        if keep != new:  # rename so the cluster stays named by its smallest member
            links[new] = links.pop(keep)
            for c in links[new]:
                links[c][new] = links[c].pop(keep)
        members[new] = members.pop(a) + members.pop(b)
        version[new] += 1
        for c, (total, count) in links[new].items():
            if total / count >= same_above:
                x, y = (new, c) if new < c else (c, new)
                heapq.heappush(heap, (-total / count, x, y, version[x], version[y]))
    return list(members.values())


_MARGIN = 1e-9  # a merge or move must lower the disagreement by more than this, so float rounding never decides one


def _merge(label: list[int], weight: Sequence[Mapping[int, float]]) -> bool:
    """Greedily merge the two clusters whose judged pairs have the largest positive total weight, until none is positive."""
    links: dict[int, dict[int, float]] = {c: {} for c in set(label)}
    for i, row in enumerate(weight):
        for j, w in row.items():
            if i < j and label[i] != label[j]:
                a, b = label[i], label[j]
                links[a][b] = links[b][a] = links[a].get(b, 0.0) + w
    version = dict.fromkeys(links, 0)
    heap = [(-w, a, b, 0, 0) for a, row in links.items() for b, w in row.items() if a < b and w > _MARGIN]
    heapq.heapify(heap)
    into: dict[int, int] = {}
    while heap:
        _, a, b, va, vb = heapq.heappop(heap)
        if a not in links or b not in links or version[a] != va or version[b] != vb:
            continue
        keep, gone = (a, b) if len(links[a]) >= len(links[b]) else (b, a)
        merged = links.pop(gone)
        del links[keep][gone]
        for c, w in merged.items():
            if c != keep:
                del links[c][gone]
                links[keep][c] = links[c][keep] = links[keep].get(c, 0.0) + w
        into[gone] = keep
        version[keep] += 1
        for c, w in links[keep].items():
            if w > _MARGIN:
                x, y = min(keep, c), max(keep, c)
                heapq.heappush(heap, (-w, x, y, version[x], version[y]))
    for i, c in enumerate(label):
        while c in into:
            c = into[c]
        label[i] = c
    return bool(into)


def _move(label: list[int], weight: Sequence[Mapping[int, float]], max_passes: int = 50) -> bool:
    """Move single items to the cluster (or a cluster of their own) with the largest total weight to them, while any move
    helps."""
    size: dict[int, int] = {}
    for c in label:
        size[c] = size.get(c, 0) + 1
    fresh = max(label) + 1
    moved_any = False
    for _ in range(max_passes):
        moved = False
        for i, row in enumerate(weight):
            score: dict[int, float] = {}
            for j, w in row.items():
                score[label[j]] = score.get(label[j], 0.0) + w
            here = score.get(label[i], 0.0)
            best, target = here, label[i]
            for c in sorted(score):
                if score[c] > best + _MARGIN:
                    best, target = score[c], c
            if best < -_MARGIN and size[label[i]] > 1:
                best, target = 0.0, fresh
                fresh += 1
            if target == label[i]:
                continue
            size[label[i]] -= 1
            size[target] = size.get(target, 0) + 1
            label[i] = target
            moved = moved_any = True
        if not moved:
            break
    return moved_any


def _local_search(n: int, p_same: Mapping[tuple[int, int], float], same_above: float, *, max_rounds: int = 20) -> list[list[int]]:
    # Each judged pair weighs P(same) - same_above. Starting from the pivot result, every merge and every move strictly raises
    # the total weight of pairs kept inside clusters, so alternating them reaches a fixed point.
    weight: list[dict[int, float]] = [{} for _ in range(n)]
    for (i, j), p in p_same.items():
        weight[i][j] = weight[j][i] = p - same_above
    label = [0] * n
    for index, members in enumerate(_pivot(n, p_same, same_above)):
        for i in members:
            label[i] = index
    for _ in range(max_rounds):
        merged = _merge(label, weight)
        if not _move(label, weight) and not merged:
            break
    found: dict[int, list[int]] = {}
    for i, c in enumerate(label):
        found.setdefault(c, []).append(i)
    return list(found.values())


def cluster(
    n: int, p_same: Mapping[tuple[int, int], float], same_above: float, clustering: Clustering = "local_search"
) -> list[list[int]]:
    """Clusters of positions 0..n-1 from P(same) per judged pair (i < j); members ascending, largest cluster first, ties by
    first position. Pairs missing from `p_same` count as unknown, not as "different"."""
    if clustering not in CLUSTERINGS:
        raise ValueError(f"clustering must be one of {CLUSTERINGS}, not {clustering!r}")
    found = {"pivot": _pivot, "average": _average, "local_search": _local_search}[clustering](n, p_same, same_above)
    return sorted((sorted(c) for c in found), key=lambda c: (-len(c), c[0]))


def count_violations(n: int, p_same: Mapping[tuple[int, int], float], same_above: float) -> int:
    """Judged triples with exactly two edges: no partition agrees with all three answers."""
    judged: list[dict[int, bool]] = [{} for _ in range(n)]
    for (i, j), p in p_same.items():
        judged[i][j] = judged[j][i] = p >= same_above
    violations = 0
    for (i, j), ij in p_same.items():
        a, b = judged[i], judged[j]
        small, large = (a, b) if len(a) <= len(b) else (b, a)
        for k, edge in small.items():
            if k > j and k in large:
                violations += (ij >= same_above) + edge + large[k] == 2
    return violations


@dataclass(frozen=True)
class ViolationCount:
    count: int
    estimated: bool  # True when `count` is a sampled estimate
    stderr: float | None  # standard error of the estimate; None when exact


def violation_work(n: int, p_same: Mapping[tuple[int, int], float]) -> int:
    """Steps an exact `count_violations` takes: the sum over judged pairs of the smaller endpoint's degree."""
    degree = [0] * n
    for i, j in p_same:
        degree[i] += 1
        degree[j] += 1
    return sum(min(degree[i], degree[j]) for i, j in p_same)


def estimate_violations(
    n: int, p_same: Mapping[tuple[int, int], float], same_above: float, work_budget: int | None = None
) -> ViolationCount:
    """`count_violations` when its work fits `work_budget` (None: `EXACT_VIOLATION_WORK`); else an unbiased estimate.

    The estimate samples m of the E judged pairs uniformly without replacement, m chosen so the expected work fits the budget,
    with a seed derived from the graph's size, so the same input gives the same estimate. For each sampled pair it counts
    every third item judged against both ends that closes a violation; each violation is seen from its three pairs, so the
    estimate is E / (3m) times the sum. The standard error is E / 3 * sqrt((1 - m / E) * s^2 / m), s^2 the sample variance
    of the per-pair counts."""
    budget = EXACT_VIOLATION_WORK if work_budget is None else work_budget
    if budget < 0:
        raise ValueError("work_budget must be at least 0")
    work = violation_work(n, p_same)
    total = len(p_same)
    sampled = min(total, max(2, budget * total // work)) if work else total
    if sampled >= total:
        return ViolationCount(count_violations(n, p_same, same_above), False, None)
    judged: list[set[int]] = [set() for _ in range(n)]
    same: list[set[int]] = [set() for _ in range(n)]
    for (i, j), p in p_same.items():
        judged[i].add(j)
        judged[j].add(i)
        if p >= same_above:
            same[i].add(j)
            same[j].add(i)
    pairs = list(p_same)
    seed = int.from_bytes(hashlib.sha256(f"{n}:{total}:{work}".encode()).digest()[:8], "big")
    counts: list[int] = []
    for index in random.Random(seed).sample(range(total), sampled):
        i, j = pairs[index]
        # Third items k judged against both ends: with i ~ j a violation has exactly one of ik, jk "same"; without, both.
        both = len(same[i] & same[j])
        if j in same[i]:
            counts.append(len(same[i] & judged[j]) + len(same[j] & judged[i]) - 2 * both)
        else:
            counts.append(both)
    mean = sum(counts) / sampled
    variance = sum((c - mean) ** 2 for c in counts) / (sampled - 1)
    stderr = total / 3 * ((1 - sampled / total) * variance / sampled) ** 0.5
    return ViolationCount(round(total * mean / 3), True, stderr)


def route_answers(
    n: int,
    key_of: Mapping[tuple[int, int], str],
    answers: Mapping[str, Answer],
    same_above: float,
    clustering: Clustering = "local_search",
    violations_work_budget: int | None = None,
) -> tuple[list[list[int]], list[int], dict[tuple[int, int], float], ViolationCount, int]:
    """Clusters, assignment, P(same) per answered pair, violations (exact or estimated, see `estimate_violations`) and
    unjudged pairs."""
    p_same = {pair: answers[k].noul for pair, k in key_of.items() if k in answers}
    clusters = cluster(n, p_same, same_above, clustering)
    assignment = [0] * n
    for index, members in enumerate(clusters):
        for i in members:
            assignment[i] = index
    violations = estimate_violations(n, p_same, same_above, violations_work_budget)
    return clusters, assignment, p_same, violations, n * (n - 1) // 2 - len(p_same)


def _ratio_with_lower_bound(credit: Sequence[tuple[float, float]], rng: random.Random) -> tuple[float, float]:
    """Sum of the first column over the second, and its one-sided 95% bootstrap lower bound (rows resampled; a draw with
    nothing in the second column scores 0)."""
    den = sum(b for _, b in credit)
    point = sum(a for a, _ in credit) / den if den else 0.0
    ratios: list[float] = []
    for _ in range(BOOTSTRAPS):
        draw = rng.choices(credit, k=len(credit))
        d = sum(b for _, b in draw)
        ratios.append(sum(a for a, _ in draw) / d if d else 0.0)
    ratios.sort()
    return point, ratios[int(0.05 * BOOTSTRAPS)]


def _adjusted_rand(a: Sequence[int], b: Sequence[int]) -> float:
    """Adjusted Rand index of two labelings of the same items; 1.0 when both put every item apart or both put all together."""
    n = len(a)
    if n < 2:
        return 1.0
    cells: dict[tuple[int, int], int] = {}
    rows: dict[int, int] = {}
    cols: dict[int, int] = {}
    for x, y in zip(a, b, strict=True):
        cells[(x, y)] = cells.get((x, y), 0) + 1
        rows[x] = rows.get(x, 0) + 1
        cols[y] = cols.get(y, 0) + 1
    both = sum(c * (c - 1) // 2 for c in cells.values())
    in_a = sum(c * (c - 1) // 2 for c in rows.values())
    in_b = sum(c * (c - 1) // 2 for c in cols.values())
    total = n * (n - 1) // 2
    expected = in_a * in_b / total
    top = (in_a + in_b) / 2
    return 1.0 if top == expected else (both - expected) / (top - expected)


def _agreement_by_k(
    anchors: Sequence[int],
    ranked: Sequence[Sequence[tuple[int, tuple[int, int]]]],
    p_same: Mapping[tuple[int, int], float],
    ks: Sequence[int],
    max_neighbours: int,
    same_above: float,
    clustering: Clustering,
    rng: random.Random,
) -> tuple[dict[int, float], dict[int, float]]:
    """Per k: the adjusted Rand index, between the clustering from the given anchors' judged pairs within rank k and the one
    within rank `max_neighbours`, over those anchors; and the second lowest of DRAWS draws of DRAW_SHARE of the anchors."""
    row_of = dict(zip(anchors, ranked, strict=True))

    def agreement(chosen: Sequence[int]) -> dict[int, float]:
        def labels(k: int) -> list[int]:
            edges = {pair: p_same[pair] for a in chosen for rank, pair in row_of[a] if rank <= k and pair in p_same}
            nodes = sorted(set(chosen) | {i for pair in edges for i in pair})
            at = {node: index for index, node in enumerate(nodes)}
            found = cluster(len(nodes), {(at[i], at[j]): p for (i, j), p in edges.items()}, same_above, clustering)
            label = [0] * len(nodes)
            for index, members in enumerate(found):
                for m in members:
                    label[m] = index
            return [label[at[a]] for a in chosen]

        reference = labels(max_neighbours)
        return {k: _adjusted_rand(labels(k), reference) for k in ks}

    point = agreement(list(anchors))
    draws = [agreement(sorted(rng.sample(list(anchors), max(1, int(DRAW_SHARE * len(anchors)))))) for _ in range(DRAWS)]
    return point, {k: sorted(d[k] for d in draws)[1] for k in ks}


class Group(Generic[T]):
    """Knobs a plan may set: `neighbours` (needs a blocker; the one `fit` tunes) and `pack_size`. `clustering` is applied after
    the answers arrive, so changing it never changes what is asked."""

    plan: Plan | None

    def __init__(
        self,
        question: NoulQ,
        *,
        blocker: Blocker | None = None,
        blocker_id: str | None = None,
        neighbours: int | None = None,
        same_above: float = 0.5,
        clustering: Clustering = "local_search",
        pack_size: int = 25,
        render: Callable[[T], str] | None = None,
        name: str | None = None,
        version: int = 0,
        plan: Plan | None = None,
        violations_work_budget: int | None = None,
    ) -> None:
        """`blocker(items, neighbours)` is called once on all items before any request is sent; without one every pair is
        judged. `blocker_id` fingerprints it so a plan fitted with a different one is refused. A blocker needs `neighbours`
        by the time the group runs, from here or from a plan. `violations_work_budget` caps the exact violation count's work
        (None: `EXACT_VIOLATION_WORK`); above it the count is estimated."""
        if not isinstance(question, NoulQ):
            raise TypeError("Group requires a Noul question")
        self.question = question
        self.blocker = blocker
        self.blocker_id = blocker_id
        if clustering not in CLUSTERINGS:
            raise ValueError(f"clustering must be one of {CLUSTERINGS}, not {clustering!r}")
        self.same_above = same_above
        self.clustering = clustering
        self.violations_work_budget = violations_work_budget
        self._render = render
        self.name = name
        self.version = version
        self.plan = plan
        self.neighbours = neighbours
        self.pack_size = pack_size
        if plan is not None:
            self._apply(plan)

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
        tolerance: float = GROUP_TOLERANCE,
        anchors: int = 60,
        max_neighbours: int = 50,
        seed: int = 0,
    ) -> Self:
        return run_blocking(
            lambda: self.fit_async(
                items, executor, tolerance=tolerance, anchors=anchors, max_neighbours=max_neighbours, seed=seed
            )
        )

    async def fit_async(
        self,
        items: Sequence[T],
        executor: ExecutorLike,
        *,
        tolerance: float = GROUP_TOLERANCE,
        anchors: int = 60,
        max_neighbours: int = 50,
        seed: int = 0,
    ) -> Self:
        """Fit `neighbours` on all of `items`, calling the blocker once with k = `max_neighbours`."""
        if self.blocker is None:
            raise ValueError("fit needs a blocker: without one every pair is judged and there is nothing to tune")
        items = list(items)
        neighbours = await call_hook(self.blocker, items, max_neighbours)
        steps = self.fit_steps(items, neighbours, tolerance=tolerance, anchors=anchors, max_neighbours=max_neighbours, seed=seed)
        return await drive_async(steps, executor)

    def fit_steps(
        self,
        items: Sequence[T],
        neighbours: Sequence[Sequence[int]],
        *,
        tolerance: float = GROUP_TOLERANCE,
        anchors: int = 60,
        max_neighbours: int = 50,
        seed: int = 0,
    ) -> Algorithm[Self]:
        """Judge sampled anchors against their neighbours up to rank `max_neighbours` in one `fresh` round, then keep the
        smallest k whose clustering of those pairs agrees enough with the clustering from all of them.

        `neighbours` is the blocker's output on all items for k = `max_neighbours`. A rank is a slot in an anchor's list, so
        a self entry or a repeat still takes its slot, as it would in a run; this assumes the blocker's first k entries for
        `max_neighbours` are what it returns for k. A pair two anchors offer is asked once and counts for each anchor; a pair
        whose judgment failed counts for no k.
        """
        if max_neighbours < 1:
            raise ValueError("max_neighbours must be at least 1")
        if anchors < 1:
            raise ValueError("anchors must be at least 1")
        n = len(items)
        if len(neighbours) != n:
            raise ValueError(f"neighbours has {len(neighbours)} entries for {n} items")
        near = [list(row)[:max_neighbours] for row in neighbours]
        rng = random.Random(seed)
        count = min(anchors, max(1, n // 2))
        chosen_anchors = sorted(rng.sample(range(n), count))

        ranked: list[list[tuple[int, tuple[int, int]]]] = []  # per anchor: (rank, pair), first slot of each pair only
        for a in chosen_anchors:
            row: list[tuple[int, tuple[int, int]]] = []
            seen: set[int] = set()
            for rank, j in enumerate(near[a], start=1):
                if not 0 <= j < n:
                    raise ValueError(f"neighbour {j} of position {a} is out of range for {n} items")
                if j != a and j not in seen:
                    seen.add(j)
                    row.append((rank, (min(a, j), max(a, j))))
            ranked.append(row)

        render = self._render or str
        texts = [render(item) for item in items]
        audited = sorted({pair for row in ranked for _, pair in row})
        asks, key_of = build_asks(texts, audited, self.question)
        model: str | None = None
        answers: Mapping[str, Answer] = {}
        if asks:
            audit = yield Round(asks, self.name, self.version, pack_size=self.pack_size, fresh=True)
            model, answers = audit.model, audit.answers
        p_same = {pair: answers[key_of[pair]].noul for pair in audited if key_of[pair] in answers}

        ks = [k for k in LADDER if k < max_neighbours]
        full_pairs = len(candidate_pairs(n, near)) or 1
        cost = {k: len(candidate_pairs(n, [row[:k] for row in near])) / full_pairs for k in ks}
        scope = (
            f"agreement (adjusted Rand index) on {len(chosen_anchors)} sampled anchors between the clustering from their pairs "
            f"within rank k and from their pairs within rank {max_neighbours}"
        )
        caveat = (
            f"the lower bound is the second lowest of {DRAWS} draws of {int(DRAW_SHARE * 100)}% of the anchors; only anchors are "
            f"compared, pairs beyond rank {max_neighbours} are not audited, and the reference is the clustering at "
            f"{max_neighbours}, not the truth"
        )

        evaluated: list[CandidateEstimate] = []
        if any(p >= self.same_above for p in p_same.values()):
            point, lower = _agreement_by_k(
                chosen_anchors, ranked, p_same, ks, max_neighbours, self.same_above, self.clustering, rng
            )
            for k in ks:
                evaluated.append(CandidateEstimate({"neighbours": k}, point[k], lower[k], cost[k], f"{scope}; {caveat}"))
            reference = CandidateEstimate({"neighbours": max_neighbours}, 1.0, 1.0, 1.0, f"reference: {scope}; {caveat}")
        else:
            reference = CandidateEstimate(
                {"neighbours": max_neighbours},
                1.0,
                1.0,
                1.0,
                f"the audit found no matches: no pair within rank {max_neighbours} of {len(chosen_anchors)} anchors was judged "
                f"same (P(same) >= {self.same_above}), so there is nothing to estimate and the plan keeps {max_neighbours}",
            )
        chosen = next((c for c in evaluated if c.quality_lower is not None and c.quality_lower >= tolerance), reference)
        plan = Plan(
            primitive="group",
            knobs=dict(chosen.knobs),
            tolerance=tolerance,
            metric="clustering_agreement_with_max_neighbours",
            quality_kept=chosen.quality_kept,
            quality_lower=chosen.quality_lower if chosen.quality_lower is not None else 0.0,
            cost_ratio=chosen.cost_ratio if chosen.cost_ratio is not None else 1.0,
            model=model,
            question_digest=digest(self.question),
            shortlist_id=self.blocker_id,
            sample_size=len(chosen_anchors),
            seed=seed,
            candidates=(*evaluated, reference),
            jephos_version=current_version(),
        )
        return self.with_plan(plan)

    def run(self, items: Iterable[T], executor: ExecutorLike) -> GroupResult[T]:
        return run_blocking(lambda: self.run_async(items, executor))

    async def run_async(self, items: Iterable[T], executor: ExecutorLike) -> GroupResult[T]:
        items = list(items)
        neighbours = None
        if self.blocker is not None:
            if self.neighbours is None:
                raise ValueError("a blocker needs `neighbours`, the number of candidates per item to judge: pass it or fit")
            neighbours = await call_hook(self.blocker, items, int(self.neighbours))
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
        clusters, assignment, p_same, violations, unjudged = route_answers(
            len(items), key_of, answers, self.same_above, self.clustering, self.violations_work_budget
        )
        return GroupResult(
            items=list(items),
            model=model,
            failed=(),
            plan=self.plan,
            run=usage,
            clusters=clusters,
            assignment=assignment,
            p_same=p_same,
            violations=violations.count,
            unjudged_pairs=unjudged,
            violations_estimated=violations.estimated,
            violations_stderr=violations.stderr,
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
    clustering: Clustering = "local_search",
    plan: Plan | Literal["auto"] | None = None,
    tolerance: float = GROUP_TOLERANCE,
    pack_size: int = 25,
    render: Callable[[T], str] | None = None,
    name: str | None = None,
    version: int = 0,
    journal_path: str | Path | None = None,
    resume: bool = False,
    violations_work_budget: int | None = None,
) -> GroupResult[T]:
    """One-liner over `Group`. `plan="auto"` fits `neighbours` on all the items first (needs a blocker), then runs them.
    A `journal_path` gives the call its own executor (and its own concurrency limiter)."""
    runner = executor_for_call(backend, journal_path, resume, pack_size)
    items = list(items)
    try:
        grouper = Group(
            question,
            blocker=blocker,
            blocker_id=blocker_id,
            neighbours=neighbours,
            same_above=same_above,
            clustering=clustering,
            pack_size=pack_size,
            render=render,
            name=name,
            version=version,
            plan=plan if isinstance(plan, Plan) else None,
            violations_work_budget=violations_work_budget,
        )
        if plan == "auto":
            grouper = grouper.fit(items, runner, tolerance=tolerance)
        return grouper.run(items, runner)
    finally:
        if journal_path is not None:
            runner.close()  # type: ignore[union-attr]


__all__ = [
    "CLUSTERINGS",
    "EXACT_VIOLATION_WORK",
    "Clustering",
    "Group",
    "GroupResult",
    "build_asks",
    "candidate_pairs",
    "cluster",
    "ViolationCount",
    "count_violations",
    "estimate_violations",
    "group",
    "route_answers",
    "violation_work",
]
