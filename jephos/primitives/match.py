"""match: correspondence. Line up two sets, finding for each item of the left set its partner in the right set.

Typical uses: deduplicating a product catalogue against a supplier feed, linking tickets to the commits that fix them,
reconciling two exports of the same records. (Splitting *one* set into classes nobody named is `group`; putting items into
*known* classes is `label`.)

One form: a yes/no Noul question asked of a (left, right) pair ("do these two records describe the same product?"). The two
sides keep their roles: the pair is shown as `left` and `right`, never swapped. Judged pairs with P(match) >= `match_above` are
candidate edges, each weighing P(match) - `match_above`; then:

- `one_to_one=True`, `assignment="optimal"` (default): the matching of largest total weight in which each item on either side has
  at most one partner, by the sparse form of the Hungarian method (successive shortest augmenting paths with potentials), run
  separately on each connected group of edges. Among equally heavy matchings it takes one with the most pairs. Cost is
  O(K E log V) per group of edges, K pairs matched and E edges, so it scales with the edges, not with n*m: on synthetic data
  300 x 300 items with 1,500 edges in one connected group take about 0.2 s.
- `one_to_one=True`, `assignment="greedy"`: edges taken in descending P(match), ties by (left, right) position, when both ends
  are still free. Fast, but one early strong edge can cost two good ones.
- `one_to_one=False`: many-to-one, each left item takes its best edge (ties by the lower right position); a right item may be
  the partner of several left items.

Pairs never offered, or whose judgment failed, are no edge, so they never create a match. Every method is deterministic for a
given input order and set of answers. Unmatched positions are reported on both sides, with `unjudged_pairs`.

`neighbours` is the knob `fit` tunes, and it needs the caller's cross-blocker. The fit runs the blocker on all the items, judges
a seeded sample of `anchors` left items against their right neighbours up to rank `max_neighbours`, in one round, and estimates
for each smaller k the share of the audited pairs judged a match (P(match) at least `match_above`, the pairs the assignment
uses as edges) that sit within rank k: recall within `max_neighbours`, not recall of all pairs. Weak answers on non-partners
are not summed, since an anchor's many of them would outweigh its one partner. The smallest k whose bootstrap lower bound
(anchors resampled) reaches the tolerance is chosen; when none does, or the audit finds no pair judged a match, the plan keeps
`max_neighbours`.

Naive approach: one request per pair, every pair, so n left and m right items cost n*m requests. `Match` instead:

- with a caller's `blocker` (their own nearest-neighbour search across the sets), judges only each left item's `neighbours`
  nearest right items;
- packs many pair judgments into one request, all in one round;
- deduplicates pairs with identical left and right text to one judgment;
- resolves conflicts with a one-to-one assignment over all the answers instead of per-item best picks;
- isolates a failing pair through split-on-failure and counts it as unjudged rather than losing the run.

`build_asks`, `assign` and `route_answers` are the algorithm's transformations (pairs to questions, answers to a matching), kept
as their own functions: a caller with their own scheduling can reuse them without a backend. None of them does I/O.
"""

from __future__ import annotations

import copy
import hashlib
import heapq
import math
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Literal, Self, TypeVar

from jephos.algorithm import Algorithm, ExecutorLike, Round, Usage, drive_async
from jephos.candidates import CrossBlocker
from jephos.orchestration.runner import Ask
from jephos.plan import DEFAULT_TOLERANCE, CandidateEstimate, Plan, current_version
from jephos.primitives._common import call_hook, executor_for_call, run_blocking
from jephos.primitives.group import LADDER, _ratio_with_lower_bound
from jephos.results import Result
from jephos.schema import Answer, NoulQ, digest

T = TypeVar("T")
U = TypeVar("U")

Assignment = Literal["optimal", "greedy"]
ASSIGNMENTS: tuple[Assignment, ...] = ("optimal", "greedy")

_MARGIN = (
    1e-9  # an augmenting path is taken while it lowers the total weight by no more than this, so float rounding never decides
)


@dataclass(frozen=True)
class MatchResult(Result[T], Generic[T, U]):
    """`items` are the left items; `failed` holds left positions that had pairs offered and none of them answered."""

    right_items: Sequence[U]  # the right input, in order
    pairs: tuple[tuple[int, int], ...]  # (left, right) positions of the matched pairs, sorted by left
    p_match: Mapping[tuple[int, int], float]  # (left, right) -> P(match), for every pair that was answered
    left_unmatched: tuple[int, ...]  # left positions with no partner, ascending
    right_unmatched: tuple[int, ...]  # right positions with no partner, ascending
    unjudged_pairs: int  # pairs not offered or whose judgment failed; 0 when all n*m pairs were answered

    @property
    def matched_items(self) -> list[tuple[T, U]]:
        return [(self.items[i], self.right_items[j]) for i, j in self.pairs]

    @property
    def partners(self) -> list[int | None]:
        """The right position matched to each left position, or None."""
        found: list[int | None] = [None] * len(self.items)
        for i, j in self.pairs:
            found[i] = j
        return found


def candidate_pairs(n_left: int, n_right: int, neighbours: Sequence[Sequence[int]] | None = None) -> list[tuple[int, int]]:
    """Every (left, right) pair when `neighbours` is None; else each left position's listed right positions, repeats once."""
    if neighbours is None:
        return [(i, j) for i in range(n_left) for j in range(n_right)]
    if len(neighbours) != n_left:
        raise ValueError(f"neighbours has {len(neighbours)} entries for {n_left} left items")
    pairs: set[tuple[int, int]] = set()
    for i, near in enumerate(neighbours):
        for j in near:
            if not 0 <= j < n_right:
                raise ValueError(f"neighbour {j} of left position {i} is out of range for {n_right} right items")
            pairs.add((i, j))
    return sorted(pairs)


def _pair_key(left: str, right: str) -> str:
    return hashlib.sha256(("match\x00" + left + "\x00" + right).encode("utf-8")).hexdigest()


def build_asks(
    left_texts: Sequence[str], right_texts: Sequence[str], pairs: Sequence[tuple[int, int]], question: NoulQ
) -> tuple[list[Ask], dict[tuple[int, int], str]]:
    """One Ask per distinct (left text, right text), and the ask key of every position pair."""
    asks: dict[str, Ask] = {}
    key_of: dict[tuple[int, int], str] = {}
    for i, j in pairs:
        left, right = left_texts[i], right_texts[j]
        k = _pair_key(left, right)
        key_of[(i, j)] = k
        if k not in asks:
            payload = {"question": question.instructions, "left": left, "right": right}
            asks[k] = Ask(key=k, question=NoulQ(instructions=payload, criteria=question.criteria))
    return list(asks.values()), key_of


def _greedy(edges: Mapping[tuple[int, int], float]) -> list[tuple[int, int]]:
    used_left: set[int] = set()
    used_right: set[int] = set()
    chosen: list[tuple[int, int]] = []
    for (i, j), _ in sorted(edges.items(), key=lambda e: (-e[1], e[0])):
        if i not in used_left and j not in used_right:
            used_left.add(i)
            used_right.add(j)
            chosen.append((i, j))
    return chosen


def _many_to_one(edges: Mapping[tuple[int, int], float]) -> list[tuple[int, int]]:
    best: dict[int, tuple[float, int]] = {}
    for (i, j), p in edges.items():
        if i not in best or (-p, j) < (-best[i][0], best[i][1]):
            best[i] = (p, j)
    return [(i, j) for i, (_, j) in best.items()]


def _components(edges: Mapping[tuple[int, int], float], n_left: int) -> list[list[tuple[int, int]]]:
    """The edges split into connected groups; left position i is node i, right position j is node n_left + j."""
    parent: dict[int, int] = {}

    def find(x: int) -> int:
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for i, j in edges:
        a, b = find(i), find(n_left + j)
        if a != b:
            parent[max(a, b)] = min(a, b)
    groups: dict[int, list[tuple[int, int]]] = {}
    for pair in sorted(edges):
        groups.setdefault(find(pair[0]), []).append(pair)
    return list(groups.values())


def _optimal_component(pairs: Sequence[tuple[int, int]], weight: Mapping[tuple[int, int], float]) -> list[tuple[int, int]]:
    """Maximum-weight matching of one connected group of edges by successive shortest augmenting paths.

    Edge costs are -weight. Dijkstra runs from every free left node at once over reduced costs, which the potentials keep
    non-negative: a right node starts at minus its heaviest edge, every reached node then rises by its distance and every
    unreached one by the largest distance reached. Each augmentation adds one pair and lowers the total cost by the most any
    single path can, so the run stops at the first path that would raise it.
    """
    lefts = sorted({i for i, _ in pairs})
    rights = sorted({j for _, j in pairs})
    li = {v: k for k, v in enumerate(lefts)}
    ri = {v: k for k, v in enumerate(rights)}
    n, m = len(lefts), len(rights)
    adj: list[list[tuple[int, float]]] = [[] for _ in range(n)]
    for i, j in pairs:
        adj[li[i]].append((ri[j], weight[(i, j)]))
    pot_l = [0.0] * n
    pot_r = [0.0] * m
    for row in adj:
        for j, w in row:
            pot_r[j] = min(pot_r[j], -w)
    match_l = [-1] * n
    match_r = [-1] * m
    weight_r = [0.0] * m  # weight of the edge matched at each right node
    inf = math.inf
    for _ in range(min(n, m)):
        dist_l = [inf] * n
        dist_r = [inf] * m
        via = [-1] * m
        heap: list[tuple[float, int, int]] = []
        for i in range(n):
            if match_l[i] < 0:
                dist_l[i] = 0.0
                heap.append((0.0, 0, i))
        heapq.heapify(heap)
        while heap:
            d, side, v = heapq.heappop(heap)
            if side == 0:
                if d > dist_l[v]:
                    continue
                for j, w in adj[v]:
                    if match_l[v] == j:
                        continue
                    nd = d + max(0.0, -w + pot_l[v] - pot_r[j])
                    if nd < dist_r[j]:
                        dist_r[j] = nd
                        via[j] = v
                        heapq.heappush(heap, (nd, 1, j))
            else:
                if d > dist_r[v]:
                    continue
                i = match_r[v]
                if i >= 0:
                    nd = d + max(0.0, weight_r[v] + pot_r[v] - pot_l[i])
                    if nd < dist_l[i]:
                        dist_l[i] = nd
                        heapq.heappush(heap, (nd, 0, i))
        # A path from a free left node (potential 0) to free right node j costs dist_r[j] + pot_r[j].
        ends = [(dist_r[j] + pot_r[j], j) for j in range(m) if match_r[j] < 0 and dist_r[j] < inf]
        if not ends:
            break
        cost, end = min(ends)
        if cost > _MARGIN:
            break
        reached = [d for d in (*dist_l, *dist_r) if d < inf]
        top = max(reached)
        for i in range(n):
            pot_l[i] += dist_l[i] if dist_l[i] < inf else top
        for j in range(m):
            pot_r[j] += dist_r[j] if dist_r[j] < inf else top
        j = end
        while j >= 0:
            i = via[j]
            previous = match_l[i]
            match_l[i] = j
            match_r[j] = i
            weight_r[j] = weight[(lefts[i], rights[j])]
            j = previous
    return [(lefts[i], rights[j]) for i, j in enumerate(match_l) if j >= 0]


def assign(
    p_match: Mapping[tuple[int, int], float],
    match_above: float,
    *,
    one_to_one: bool = True,
    assignment: Assignment = "optimal",
) -> list[tuple[int, int]]:
    """Matched (left, right) positions, sorted, from P(match) per judged pair. Pairs missing from `p_match` are no edge."""
    if assignment not in ASSIGNMENTS:
        raise ValueError(f"assignment must be one of {ASSIGNMENTS}, not {assignment!r}")
    edges = {pair: p for pair, p in p_match.items() if p >= match_above}
    if not one_to_one:
        return sorted(_many_to_one(edges))
    if assignment == "greedy":
        return sorted(_greedy(edges))
    weight = {pair: p - match_above for pair, p in edges.items()}
    n_left = max((i for i, _ in edges), default=-1) + 1
    chosen: list[tuple[int, int]] = []
    for component in _components(edges, n_left):
        chosen.extend(_optimal_component(component, weight))
    return sorted(chosen)


def route_answers(
    n_left: int,
    n_right: int,
    key_of: Mapping[tuple[int, int], str],
    answers: Mapping[str, Answer],
    match_above: float,
    *,
    one_to_one: bool = True,
    assignment: Assignment = "optimal",
) -> tuple[list[tuple[int, int]], dict[tuple[int, int], float], tuple[int, ...], tuple[int, ...], int, tuple[int, ...]]:
    """Matched pairs, P(match) per answered pair, unmatched left and right positions, unjudged pairs, and failed left
    positions (offered pairs, none answered)."""
    p_match = {pair: answers[k].noul for pair, k in key_of.items() if k in answers}  # type: ignore[union-attr]
    pairs = assign(p_match, match_above, one_to_one=one_to_one, assignment=assignment)
    matched_left = {i for i, _ in pairs}
    matched_right = {j for _, j in pairs}
    offered = {i for i, _ in key_of}
    answered = {i for i, _ in p_match}
    return (
        pairs,
        p_match,
        tuple(i for i in range(n_left) if i not in matched_left),
        tuple(j for j in range(n_right) if j not in matched_right),
        n_left * n_right - len(p_match),
        tuple(sorted(offered - answered)),
    )


class Match(Generic[T, U]):
    """Knobs a plan may set: `neighbours` (needs a blocker; the one `fit` tunes) and `pack_size`. `match_above`, `one_to_one`
    and `assignment` are applied after the answers arrive, so changing them never changes what is asked."""

    plan: Plan | None

    def __init__(
        self,
        question: NoulQ,
        *,
        blocker: CrossBlocker | None = None,
        blocker_id: str | None = None,
        neighbours: int | None = None,
        match_above: float = 0.5,
        one_to_one: bool = True,
        assignment: Assignment = "optimal",
        pack_size: int = 25,
        render_left: Callable[[T], str] | None = None,
        render_right: Callable[[U], str] | None = None,
        name: str | None = None,
        version: int = 0,
        plan: Plan | None = None,
    ) -> None:
        """`blocker(left, right, neighbours)` is called once on both sets before any request is sent; without one every pair
        is judged. `blocker_id` fingerprints it so a plan fitted with a different one is refused. A blocker needs
        `neighbours` by the time the match runs, from here or from a plan."""
        if not isinstance(question, NoulQ):
            raise TypeError("Match requires a Noul question")
        if assignment not in ASSIGNMENTS:
            raise ValueError(f"assignment must be one of {ASSIGNMENTS}, not {assignment!r}")
        self.question = question
        self.blocker = blocker
        self.blocker_id = blocker_id
        self.match_above = match_above
        self.one_to_one = one_to_one
        self.assignment = assignment
        self._render_left = render_left
        self._render_right = render_right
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

    def _texts(self, left: Sequence[T], right: Sequence[U]) -> tuple[list[str], list[str]]:
        render_left = self._render_left or str
        render_right = self._render_right or str
        return [render_left(item) for item in left], [render_right(item) for item in right]

    def fit(
        self,
        left: Sequence[T],
        right: Sequence[U],
        executor: ExecutorLike,
        *,
        tolerance: float = DEFAULT_TOLERANCE,
        anchors: int = 100,
        max_neighbours: int = 50,
        seed: int = 0,
    ) -> Self:
        return run_blocking(
            lambda: self.fit_async(
                left, right, executor, tolerance=tolerance, anchors=anchors, max_neighbours=max_neighbours, seed=seed
            )
        )

    async def fit_async(
        self,
        left: Sequence[T],
        right: Sequence[U],
        executor: ExecutorLike,
        *,
        tolerance: float = DEFAULT_TOLERANCE,
        anchors: int = 100,
        max_neighbours: int = 50,
        seed: int = 0,
    ) -> Self:
        """Fit `neighbours` on all of both sets, calling the blocker once with k = `max_neighbours`."""
        if self.blocker is None:
            raise ValueError("fit needs a blocker: without one every pair is judged and there is nothing to tune")
        left, right = list(left), list(right)
        neighbours = await call_hook(self.blocker, left, right, max_neighbours)
        steps = self.fit_steps(
            left, right, neighbours, tolerance=tolerance, anchors=anchors, max_neighbours=max_neighbours, seed=seed
        )
        return await drive_async(steps, executor)

    def fit_steps(
        self,
        left: Sequence[T],
        right: Sequence[U],
        neighbour_lists: Sequence[Sequence[int]],
        *,
        tolerance: float = DEFAULT_TOLERANCE,
        anchors: int = 100,
        max_neighbours: int = 50,
        seed: int = 0,
    ) -> Algorithm[Self]:
        """Judge sampled left anchors against their right neighbours up to rank `max_neighbours` in one `fresh` round, then
        keep the smallest k that holds enough of the pairs judged a match.

        `neighbour_lists` is the blocker's output on both sets for k = `max_neighbours`. A rank is a slot in an anchor's list,
        so a repeat still takes its slot, as it would in a run; this assumes the blocker's first k entries for
        `max_neighbours` are what it returns for k. A pair whose judgment failed counts for no k.
        """
        if max_neighbours < 1:
            raise ValueError("max_neighbours must be at least 1")
        if anchors < 1:
            raise ValueError("anchors must be at least 1")
        n, m = len(left), len(right)
        if len(neighbour_lists) != n:
            raise ValueError(f"neighbours has {len(neighbour_lists)} entries for {n} left items")
        near = [list(row)[:max_neighbours] for row in neighbour_lists]
        rng = random.Random(seed)
        chosen_anchors = list(range(n)) if n <= anchors else sorted(rng.sample(range(n), anchors))

        ranked: list[list[tuple[int, tuple[int, int]]]] = []  # per anchor: (rank, pair), first slot of each pair only
        for a in chosen_anchors:
            row: list[tuple[int, tuple[int, int]]] = []
            seen: set[int] = set()
            for rank, j in enumerate(near[a], start=1):
                if not 0 <= j < m:
                    raise ValueError(f"neighbour {j} of left position {a} is out of range for {m} right items")
                if j not in seen:
                    seen.add(j)
                    row.append((rank, (a, j)))
            ranked.append(row)

        left_texts, right_texts = self._texts(left, right)
        audited = sorted({pair for row in ranked for _, pair in row})
        asks, key_of = build_asks(left_texts, right_texts, audited, self.question)
        model: str | None = None
        answers: Mapping[str, Answer] = {}
        if asks:
            audit = yield Round(asks, self.name, self.version, pack_size=self.pack_size, fresh=True)
            model, answers = audit.model, audit.answers
        p_match = {pair: answers[key_of[pair]].noul for pair in audited if key_of[pair] in answers}  # type: ignore[union-attr]

        ks = [k for k in LADDER if k < max_neighbours]
        full_pairs = len(candidate_pairs(n, m, near)) or 1
        cost = {k: len(candidate_pairs(n, m, [row[:k] for row in near])) / full_pairs for k in ks}
        match_above = self.match_above
        found = [
            {
                k: sum(1 for rank, pair in row if rank <= k and p_match.get(pair, 0.0) >= match_above)
                for k in (*ks, max_neighbours)
            }
            for row in ranked
        ]
        scope = (
            f"share of the pairs judged a match (P(match) >= {match_above}) within rank {max_neighbours} "
            f"on {len(chosen_anchors)} anchors"
        )
        unaudited = f"pairs beyond rank {max_neighbours} are not audited, so this is not recall of all pairs"

        evaluated: list[CandidateEstimate] = []
        if any(p >= self.match_above for p in p_match.values()):
            for k in ks:
                credit = [(row[k], row[max_neighbours]) for row in found]
                point, lower = _ratio_with_lower_bound(credit, rng)
                evaluated.append(
                    CandidateEstimate(
                        {"neighbours": k},
                        point,
                        lower,
                        cost[k],
                        f"{scope}, of which this share sits within rank {k}; {unaudited}",
                    )
                )
            reference = CandidateEstimate({"neighbours": max_neighbours}, 1.0, 1.0, 1.0, f"reference: {scope}; {unaudited}")
        else:
            reference = CandidateEstimate(
                {"neighbours": max_neighbours},
                1.0,
                1.0,
                1.0,
                f"the audit found no matches: no pair within rank {max_neighbours} of {len(chosen_anchors)} anchors was judged "
                f"a match (P(match) >= {self.match_above}), so there is nothing to estimate and the plan keeps {max_neighbours}",
            )
        chosen = next((c for c in evaluated if c.quality_lower is not None and c.quality_lower >= tolerance), reference)
        plan = Plan(
            primitive="match",
            knobs=dict(chosen.knobs),
            tolerance=tolerance,
            metric="recall_within_max_neighbours",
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

    def run(self, left: Iterable[T], right: Iterable[U], executor: ExecutorLike) -> MatchResult[T, U]:
        return run_blocking(lambda: self.run_async(left, right, executor))

    async def run_async(self, left: Iterable[T], right: Iterable[U], executor: ExecutorLike) -> MatchResult[T, U]:
        left, right = list(left), list(right)
        neighbours = None
        if self.blocker is not None:
            if self.neighbours is None:
                raise ValueError("a blocker needs `neighbours`, the number of right candidates per left item: pass it or fit")
            neighbours = await call_hook(self.blocker, left, right, int(self.neighbours))
        return await drive_async(self.run_steps(left, right, neighbours), executor)

    def run_steps(
        self, left: Sequence[T], right: Sequence[U], neighbours: Sequence[Sequence[int]] | None = None
    ) -> Algorithm[MatchResult[T, U]]:
        """The algorithm with no I/O. `neighbours` are the blocker's right candidates per left position, already computed;
        None judges every pair. With a plan, one question is asked first so the plan can be checked against the model that
        answers."""
        left_texts, right_texts = self._texts(left, right)
        asks, key_of = build_asks(left_texts, right_texts, candidate_pairs(len(left), len(right), neighbours), self.question)
        answers: dict[str, Answer] = {}
        usage = Usage()
        model: str | None = None
        rest = asks
        if self.plan is not None and asks:
            first = yield Round(asks[:1], self.name, self.version, pack_size=1)
            model, usage = first.model, usage + first.usage
            answers.update(first.answers)
            self.plan.check(model=model, question_digest=digest(self.question), shortlist_id=self.blocker_id, primitive="match")
            rest = asks[1:]
        if rest:
            result = yield Round(rest, self.name, self.version, pack_size=self.pack_size)
            model = model or result.model
            usage = usage + result.usage
            answers.update(result.answers)
        pairs, p_match, left_unmatched, right_unmatched, unjudged, failed = route_answers(
            len(left),
            len(right),
            key_of,
            answers,
            self.match_above,
            one_to_one=self.one_to_one,
            assignment=self.assignment,
        )
        return MatchResult(
            items=list(left),
            model=model,
            failed=failed,
            plan=self.plan,
            run=usage,
            right_items=list(right),
            pairs=tuple(pairs),
            p_match=p_match,
            left_unmatched=left_unmatched,
            right_unmatched=right_unmatched,
            unjudged_pairs=unjudged,
        )


def match(
    left: Iterable[T],
    right: Iterable[U],
    question: NoulQ,
    *,
    backend: ExecutorLike,
    blocker: CrossBlocker | None = None,
    blocker_id: str | None = None,
    neighbours: int | None = None,
    plan: Plan | Literal["auto"] | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
    match_above: float = 0.5,
    one_to_one: bool = True,
    assignment: Assignment = "optimal",
    pack_size: int = 25,
    render_left: Callable[[T], str] | None = None,
    render_right: Callable[[U], str] | None = None,
    name: str | None = None,
    version: int = 0,
    journal_path: str | Path | None = None,
    resume: bool = False,
) -> MatchResult[T, U]:
    """One-liner over `Match`. `plan="auto"` fits `neighbours` on all of both sets first (needs a blocker), then runs them.
    A `journal_path` gives the call its own executor (and its own concurrency limiter)."""
    runner = executor_for_call(backend, journal_path, resume, pack_size)
    left, right = list(left), list(right)
    try:
        matcher: Match[T, U] = Match(
            question,
            blocker=blocker,
            blocker_id=blocker_id,
            neighbours=neighbours,
            match_above=match_above,
            one_to_one=one_to_one,
            assignment=assignment,
            pack_size=pack_size,
            render_left=render_left,
            render_right=render_right,
            name=name,
            version=version,
            plan=plan if isinstance(plan, Plan) else None,
        )
        if plan == "auto":
            matcher = matcher.fit(left, right, runner, tolerance=tolerance)
        return matcher.run(left, right, runner)
    finally:
        if journal_path is not None:
            runner.close()  # type: ignore[union-attr]


__all__ = [
    "ASSIGNMENTS",
    "Assignment",
    "Match",
    "MatchResult",
    "assign",
    "build_asks",
    "candidate_pairs",
    "match",
    "route_answers",
]
