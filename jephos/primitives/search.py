"""search: navigation. Walk a tree to the right leaf for each item.

Typical uses: routing an issue through a component hierarchy to its owning module, finding the matching entry in a taxonomy too
large for one Choice, placing a file in a nested category scheme. (A flat, closed set of outcomes small enough for one Choice is
`label`, not `search`.)

One form: at each level, one Choice per live node picks among that node's children (each option shows `tree.describe(child)`).
A path's score is the product of the probabilities its picks got, and `beam` keeps that many best-scoring paths alive per item,
so one wrong early pick need not lose the item. A path that reaches a leaf is carried unchanged; an item is done when every path
in its beam ends in a leaf, and its answer is the best-scoring one.

`beam` is the knob `fit` tunes. It runs the slice at the widest beam (4, or the most children any node has when that is fewer)
as the reference and at every narrower beam, and estimates the share of items whose leaf agrees with the reference's (items the
reference failed are left out). That is agreement, not accuracy kept: the widest beam is the best reference available without
labels, not ground truth, and a narrower beam that finds a better leaf counts against itself. The smallest beam whose bootstrap
lower bound reaches the tolerance is chosen; when none does, the plan keeps the reference beam.

Naive approach: a flat Choice over every leaf per item, which does not fit in one request once there are more leaves than
options allowed, and costs accuracy as options grow; or walking each item down on its own, one request per level per item.
`Search` instead:

- descends every item in lockstep, so a level is one round and every item's questions at that level pack together;
- deduplicates identical (item, node) questions: items with the same text share the questions they reach;
- isolates a failing question through split-on-failure: only the path that asked it is dropped.

`build_asks` and `route_answers` are one level's transformations (live paths to questions, answers to the next beam), kept as
their own functions: a caller with their own scheduling can reuse them without a backend. Neither does I/O.
"""

from __future__ import annotations

import copy
import hashlib
import random
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Generic, Literal, NamedTuple, Protocol, Self, TypeVar

from jephos.algorithm import Algorithm, ExecutorLike, Round, Usage, drive_async, executor_for, gather
from jephos.orchestration.runner import Ask
from jephos.plan import DEFAULT_TOLERANCE, CandidateEstimate, Plan, current_version
from jephos.primitives._common import executor_for_call, run_blocking
from jephos.results import Result
from jephos.schema import Answer, ChoiceA, ChoiceQ, Limits, digest

T = TypeVar("T")
Node = TypeVar("Node")
REFERENCE_BEAM = 4
BOOTSTRAPS = 1000


class Tree(Protocol[Node]):
    """A hierarchy of options. Nodes are whatever the caller uses, but must be hashable: jephos keys questions by node."""

    def root(self) -> Node: ...

    def children(self, node: Node) -> Sequence[Node]: ...

    def describe(self, node: Node) -> str:
        """The text a Choice option shows for this node."""
        ...

    def is_leaf(self, node: Node) -> bool: ...


class SearchPath(NamedTuple, Generic[Node]):
    """One path in an item's beam, from the root."""

    nodes: tuple[Node, ...]
    score: float  # product of the probabilities each pick got
    picks: tuple[float, ...]  # the probability each pick got, one per level below the root


@dataclass(frozen=True)
class SearchResult(Result[T], Generic[T, Node]):
    leaves: Sequence[Node | None]  # per input position; None where every path's judgment failed
    paths: Sequence[Sequence[Node] | None]  # root to leaf
    level_confidences: Sequence[Sequence[float] | None]  # the probability each pick on the path got, one per level

    @property
    def assignments(self) -> list[tuple[T, Node]]:
        """(item, leaf) for every position that reached one."""
        return [(self.items[i], leaf) for i, leaf in enumerate(self.leaves) if leaf is not None]


def _ask_key(text: str, node_index: int) -> str:
    return hashlib.sha256(f"{node_index}\x00{text}".encode()).hexdigest()


def build_asks(
    texts: Sequence[str],
    beams: Sequence[Sequence[SearchPath[Node]]],
    tree: Tree[Node],
    question: ChoiceQ,
    node_ids: dict[Node, int],
    max_options: int,
) -> list[Ask]:
    """One Choice per distinct (item text, live node) across every item's beam, its options `c0..` describing the node's
    children in order. `node_ids` numbers nodes as they are first seen and is updated in place."""
    asks: dict[str, Ask] = {}
    for text, beam in zip(texts, beams, strict=True):
        for path in beam:
            node = path.nodes[-1]
            if tree.is_leaf(node):
                continue
            k = _ask_key(text, node_ids.setdefault(node, len(node_ids)))
            if k in asks:
                continue
            children = tree.children(node)
            if not children:
                raise ValueError(f"node {node!r} is not a leaf but has no children")
            if len(children) > max_options:
                raise ValueError(f"node {node!r} has {len(children)} children; one Choice holds at most {max_options}")
            payload = {"question": question.instructions, "item": text}
            criteria = {f"c{n}": tree.describe(child) for n, child in enumerate(children)}
            asks[k] = Ask(key=k, question=ChoiceQ(instructions=payload, criteria=criteria))
    return list(asks.values())


def route_answers(
    texts: Sequence[str],
    beams: Sequence[Sequence[SearchPath[Node]]],
    tree: Tree[Node],
    node_ids: Mapping[Node, int],
    answers: Mapping[str, Answer],
    beam: int,
) -> list[list[SearchPath[Node]]]:
    """Each item's next beam: leaf paths carried, live paths extended by every child, the best `beam` kept (ties keep the
    earlier path, then the earlier child). A live path whose question failed is dropped."""
    out: list[list[SearchPath[Node]]] = []
    for text, paths in zip(texts, beams, strict=True):
        grown: list[SearchPath[Node]] = []
        for path in paths:
            node = path.nodes[-1]
            if tree.is_leaf(node):
                grown.append(path)
                continue
            answer = answers.get(_ask_key(text, node_ids[node]))
            if not isinstance(answer, ChoiceA):
                continue
            for n, child in enumerate(tree.children(node)):
                p = answer.probabilities.get(f"c{n}", 0.0)
                grown.append(SearchPath((*path.nodes, child), path.score * p, (*path.picks, p)))
        out.append(sorted(grown, key=lambda p: -p.score)[:beam])
    return out


def _fresh(steps: Algorithm[T]) -> Algorithm[T]:
    """`steps` with every round it yields marked `fresh`."""
    try:
        step = next(steps)
        while True:
            marked = replace(step, fresh=True) if isinstance(step, Round) else [replace(r, fresh=True) for r in step]
            step = steps.send((yield marked))
    except StopIteration as done:
        return done.value
    finally:
        steps.close()


class Search(Generic[T, Node]):
    """Knobs a plan may set: `beam`."""

    plan: Plan | None

    def __init__(
        self,
        tree: Tree[Node],
        question: ChoiceQ,
        *,
        beam: int = 1,
        pack_size: int = 25,
        render: Callable[[T], str] | None = None,
        name: str | None = None,
        version: int = 0,
        plan: Plan | None = None,
    ) -> None:
        if not isinstance(question, ChoiceQ):
            raise TypeError("Search requires a Choice question")
        if question.criteria:
            raise ValueError("a Search question must have empty criteria: Search builds them from the tree")
        self.tree = tree
        self.question = question
        self.plan = plan
        self.beam = int(plan.knobs["beam"]) if plan is not None and "beam" in plan.knobs else beam
        if self.beam < 1:
            raise ValueError("beam must be at least 1")
        self.pack_size = pack_size
        self._render = render
        self.name = name
        self.version = version

    def with_plan(self, plan: Plan) -> Self:
        clone = copy.copy(self)
        clone.plan = plan
        if "beam" in plan.knobs:
            clone.beam = int(plan.knobs["beam"])
        return clone

    def fit(self, sample: Sequence[T], executor: ExecutorLike, *, tolerance: float = DEFAULT_TOLERANCE, seed: int = 0) -> Self:
        return run_blocking(lambda: self.fit_async(sample, executor, tolerance=tolerance, seed=seed))

    async def fit_async(
        self, sample: Sequence[T], executor: ExecutorLike, *, tolerance: float = DEFAULT_TOLERANCE, seed: int = 0
    ) -> Self:
        limits = executor_for(executor).limits
        return await drive_async(self.fit_steps(list(sample), limits, tolerance=tolerance, seed=seed), executor)

    def _widest_fan_out(self) -> int:
        """The most children any node has, stopping as soon as it reaches the reference beam."""
        widest, stack, seen = 1, [self.tree.root()], set()
        while stack and widest < REFERENCE_BEAM:
            node = stack.pop()
            if node in seen or self.tree.is_leaf(node):
                continue
            seen.add(node)
            children = self.tree.children(node)
            widest = max(widest, len(children))
            stack.extend(children)
        return min(widest, REFERENCE_BEAM)

    def fit_steps(
        self, sample: Sequence[T], limits: Limits | None = None, *, tolerance: float = DEFAULT_TOLERANCE, seed: int = 0
    ) -> Algorithm[Self]:
        """Run the slice at the reference beam and every narrower one side by side, then keep the smallest that agrees.

        Each beam is its own run, so the model's sampling noise on the questions they share also lowers agreement. Every round
        is `fresh`, so a resumed journal cannot answer one beam's questions with another's answers.
        """
        sample = list(sample)
        reference_beam = self._widest_fan_out()
        beams = list(range(1, reference_beam + 1))
        runs = [copy.copy(self) for _ in beams]
        for run, b in zip(runs, beams, strict=True):
            run.plan, run.beam = None, b
        results: list[SearchResult[T, Node]] = yield from gather(*(_fresh(run.run_steps(sample, limits)) for run in runs))
        *narrower, reference = results

        usable = [i for i, leaf in enumerate(reference.leaves) if leaf is not None]
        if len(usable) < 2:
            raise ValueError("fit could not get reference answers for enough of the sample")
        ref_cost = reference.run.input_tokens or reference.run.judgments or 1
        rng = random.Random(seed)
        evaluated: list[CandidateEstimate] = []
        for b, result in zip(beams[:-1], narrower, strict=True):
            agree = {i: 1.0 if result.leaves[i] == reference.leaves[i] else 0.0 for i in usable}
            point = sum(agree.values()) / len(usable)
            shares = sorted(sum(agree[i] for i in rng.choices(usable, k=len(usable))) / len(usable) for _ in range(BOOTSTRAPS))
            cost = (result.run.input_tokens if reference.run.input_tokens else result.run.judgments) / ref_cost
            evaluated.append(CandidateEstimate({"beam": b}, point, shares[int(0.05 * BOOTSTRAPS)], cost))

        chosen = next((c for c in evaluated if c.quality_lower is not None and c.quality_lower >= tolerance), None)
        if chosen is None:
            knobs = {"beam": reference_beam}
            quality, lower, cost = 1.0, 1.0, 1.0
        else:
            knobs = dict(chosen.knobs)
            quality, lower, cost = chosen.quality_kept, chosen.quality_lower or 0.0, chosen.cost_ratio or 1.0
        reference_estimate = CandidateEstimate({"beam": reference_beam}, 1.0, 1.0, 1.0, "reference: the widest beam")
        plan = Plan(
            primitive="search",
            knobs=knobs,
            tolerance=tolerance,
            metric="agreement_with_widest_beam",
            quality_kept=quality,
            quality_lower=lower,
            cost_ratio=cost,
            model=reference.model or next((r.model for r in narrower if r.model is not None), None),
            question_digest=digest(self.question),
            shortlist_id=None,
            sample_size=len(usable),
            seed=seed,
            candidates=(*evaluated, reference_estimate),
            jephos_version=current_version(),
        )
        return self.with_plan(plan)

    def run(self, items: Iterable[T], executor: ExecutorLike) -> SearchResult[T, Node]:
        return run_blocking(lambda: self.run_async(items, executor))

    async def run_async(self, items: Iterable[T], executor: ExecutorLike) -> SearchResult[T, Node]:
        limits = executor_for(executor).limits
        return await drive_async(self.run_steps(list(items), limits), executor)

    def run_steps(self, items: Sequence[T], limits: Limits | None = None) -> Algorithm[SearchResult[T, Node]]:
        """The algorithm with no I/O: one round per tree level. `limits` caps the children one node may have (default: the
        library default). With a plan, it is checked against the model that answered the first level."""
        max_options = (limits or Limits()).max_options
        render = self._render or str
        texts = [render(item) for item in items]
        root = self.tree.root()
        beams: list[list[SearchPath[Node]]] = [[SearchPath((root,), 1.0, ())] for _ in items]
        node_ids: dict[Node, int] = {}
        usage = Usage()
        model: str | None = None
        while True:
            asks = build_asks(texts, beams, self.tree, self.question, node_ids, max_options)
            if not asks:
                break
            result = yield Round(asks, self.name, self.version, pack_size=self.pack_size)
            if self.plan is not None and model is None and result.model is not None:
                self.plan.check(model=result.model, question_digest=digest(self.question), primitive="search")
            model = model or result.model
            usage = usage + result.usage
            beams = route_answers(texts, beams, self.tree, node_ids, result.answers, self.beam)

        best = [beam[0] if beam else None for beam in beams]
        return SearchResult(
            items=list(items),
            model=model,
            failed=tuple(i for i, path in enumerate(best) if path is None),
            plan=self.plan,
            run=usage,
            leaves=[path.nodes[-1] if path else None for path in best],
            paths=[list(path.nodes) if path else None for path in best],
            level_confidences=[list(path.picks) if path else None for path in best],
        )


def search(
    items: Iterable[T],
    tree: Tree[Node],
    question: ChoiceQ,
    *,
    backend: ExecutorLike,
    beam: int = 1,
    plan: Plan | Literal["auto"] | None = None,
    tolerance: float = DEFAULT_TOLERANCE,
    fit_on: int = 200,
    pack_size: int = 25,
    render: Callable[[T], str] | None = None,
    name: str | None = None,
    version: int = 0,
    journal_path: str | Path | None = None,
    resume: bool = False,
) -> SearchResult[T, Node]:
    """One-liner over `Search`. `plan="auto"` fits the beam on the first `fit_on` items first, then runs all of them.
    A `journal_path` gives the call its own executor (and its own concurrency limiter); `resume=True` answers from that
    journal what it already holds instead of asking again (a fit is always asked anew)."""
    runner = executor_for_call(backend, journal_path, resume, pack_size)
    items = list(items)
    try:
        searcher = Search(
            tree,
            question,
            beam=beam,
            pack_size=pack_size,
            render=render,
            name=name,
            version=version,
            plan=plan if isinstance(plan, Plan) else None,
        )
        if plan == "auto":
            searcher = searcher.fit(items[:fit_on], runner, tolerance=tolerance)
        return searcher.run(items, runner)
    finally:
        if journal_path is not None:
            runner.close()  # type: ignore[union-attr]


__all__ = ["Search", "SearchPath", "SearchResult", "Tree", "build_asks", "route_answers", "search"]
