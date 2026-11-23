"""Search against a simulated chooser: what does the beam buy, and what does it cost?

A balanced tree (8 children per node, 3 levels: 512 leaves, more than the 255 options one Choice may hold, so a flat Choice over
all leaves is not possible). Each item's true leaf is known. At every node the simulated model picks the child containing the
true leaf with probability 1 - error, otherwise a wrong child, with a runner-up probability that still favors the true child, as
a real model's probabilities would. Reports, per beam width and error rate: leaf accuracy, judgments per item and requests.

    uv run --group bench python bench/search_sim.py [--items 400]

Needs no API key.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics

import anyio
from clinc150_choice import HERE  # noqa: I001 - bench scripts run from their own directory

from jephos import BackendExecutor
from jephos.backend.base import AskResult
from jephos.primitives.search import Search
from jephos.schema import ChoiceA, ChoiceQ, Limits

BRANCH = 8
DEPTH = 3


class BalancedTree:
    def root(self) -> tuple[int, ...]:
        return ()

    def children(self, node: tuple[int, ...]) -> list[tuple[int, ...]]:
        return [] if len(node) == DEPTH else [(*node, i) for i in range(BRANCH)]

    def describe(self, node: tuple[int, ...]) -> str:
        return "-".join(map(str, node))

    def is_leaf(self, node: tuple[int, ...]) -> bool:
        return len(node) == DEPTH


class NoisyChooser:
    def __init__(self, error: float, rng: random.Random) -> None:
        self.limits = Limits(max_in_flight=8)
        self.error = error
        self.rng = rng

    async def ask(self, state: object, questions: dict) -> AskResult:
        answers = {}
        for name, question in questions.items():
            leaf = question.instructions["item"].removeprefix("item:")
            names = list(question.criteria)
            descriptions = {n: d for n, d in question.criteria.items()}
            true = next(
                n
                for n in names
                if leaf.startswith(descriptions[n]) and (len(leaf) == len(descriptions[n]) or leaf[len(descriptions[n])] == "-")
            )
            wrong = self.rng.choice([n for n in names if n != true])
            top = wrong if self.rng.random() < self.error else true
            if top == true:
                probabilities = {n: (0.85 if n == true else 0.15 / (len(names) - 1)) for n in names}
            else:
                probabilities = {n: (0.55 if n == wrong else 0.35 if n == true else 0.1 / (len(names) - 2)) for n in names}
            answers[name] = ChoiceA(choice=top, confidence=probabilities[top], probabilities=probabilities)
        return AskResult(answers=answers, model="sim", request_id="r", input_tokens=0, output_tokens=0)


async def run(beam: int, error: float, items: list[str], seed: int) -> dict:
    result = await Search(
        BalancedTree(), ChoiceQ(instructions="Which child contains the item?", criteria={}), beam=beam
    ).run_async(items, BackendExecutor(NoisyChooser(error, random.Random(seed))))
    truth = [tuple(int(x) for x in item.removeprefix("item:").split("-")) for item in items]
    correct = statistics.mean(leaf == t for leaf, t in zip(result.leaves, truth, strict=True))
    return {
        "leaf_accuracy": round(correct, 3),
        "judgments_per_item": round(result.run.judgments / len(items), 2),
        "requests": result.run.requests,
    }


async def main_async(args: argparse.Namespace) -> dict:
    rng = random.Random(0)
    items = [f"item:{'-'.join(str(rng.randrange(BRANCH)) for _ in range(DEPTH))}" for _ in range(args.items)]
    return {f"error={error},beam={beam}": await run(beam, error, items, seed=1) for error in args.errors for beam in args.beams}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--items", type=int, default=400)
    parser.add_argument("--errors", type=float, nargs="+", default=[0.05, 0.10, 0.20])
    parser.add_argument("--beams", type=int, nargs="+", default=[1, 2, 3])
    args = parser.parse_args()
    summary = {"leaves": BRANCH**DEPTH, "items": args.items, "results": anyio.run(main_async, args)}
    (HERE / "results" / "search-sim.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
