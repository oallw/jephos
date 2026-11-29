"""Minimize against a simulated noisy oracle: no public benchmark fits, so the oracle is a function with a known error rate.

The input is n lines, two of which (the "required" lines) are the only ones that matter: the oracle says the input still
misbehaves iff both are present, and with probability `noise` flips its answer (P(yes) 0.9 or 0.1), independently on every
judgment. Each cell runs jephos with 1, 3, 5 and 7 votes per judgment on the same inputs and oracle seeds, and a classic
sequential delta debugging run (one vote, so the same in every votes row) against the same oracle: the number of judgments
(cost), the number of sequential steps (latency: jephos judges a whole round at once), how often the result is exactly the two
required lines, and how often the confirmation round agrees. Result keys are `n=<lines>,noise=<rate>,votes=<votes>`.

Independent flips are the best case for votes: a real model asked the same question again, above all in the same request,
repeats its mistakes more often than chance would.

    uv run --group bench python bench/run.py run minimize-sim -- [--trials 50] [--votes 1 3 5 7]

Needs no API key.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections.abc import Callable

import anyio
from paths import RESULTS

from jephos import BackendExecutor
from jephos.backend.base import AskResult
from jephos.primitives.minimize import LineChunker, Minimize
from jephos.schema import Limits, NoulA, NoulQ

REQUIRED = ("REQ-a", "REQ-b")


class NoisyOracle:
    def __init__(self, noise: float, rng: random.Random) -> None:
        self.limits = Limits(max_in_flight=8)
        self.noise = noise
        self.rng = rng

    def test(self, text: str) -> bool:
        truth = all(r in text.split("\n") for r in REQUIRED)
        return truth != (self.rng.random() < self.noise)

    async def ask(self, state: object, questions: dict) -> AskResult:
        answers = {n: NoulA(noul=0.9 if self.test(q.instructions["item"]) else 0.1) for n, q in questions.items()}
        return AskResult(answers=answers, model="sim", request_id="r", input_tokens=0, output_tokens=0)


def ddmin(lines: list[str], test: Callable[[str], bool]) -> tuple[list[str], int]:
    """Classic sequential delta debugging; returns the reduced lines and the number of oracle calls."""
    calls = 0
    n = 2
    while len(lines) >= 2:
        size = max(1, len(lines) // n)
        chunks = [lines[i : i + size] for i in range(0, len(lines), size)]
        reduced = False
        for chunk in chunks:
            calls += 1
            if test("\n".join(chunk)):
                lines, n, reduced = chunk, 2, True
                break
        if not reduced:
            for i in range(len(chunks)):
                complement = [x for j, c in enumerate(chunks) if j != i for x in c]
                calls += 1
                if test("\n".join(complement)):
                    lines, n, reduced = complement, max(n - 1, 2), True
                    break
        if not reduced:
            if n >= len(lines):
                break
            n = min(len(lines), 2 * n)
    return lines, calls


async def trial(n: int, noise: float, votes: int, seed: int) -> dict:
    rng = random.Random(seed)
    lines = [f"line {i}" for i in range(n)]
    for marker, pos in zip(REQUIRED, rng.sample(range(n), 2), strict=True):
        lines[pos] = marker
    text = "\n".join(lines)

    oracle = NoisyOracle(noise, random.Random(seed + 1))
    question = NoulQ(instructions="Does this input still misbehave?")
    result = await Minimize(question, LineChunker(), votes=votes, pack_size=100).run_async(text, BackendExecutor(oracle))
    sequential = NoisyOracle(noise, random.Random(seed + 2))
    reduced, calls = ddmin(lines, sequential.test)
    return {
        "jephos_judgments": result.run.judgments,
        "jephos_steps": result.rounds,
        "jephos_exact": set(result.minimal.split("\n")) == set(REQUIRED),
        "jephos_confirmed": result.confirmed,
        "sequential_judgments": calls,
        "sequential_steps": calls,
        "sequential_exact": set(reduced) == set(REQUIRED),
    }


async def main_async(args: argparse.Namespace) -> dict:
    out: dict = {}
    for n in args.sizes:
        for noise in args.noise:
            for votes in args.votes:
                runs = [await trial(n, noise, votes, seed) for seed in range(args.trials)]
                out[f"n={n},noise={noise},votes={votes}"] = {
                    key: round(statistics.mean(r[key] for r in runs), 3) for key in runs[0]
                }
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--sizes", type=int, nargs="+", default=[64, 256, 1024])
    parser.add_argument("--noise", type=float, nargs="+", default=[0.0, 0.02, 0.05])
    parser.add_argument("--votes", type=int, nargs="+", default=[1, 3, 5, 7])
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = {"required_lines": len(REQUIRED), "trials": args.trials, "results": anyio.run(main_async, args)}
    (RESULTS / "minimize-sim.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
