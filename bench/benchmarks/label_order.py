"""CLINC150 option order: does one Choice over all 150 intents pick the same intent when the options are reordered?

Every utterance is asked the label benchmarks' brute-force question (one Choice over all 150 intents, 25 utterances per
request) in the original option order twice, `orig_a` and `orig_b`, and in K shuffled orders, `shuffle_1..K`. The second
original-order run is the repeat baseline: it differs from the first only by the model's own run-to-run noise, so a shuffled run
shows an order effect only where it moves further from `orig_a` than `orig_b` does. Each shuffled run gives every utterance its
own permutation of the options (fixed by the utterance text, the run number and the seed), so the result does not hang on one
permutation's quirks.

Per run: accuracy on the in-scope utterances, cost and tokens. Per pair (`orig_b` and each shuffle against `orig_a`): the paired
accuracy difference with a 95% bootstrap interval over utterances, the share of utterances given the same intent, and the
discordant counts with the exact McNemar p. Out-of-scope utterances count towards the same-pick share only. Every utterance's
pick and confidence per run go to the `.items.json.gz` sidecar.

    uv run --group bench python bench/run.py run label-order -- [--n 300] [--shuffles 2]
        [--seed 1 --vendor openrouter --model liquid/d1.2-ultra --price-per-mtok 0.042]

Needs TYPESAFE_API_KEY (or the vendor's key). Spend-capped over all runs together. Nothing is journaled, so every run, the
repeat included, sends its own requests. Writes results/runs/label-order.<model>.seed<k>.json, with failures under `errors`;
the runs are asked in the order above, and when the cap stops one, the runs before it are kept.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import statistics

import anyio
from clinc150_choice import CONFIG as DATASET_CONFIG
from clinc150_choice import DATASET, QUESTION, REVISION, load_splits
from paired import exact_mcnemar_p, paired_difference
from runs import add_model_args, make_backend, model_id, out_path, run_cost, write_items

from jephos import BackendExecutor, FatalBackendError
from jephos.algorithm import ExecutorLike, Round, executor_for
from jephos.primitives.label import build_asks
from jephos.schema import ChoiceA, ChoiceQ

BENCH = "label-order"
REPEAT = "orig_b"
BASE = "orig_a"


def option_order(intents: list[str], text: str, run: int, seed: int) -> list[str]:
    """The options as given for run 0; otherwise a pseudo-random permutation fixed per utterance, run number and seed."""
    order = list(intents)
    if run:
        random.Random(f"{seed}:{hashlib.sha256(text.encode('utf-8')).hexdigest()}:{run}").shuffle(order)
    return order


def run_plan(shuffles: int) -> list[tuple[str, int]]:
    """(run name, shuffle number) in the order the runs are asked; both original-order runs come first."""
    return [(BASE, 0), (REPEAT, 0), *((f"shuffle_{k}", k) for k in range(1, shuffles + 1))]


def sample(test: list[tuple[str, str]], n: int) -> list[tuple[str, str]]:
    """The first n distinct utterances of the seeded test permutation, with their gold intent."""
    chosen: dict[str, str] = {}
    for text, gold in test:
        if len(chosen) == n:
            break
        chosen.setdefault(text, gold)
    return list(chosen.items())


def asks_for(items: list[tuple[str, str]], intents: list[str], run: int, seed: int) -> list:
    """The brute force's ask per utterance (the item in the question, every intent an option), options in this run's order."""
    asks = []
    for i, (text, _) in enumerate(items):
        question = ChoiceQ(instructions=QUESTION, criteria={name: None for name in option_order(intents, text, run, seed)})
        asks += build_asks([f"u{i}"], {f"u{i}": text}, question)
    return asks


def compare(items: list[tuple[str, str]], a: list[str | None], b: list[str | None]) -> dict:
    """Run b against run a over the utterances both answered."""
    both = [i for i in range(len(items)) if a[i] is not None and b[i] is not None]
    in_scope = [i for i in both if items[i][1] != "oos"]
    right_a = [a[i] == items[i][1] for i in in_scope]
    right_b = [b[i] == items[i][1] for i in in_scope]
    only_a = sum(x and not y for x, y in zip(right_a, right_b, strict=True))
    only_b = sum(y and not x for x, y in zip(right_a, right_b, strict=True))
    interval = None
    if len(in_scope) >= 2:
        interval = paired_difference(
            [float(y) for y in right_b], [float(x) for x in right_a], clusters=[items[i][0] for i in in_scope]
        ).rounded(4)
    return {
        "n_both_answered": len(both),
        "same_pick": round(statistics.mean(a[i] == b[i] for i in both), 4) if both else None,
        "n_in_scope": len(in_scope),
        "accuracy_a": round(statistics.mean(right_a), 4) if in_scope else None,
        "accuracy_b": round(statistics.mean(right_b), 4) if in_scope else None,
        "accuracy_b_minus_a_mean_ci95": interval,
        "only_a_right": only_a,
        "only_b_right": only_b,
        "mcnemar_exact_p": round(exact_mcnemar_p(only_a, only_b), 4),
    }


async def measure(
    items: list[tuple[str, str]],
    intents: list[str],
    executor: ExecutorLike,
    *,
    shuffles: int,
    seed: int,
    pack_size: int,
    price_per_mtok: float,
) -> dict:
    """Ask every run in turn and score it; `errors` names the runs that failed or were not reached."""
    runner = executor_for(executor)
    runs: dict[str, dict] = {}
    picks: dict[str, list[str | None]] = {}
    confidences: dict[str, list[float | None]] = {}
    errors: dict[str, str] = {}
    stopped: str | None = None
    in_scope = [i for i, (_, gold) in enumerate(items) if gold != "oos"]
    for name, run in run_plan(shuffles):
        if stopped:
            errors[name] = f"not run: {stopped}"
            continue
        try:
            result = await runner.run(Round(asks_for(items, intents, run, seed), pack_size=pack_size))
        except FatalBackendError as error:
            stopped = f"{type(error).__name__}: {str(error)[:300]}"
            errors[name] = stopped
            continue
        except Exception as error:  # noqa: BLE001 - a vendor failure is a result of the run, recorded rather than hidden
            errors[name] = f"{type(error).__name__}: {str(error)[:300]}"
            continue
        answers = [result.answers.get(f"u{i}") for i in range(len(items))]
        picks[name] = [a.choice if isinstance(a, ChoiceA) else None for a in answers]
        confidences[name] = [round(a.confidence, 4) if isinstance(a, ChoiceA) else None for a in answers]
        if result.failed:
            errors[name] = f"{len(result.failed)} of {len(items)} utterances failed (left out of the comparisons)"
        answered_in_scope = [i for i in in_scope if picks[name][i] is not None]
        usage = result.usage
        runs[name] = {
            "accuracy_in_scope": (
                round(statistics.mean(picks[name][i] == items[i][1] for i in answered_in_scope), 4) if answered_in_scope else None
            ),
            "answered": sum(p is not None for p in picks[name]),
            "failed": len(result.failed),
            "requests": usage.requests,
            "input_tokens": usage.input_tokens,
            "cost_usd": round(run_cost(usage.input_tokens, usage.cost, price_per_mtok), 5),
            "wall_time_s": round(usage.wall_time, 1),
        }
    comparisons = {
        f"{name}_vs_{BASE}": compare(items, picks[BASE], picks[name]) for name in picks if name != BASE and BASE in picks
    }
    return {"runs": runs, "comparisons": comparisons, "errors": errors, "picks": picks, "confidences": confidences}


async def main_async(args: argparse.Namespace) -> tuple[dict, dict]:
    """The summary and the per-utterance sidecar data."""
    test, _, intents = load_splits(args.seed)
    items = sample(test, args.n)
    backend = make_backend(args)
    measured = await measure(
        items,
        intents,
        BackendExecutor(backend),
        shuffles=args.shuffles,
        seed=args.seed,
        pack_size=args.pack_size,
        price_per_mtok=args.price_per_mtok,
    )
    summary = {
        "dataset": f"{DATASET}/{DATASET_CONFIG}@{REVISION}",
        "model": model_id(args),
        "vendor": args.vendor,
        "seed": args.seed,
        "price_per_mtok": args.price_per_mtok,
        "max_in_flight": backend.limits.max_in_flight,
        "n_items": len(items),
        "n_in_scope": sum(gold != "oos" for _, gold in items),
        "n_options": len(intents),
        "pack_size": args.pack_size,
        "shuffles": args.shuffles,
        "option_order": "per utterance",
        "runs": measured["runs"],
        "comparisons": measured["comparisons"],
        "errors": measured["errors"],
        "spent_usd_estimate": round(backend.spent, 4),
    }
    per_item = {
        "text": [t for t, _ in items],
        "gold": [g for _, g in items],
        "pick": measured["picks"],
        "confidence": measured["confidences"],
    }
    return summary, per_item


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=300, help="utterances, the first distinct ones of the seeded test permutation")
    parser.add_argument("--shuffles", type=int, default=2, help="runs with the options in a pseudo-random order per utterance")
    parser.add_argument("--pack-size", type=int, default=25)
    add_model_args(parser)
    parser.add_argument("--max-usd", type=float, default=0.08, help="cap on the spend of all runs together")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary, per_item = anyio.run(main_async, args)
    path = out_path(args, BENCH, False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    write_items(path, per_item)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
