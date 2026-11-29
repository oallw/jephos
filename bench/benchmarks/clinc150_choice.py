"""CLINC150 intent labeling as one Choice over 150 options.

Measures accuracy and cost of Choice-over-150, sensitivity to option order, and whether an abstention threshold fitted on a
calibration sample transfers to held-out items, as a function of the calibration sample size. Out-of-scope utterances count as
errors unless the model abstains.

    uv run --group bench python bench/run.py run clinc150-choice -- [--test 5500] [--cal 400] [--max-usd 0.25]

Needs TYPESAFE_API_KEY. Judgments are journaled under bench/.cache and an interrupted or capped run resumes where it stopped;
items are ordered by a seeded shuffle, so the answered items are always a uniform sample of the test split.
"""

from __future__ import annotations

import argparse
import json
import random

import anyio
from common import CACHE, RunReport, choice_asks, resumable_run
from datasets import load_dataset
from metrics import brier, calibration_sweep, expected_calibration_error
from paths import RESULTS

from jephos.schema import ChoiceA, ChoiceQ

DATASET = "clinc/clinc_oos"
CONFIG = "plus"
REVISION = "155b9c710419136e17307b80d0a13e68cd46b4ec"
QUESTION = "Which intent does this user utterance express?"
TARGETS = (0.90, 0.95, 0.98)
CAL_SIZES = (25, 50, 100, 200, 400)


def load_splits(seed: int) -> tuple[list[tuple[str, str]], list[tuple[str, str]], list[str]]:
    """Seeded permutations of the test and validation splits as (utterance, gold intent), plus the 150 intent names."""
    ds = load_dataset(DATASET, CONFIG, revision=REVISION)
    names = ds["test"].features["intent"].names
    rng = random.Random(seed)

    def permuted(split: str) -> list[tuple[str, str]]:
        order = list(range(len(ds[split])))
        rng.shuffle(order)
        return [(ds[split][i]["text"], names[ds[split][i]["intent"]]) for i in order]

    return permuted("test"), permuted("validation"), [n for n in names if n != "oos"]


async def ask_all(
    texts: list[str], intents: list[str], tag: str, max_usd: float, pack_size: int
) -> tuple[dict[str, ChoiceA], RunReport]:
    question = ChoiceQ(instructions=QUESTION, criteria={name: None for name in intents})
    asks, groups = choice_asks(texts, question)
    report = await resumable_run(
        asks, journal=CACHE / f"clinc150-{tag}.jsonl", name=f"clinc150-{tag}", pack_size=pack_size, max_usd=max_usd
    )
    by_text = {text: report.answers[k] for k, group in groups.items() for text in group if k in report.answers}
    return by_text, report


def score(sample: list[tuple[str, str]], answers: dict[str, ChoiceA]) -> tuple[list[float], list[bool]]:
    """Confidence and correctness for the sampled items that were answered. An oos gold is never an intent name."""
    pairs = [(answers[t].confidence, answers[t].choice == g) for t, g in sample if t in answers]
    return [c for c, _ in pairs], [ok for _, ok in pairs]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--test", type=int, default=5500)
    parser.add_argument("--cal", type=int, default=400)
    parser.add_argument("--shuffle-test", type=int, default=300, help="test items re-asked with shuffled option order")
    parser.add_argument(
        "--cal-source", choices=("test", "validation"), default="test", help="split the calibration sample comes from"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-usd", type=float, default=0.25, help="cap on the base journal's total spend")
    parser.add_argument("--max-usd-shuffled", type=float, default=0.03)
    parser.add_argument("--pack-size", type=int, default=5)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    test_all, cal_all, intents = load_splits(args.seed)
    if args.cal_source == "test":
        cal, test = test_all[: args.cal], test_all[args.cal : args.cal + args.test]
    else:
        cal, test = cal_all[: args.cal], test_all[: args.test]
    shuffled = intents[:]
    random.Random(args.seed + 1).shuffle(shuffled)

    async def go() -> tuple:
        base = await ask_all([t for t, _ in cal + test], intents, "base", args.max_usd, args.pack_size)
        shuf = await ask_all(
            [t for t, _ in test[: args.shuffle_test]], shuffled, "shuffled", args.max_usd_shuffled, args.pack_size
        )
        return base, shuf

    (base, base_report), (shuf, shuf_report) = anyio.run(go)

    test_conf, test_ok = score(test, base)
    cal_pool = [(t, g) for t, g in cal if t in base]
    in_scope = [g != "oos" for t, g in test if t in base]
    top1_in_scope = sum(o for o, s in zip(test_ok, in_scope, strict=True) if s) / max(1, sum(in_scope))

    summary: dict = {
        "dataset": f"{DATASET}/{CONFIG}@{REVISION}",
        "seed": args.seed,
        "cal_source": args.cal_source,
        "n_test_answered": len(test_conf),
        "n_test_requested": len(test),
        "n_cal_answered": len(cal_pool),
        "oos_fraction_test": round(1 - sum(in_scope) / max(1, len(in_scope)), 3),
        "top1_accuracy_in_scope": round(top1_in_scope, 3),
        "ece_test": round(expected_calibration_error(test_conf, test_ok), 3),
        "brier_test": round(brier(test_conf, test_ok), 3),
        "base_run": {
            "spent_usd": base_report.spent_usd,
            "reused": base_report.reused,
            "asked": base_report.asked,
            "stopped": base_report.stopped,
        },
        "shuffled_run": {"spent_usd": shuf_report.spent_usd, "stopped": shuf_report.stopped},
    }

    both = [(t, g) for t, g in test[: args.shuffle_test] if t in base and t in shuf]
    summary["option_order"] = {
        "n": len(both),
        "top1_agreement": round(sum(base[t].choice == shuf[t].choice for t, _ in both) / max(1, len(both)), 3),
        "accuracy_base_order": round(sum(base[t].choice == g for t, g in both) / max(1, len(both)), 3),
        "accuracy_shuffled_order": round(sum(shuf[t].choice == g for t, g in both) / max(1, len(both)), 3),
    }

    cal_conf, cal_ok = score(cal_pool, base)
    summary["by_target_precision"] = calibration_sweep(
        (cal_conf, cal_ok), (test_conf, test_ok), TARGETS, CAL_SIZES, random.Random(args.seed + 2)
    )

    suffix = "" if args.cal_source == "test" else "-validation-cal"
    out = RESULTS / f"clinc150-choice{suffix}.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
