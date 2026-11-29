"""Match on Abt-Buy: line up product listings from two shops, judging every pair against judging only near neighbours.

Left records (Abt) are matched one-to-one against a right side (Buy) that holds every partner plus distractors. Brute force judges
every left x right pair; the reshapes judge only each left record's k nearest right records by text embedding (the caller's
cross-set blocker, not part of jephos) or the neighbour count `Match.fit` chooses on a slice of anchors. Reports precision, recall
and F1 of the matched pairs against the gold matches, pairs judged, requests, input tokens, cost and wall time. Assignment
variants (optimal one-to-one, greedy one-to-one, many-to-one) are compared offline on the brute force's pair probabilities.

    uv run --group bench python bench/run.py run match-abtbuy -- [--left 100] [--extra 100]
    uv run --group bench python bench/run.py run match-abtbuy -- --left 60 --extra 40
        --vendor openrouter --model liquid/d1.2-ultra

Needs TYPESAFE_API_KEY (or the vendor's key). Spend-capped. The default run (Jev, seed 0, 100 x 200) writes
results/match-abtbuy.json;
any other model, seed or size writes results/runs/match-abtbuy.<model>.seed<k>.json. The data is downloaded at runtime (see
entity_match.py for its source and licence).
"""

from __future__ import annotations

import argparse
import json
import time

import anyio
from entity_match import nearest, sample
from runs import add_model_args, is_primary, make_backend, model_id, out_path, run_cost

from jephos import BackendExecutor
from jephos.algorithm import Usage
from jephos.primitives.match import Match, assign
from jephos.schema import NoulQ

QUESTION = "Do these two product listings describe the same product?"
KS = (1, 3, 5, 10)
PACK_SIZE = 50
DEFAULT_LEFT = 100
MAX_K = 20


def prf(pairs: list[tuple[int, int]], gold: set[tuple[int, int]]) -> dict:
    found = set(pairs)
    tp = len(found & gold)
    precision = tp / len(found) if found else 0.0
    recall = tp / len(gold) if gold else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "matched": len(found),
        "true_matches": tp,
    }


def usage(u: Usage, price: float, wall: float | None = None) -> dict:
    return {
        "requests": u.requests,
        "input_tokens": u.input_tokens,
        "cost_usd": round(run_cost(u.input_tokens, u.cost, price), 5),
        "wall_time_s": round(u.wall_time if wall is None else wall, 1),
    }


async def main_async(args: argparse.Namespace) -> dict:
    left, right, gold = sample(args.seed, args.left, args.extra, args.dataset)
    n, m = len(left), len(right)
    order = nearest(left, right, max(MAX_K, args.max_k))

    def blocker(a: list, b: list, k: int) -> list[list[int]]:
        return [row[:k] for row in order]

    backend = make_backend(args)
    executor = BackendExecutor(backend)
    question = NoulQ(instructions=QUESTION)
    out: dict = {
        "model": model_id(args),
        "vendor": args.vendor,
        "seed": args.seed,
        "price_per_mtok": args.price_per_mtok,
        "max_in_flight": backend.limits.max_in_flight,
        "dataset": f"{args.dataset} (Leipzig database group), one-to-one subsample",
        "all_pairs_run": not args.skip_all_pairs,
        "left": n,
        "right": m,
        "gold_matches": len(gold),
        "all_pairs": n * m,
        "blocker_id": "BAAI/bge-small-en-v1.5",
        "pack_size": PACK_SIZE,
        "tolerance": args.tolerance,
        "blocking_recall": {str(k): round(sum(j in order[i][:k] for i, j in gold) / len(gold), 3) for k in (1, 3, 5, 10, 20)},
    }
    errors: dict[str, str] = {}
    runs_: dict[str, dict] = {}

    async def run(name: str, matcher: Match) -> object | None:
        started = time.perf_counter()
        try:
            result = await matcher.run_async(left, right, executor)
        except Exception as error:  # noqa: BLE001 - a vendor failure is a result of the run, recorded rather than hidden
            errors[name] = f"{type(error).__name__}: {str(error)[:300]}"
            return None
        judged = len(result.p_match)
        runs_[name] = {
            **prf(list(result.pairs), gold),
            "pairs_judged": judged,
            "share_of_all_pairs": round(judged / (n * m), 4),
            "failed_left_items": len(result.failed),
            **usage(result.run, args.price_per_mtok, time.perf_counter() - started),
        }
        return result

    brute = None if args.skip_all_pairs else await run("all_pairs", Match(question, pack_size=PACK_SIZE))
    for k in args.ks:
        await run(
            f"neighbours_{k}", Match(question, blocker=blocker, blocker_id=out["blocker_id"], neighbours=k, pack_size=PACK_SIZE)
        )

    if brute is not None:
        probs = dict(brute.p_match)
        out["assignment_on_all_pairs"] = {
            "optimal_one_to_one": prf(assign(probs, 0.5, one_to_one=True, assignment="optimal"), gold),
            "greedy_one_to_one": prf(assign(probs, 0.5, one_to_one=True, assignment="greedy"), gold),
            "many_to_one": prf(assign(probs, 0.5, one_to_one=False), gold),
        }
        out["note"] = "assignment rows are recomputed from the all-pairs probabilities, not asked again"

    before = executor.totals()
    started = time.perf_counter()
    try:
        fitted = await Match(question, blocker=blocker, blocker_id=out["blocker_id"], pack_size=PACK_SIZE).fit_async(
            left,
            right,
            executor,
            tolerance=args.tolerance,
            anchors=min(args.anchors, n),
            max_neighbours=args.max_k,
            seed=args.seed,
        )
    except Exception as error:  # noqa: BLE001
        errors["fit"] = f"{type(error).__name__}: {str(error)[:300]}"
    else:
        after = executor.totals()
        fit_usage = Usage(
            requests=after.requests - before.requests,
            judgments=after.judgments - before.judgments,
            input_tokens=after.input_tokens - before.input_tokens,
            cost=None if after.cost is None else after.cost - (before.cost or 0.0),
        )
        plan = fitted.plan
        assert plan is not None
        out["fit"] = {"pairs_judged": fit_usage.judgments, **usage(fit_usage, args.price_per_mtok, time.perf_counter() - started)}
        out["plan"] = {
            "knobs": dict(plan.knobs),
            "quality_kept": round(plan.quality_kept, 4),
            "quality_lower": round(plan.quality_lower, 4),
            "cost_ratio": round(plan.cost_ratio, 4),
            "metric": plan.metric,
            "candidates": [
                {
                    "knobs": dict(c.knobs),
                    "quality_kept": round(c.quality_kept, 4),
                    "quality_lower": None if c.quality_lower is None else round(c.quality_lower, 4),
                    "cost_ratio": None if c.cost_ratio is None else round(c.cost_ratio, 4),
                    "note": c.note,
                }
                for c in plan.candidates
            ],
        }
        await run("with_fitted_plan", fitted)
    out["runs"] = runs_
    out["errors"] = errors
    out["spent_usd_estimate"] = round(backend.spent, 4)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--left", type=int, default=DEFAULT_LEFT)
    parser.add_argument("--extra", type=int, default=100, help="right records beyond the left records' partners")
    parser.add_argument("--anchors", type=int, default=60)
    parser.add_argument("--dataset", choices=("abt-buy", "amazon-google"), default="abt-buy")
    parser.add_argument("--ks", type=int, nargs="+", default=list(KS))
    parser.add_argument(
        "--skip-all-pairs", action="store_true", help="do not judge every pair (too many); score against gold only"
    )
    parser.add_argument("--max-k", type=int, default=MAX_K)
    parser.add_argument("--tolerance", type=float, default=0.97)
    add_model_args(parser)
    parser.add_argument("--max-usd", type=float, default=0.12)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    primary = is_primary(args, DEFAULT_LEFT, args.left) and args.extra == 100 and args.dataset == "abt-buy"
    summary = anyio.run(main_async, args)
    path = out_path(args, "match-abtbuy" if args.dataset == "abt-buy" else "match-amazon-google", primary)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
