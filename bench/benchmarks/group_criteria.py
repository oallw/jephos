"""Group on CLINC150 with the question that carries criteria: the group benchmark and the fit again, for one model.

Same utterances, seed, pack size and blocker as group_clinc.py and group_fit.py, but the question is "Would a virtual assistant
handle these two utterances with the same action?" with a description of what "same" and "different" mean (the wording that
scored best in group_prompts.py). Runs all pairs and the 3, 6 and 12 nearest neighbours, then fits the neighbour count on a
sample of anchors and runs the fitted plan. Reports adjusted Rand index against the gold intents, clusters, pairs, tokens, cost.

    uv run --group bench python bench/run.py run group-criteria -- [--intents 12] [--per-intent 16]
    uv run --group bench python bench/run.py run group-criteria -- --intents 8 --per-intent 12 --max-neighbours 30
        --vendor openrouter --model liquid/d1.2-ultra

Needs TYPESAFE_API_KEY (or the vendor's key). Spend-capped. The default run (Jev, seed 0, 12 x 16 items) writes
results/group-criteria.json; any other model, seed or size writes results/runs/group-criteria.<model>.seed<k>.json.
"""

from __future__ import annotations

import argparse
import json
import time

import anyio
from clinc150_reshape import EMBEDDER
from group_clinc import DEFAULT_ITEMS, neighbour_order, sample
from group_prompts import WORDINGS
from runs import add_model_args, is_primary, make_backend, model_id, out_path, run_cost
from sklearn.metrics import adjusted_rand_score

from jephos import BackendExecutor
from jephos.algorithm import Usage
from jephos.primitives.group import Group

PACK_SIZE = 50
WORDING = "same_action_with_criteria"


def row(result: object, gold: list[str], n: int, price: float, wall: float) -> dict:
    return {
        "adjusted_rand_index": round(adjusted_rand_score(gold, list(result.assignment)), 4),  # type: ignore[attr-defined]
        "clusters": len(result.clusters),  # type: ignore[attr-defined]
        "pairs_judged": result.run.judgments,  # type: ignore[attr-defined]
        "share_of_all_pairs": round(result.run.judgments / (n * (n - 1) / 2), 3),  # type: ignore[attr-defined]
        "requests": result.run.requests,  # type: ignore[attr-defined]
        "input_tokens": result.run.input_tokens,  # type: ignore[attr-defined]
        "cost_usd": round(run_cost(result.run.input_tokens, result.run.cost, price), 5),  # type: ignore[attr-defined]
        "wall_time_s": round(wall, 1),
    }


async def main_async(args: argparse.Namespace) -> dict:
    texts, gold = sample(args)
    n = len(texts)
    max_neighbours = args.max_neighbours if args.max_neighbours is not None else min(50, n - 1)
    order = neighbour_order(texts, max(max_neighbours, *args.neighbours))

    def blocker(items: list[str], k: int) -> list[list[int]]:
        return [row_[:k] for row_ in order]

    question = WORDINGS[WORDING]
    backend = make_backend(args)
    executor = BackendExecutor(backend)
    errors: dict[str, str] = {}
    runs: dict[str, dict] = {}
    plan = ([] if args.skip_all_pairs else [("all_pairs", Group(question, pack_size=PACK_SIZE))]) + [
        (f"neighbours_{k}", Group(question, blocker=blocker, blocker_id=EMBEDDER, neighbours=k, pack_size=PACK_SIZE))
        for k in args.neighbours
    ]
    for name, group in plan:
        started = time.perf_counter()
        try:
            result = await group.run_async(texts, executor)
        except Exception as error:  # noqa: BLE001 - a vendor failure is a result of the run, recorded rather than hidden
            errors[name] = f"{type(error).__name__}: {str(error)[:300]}"
            continue
        runs[name] = row(result, gold, n, args.price_per_mtok, time.perf_counter() - started)

    out: dict = {}
    before = executor.totals()
    started = time.perf_counter()
    try:
        fitted = await Group(question, blocker=blocker, blocker_id=EMBEDDER, pack_size=PACK_SIZE).fit_async(
            texts,
            executor,
            anchors=args.anchors,
            max_neighbours=max_neighbours,
            seed=args.seed if args.fit_seed is None else args.fit_seed,
        )
    except Exception as error:  # noqa: BLE001
        errors["fit"] = f"{type(error).__name__}: {str(error)[:300]}"
    else:
        after = executor.totals()
        usage = Usage(
            requests=after.requests - before.requests,
            judgments=after.judgments - before.judgments,
            input_tokens=after.input_tokens - before.input_tokens,
            cost=None if after.cost is None else after.cost - (before.cost or 0.0),
        )
        plan_ = fitted.plan
        assert plan_ is not None
        out["fit"] = {
            "pairs_judged": usage.judgments,
            "requests": usage.requests,
            "input_tokens": usage.input_tokens,
            "cost_usd": round(run_cost(usage.input_tokens, usage.cost, args.price_per_mtok), 5),
            "wall_time_s": round(time.perf_counter() - started, 1),
        }
        out["plan"] = {
            "knobs": dict(plan_.knobs),
            "quality_kept": round(plan_.quality_kept, 4),
            "quality_lower": round(plan_.quality_lower, 4),
            "cost_ratio": round(plan_.cost_ratio, 4),
            "metric": plan_.metric,
            "candidates": [
                {
                    "knobs": dict(c.knobs),
                    "quality_kept": round(c.quality_kept, 4),
                    "quality_lower": None if c.quality_lower is None else round(c.quality_lower, 4),
                    "note": c.note,
                }
                for c in plan_.candidates
            ],
        }
        started = time.perf_counter()
        try:
            result = await fitted.run_async(texts, executor)
        except Exception as error:  # noqa: BLE001
            errors["fitted_run"] = f"{type(error).__name__}: {str(error)[:300]}"
        else:
            runs["with_fitted_plan"] = {
                "neighbours": fitted.neighbours,
                **row(result, gold, n, args.price_per_mtok, time.perf_counter() - started),
            }
    return {
        "model": model_id(args),
        "vendor": args.vendor,
        "seed": args.seed,
        "price_per_mtok": args.price_per_mtok,
        "max_in_flight": backend.limits.max_in_flight,
        "dataset": "clinc/clinc_oos/plus (test split)",
        "items": n,
        "gold_clusters": len(set(gold)),
        "wording": WORDING,
        "instructions": question.instructions,
        "criteria": {"true": question.criteria.true, "false": question.criteria.false},  # type: ignore[union-attr]
        "anchors": args.anchors,
        "fit_seed": args.seed if args.fit_seed is None else args.fit_seed,
        "all_pairs_run": not args.skip_all_pairs,
        "max_neighbours": max_neighbours,
        **out,
        "runs": runs,
        "errors": errors,
        "spent_usd_estimate": round(backend.spent, 4),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--intents", type=int, default=12)
    parser.add_argument("--per-intent", type=int, default=16)
    parser.add_argument("--neighbours", type=int, nargs="+", default=[3, 6, 12])
    parser.add_argument("--anchors", type=int, default=60)
    parser.add_argument("--max-neighbours", type=int, default=None, help="default min(50, items - 1)")
    parser.add_argument("--fit-seed", type=int, default=None, help="seed of the anchor sample (default: the data seed)")
    parser.add_argument("--skip-all-pairs", action="store_true", help="repeat only the blocked runs and the fit")
    add_model_args(parser)
    parser.add_argument("--max-usd", type=float, default=0.2)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    primary = is_primary(args, DEFAULT_ITEMS, args.intents * args.per_intent)
    summary = anyio.run(main_async, args)
    path = out_path(args, "group-criteria", primary)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
