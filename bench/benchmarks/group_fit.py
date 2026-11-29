"""Group fit on CLINC150: how many neighbours per item `Group.fit` picks, and what the fitted run scores.

The items, gold intents and embedding blocker are group-clinc's (same intents, utterances and seed). The fit audits a seeded
sample of anchors against their neighbours up to `max_neighbours` on all the items, then the group runs under the fitted plan with
local-search clustering. Reports the plan with every candidate, the fit's own usage, and the fitted run's adjusted Rand index
against the gold intents, pairs judged, violations, requests, tokens, cost and wall time. The all-pairs and fixed-neighbour rows
are read from the matching group-clinc result (same data, seed, pack size and code path), not asked again.

    uv run --group bench python bench/run.py run group-fit -- [--intents 12] [--per-intent 16]
        [--anchors 60] [--max-neighbours 50]
    uv run --group bench python bench/run.py run group-fit -- --intents 8 --per-intent 12 --anchors 60 --max-neighbours 30
        --vendor openrouter --model liquid/d1.2-ultra --price-per-mtok 0.042

Needs TYPESAFE_API_KEY (or the vendor's key). Spend-capped. The default run (Jev, seed 0, 12 x 16 items) writes
results/group-fit.json; any other model, seed or size writes results/runs/group-fit.<model>.seed<k>.json, with failures recorded
under `errors`.
"""

from __future__ import annotations

import argparse
import json
import time

import anyio
from clinc150_reshape import EMBEDDER
from group_clinc import DEFAULT_ITEMS, PAIRS, QUESTION, neighbour_order, pairs_path_for, sample
from runs import RESULTS, add_model_args, is_primary, make_backend, model_id, out_path, run_cost
from sklearn.metrics import adjusted_rand_score

from jephos import BackendExecutor
from jephos.algorithm import Usage
from jephos.primitives.group import Group
from jephos.schema import NoulQ

PACK_SIZE = 50  # group-clinc's, so the reference rows are comparable


def usage(u: Usage, price_per_mtok: float, wall_time: float | None = None) -> dict:
    return {
        "requests": u.requests,
        "input_tokens": u.input_tokens,
        "cost_usd": round(run_cost(u.input_tokens, u.cost, price_per_mtok), 4),
        "wall_time_s": round(u.wall_time if wall_time is None else wall_time, 1),
    }


def reference_rows(path, price_per_mtok: float) -> dict:  # noqa: ANN001
    results = json.loads(path.read_text())["results"]
    rows = {}
    for name, r in results.items():
        rows[name] = {
            "adjusted_rand_index": r["adjusted_rand_index"],
            "pairs_judged": r["pairs_judged"],
            "requests": r["requests"],
            "input_tokens": r["input_tokens"],
            "cost_usd": round(r["input_tokens"] * price_per_mtok / 1e6, 4),
            "wall_time_s": r["wall_time_s"],
        }
    return rows


async def main_async(args: argparse.Namespace, primary: bool) -> dict:
    texts, gold = sample(args)
    n = len(texts)
    max_neighbours = args.max_neighbours if args.max_neighbours is not None else min(50, n - 1)
    cached = PAIRS if primary else pairs_path_for(args)
    if cached.exists():
        assert json.loads(cached.read_text())["texts"] == texts, f"sample differs from the one in {cached.name}"
    order = neighbour_order(texts, max_neighbours)

    def blocker(items: list[str], k: int) -> list[list[int]]:
        return [row[:k] for row in order]

    backend = make_backend(args)
    executor = BackendExecutor(backend)
    question = NoulQ(instructions=QUESTION)
    errors: dict[str, str] = {}
    out: dict = {
        "model": model_id(args),
        "vendor": args.vendor,
        "seed": args.seed,
        "price_per_mtok": args.price_per_mtok,
        "max_in_flight": backend.limits.max_in_flight,
        "dataset": "clinc/clinc_oos/plus (test split)",
        "intents": args.intents,
        "per_intent": args.per_intent,
        "items": n,
        "gold_clusters": len(set(gold)),
        "blocker_id": EMBEDDER,
        "clustering": "local_search",
        "pack_size": PACK_SIZE,
        "tolerance": args.tolerance,
        "anchors": args.anchors,
        "max_neighbours": max_neighbours,
    }

    grouper = Group(question, blocker=blocker, blocker_id=EMBEDDER, pack_size=PACK_SIZE)
    before = executor.totals()
    started = time.perf_counter()
    try:
        fitted = await grouper.fit_async(
            texts, executor, tolerance=args.tolerance, anchors=args.anchors, max_neighbours=max_neighbours, seed=args.seed
        )
    except Exception as error:  # noqa: BLE001 - a vendor failure is a result of the run, recorded rather than hidden
        errors["fit"] = f"{type(error).__name__}: {str(error)[:300]}"
        return {**out, "errors": errors, "spent_usd_estimate": round(backend.spent, 4)}
    fit_wall = time.perf_counter() - started
    after = executor.totals()
    fit_usage = Usage(
        requests=after.requests - before.requests,
        judgments=after.judgments - before.judgments,
        input_tokens=after.input_tokens - before.input_tokens,
        cost=None if after.cost is None else after.cost - (before.cost or 0.0),
    )
    out["fit"] = {"pairs_judged": fit_usage.judgments, **usage(fit_usage, args.price_per_mtok, fit_wall)}
    plan = fitted.plan
    assert plan is not None
    out["plan"] = {
        "knobs": dict(plan.knobs),
        "quality_kept": round(plan.quality_kept, 4),
        "quality_lower": round(plan.quality_lower, 4),
        "cost_ratio": round(plan.cost_ratio, 4),
        "metric": plan.metric,
        "sample_size": plan.sample_size,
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

    try:
        result = await fitted.run_async(texts, executor)
    except Exception as error:  # noqa: BLE001
        errors["fitted_run"] = f"{type(error).__name__}: {str(error)[:300]}"
    else:
        judged = result.run.judgments
        out["fitted_run"] = {
            "neighbours": fitted.neighbours,
            "adjusted_rand_index": round(adjusted_rand_score(gold, list(result.assignment)), 4),
            "clusters": len(result.clusters),
            "pairs_judged": judged,
            "share_of_all_pairs": round(judged / (n * (n - 1) / 2), 3),
            "unjudged_pairs": result.unjudged_pairs,
            "violations": result.violations,
            **usage(result.run, args.price_per_mtok),
        }

    reference = RESULTS / "group-clinc.json" if primary else out_path(args, "group-clinc", False)
    if args.out is None and reference.exists():
        rows = reference_rows(reference, args.price_per_mtok)
        k = int(plan.knobs["neighbours"])
        out["reference"] = {
            "compared_with": reference.name,
            "note": "read from that file, not asked again; same items, seed, pack size and code path",
            "fitted_k_has_row": f"neighbours_{k}" in rows,
            **rows,
        }
    out["errors"] = errors
    out["spent_usd_estimate"] = round(backend.spent, 4)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--intents", type=int, default=12)
    parser.add_argument("--per-intent", type=int, default=16)
    parser.add_argument("--anchors", type=int, default=60)
    parser.add_argument("--max-neighbours", type=int, default=None, help="default min(50, items - 1)")
    parser.add_argument("--tolerance", type=float, default=0.9)
    add_model_args(parser)
    parser.add_argument("--max-usd", type=float, default=0.05)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    primary = is_primary(args, DEFAULT_ITEMS, args.intents * args.per_intent)
    summary = anyio.run(main_async, args, primary)
    path = out_path(args, "group-fit", primary)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
