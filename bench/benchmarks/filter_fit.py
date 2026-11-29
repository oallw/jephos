"""Filter fit on SciFact pairs: what pack size `Filter.fit` picks, and what the fitted run costs and scores against brute force.

The evaluation pairs are the filter-packing benchmark's (same claims, seed and BM25 top 10); the fit slice is the next claims in
the same seeded order, so it never overlaps them. The fit runs on the slice; then the evaluation pairs are asked one question per
request (brute force) and under the fitted plan. Reports the plan with every candidate the fit weighed, the fit's own usage, and
for both runs AUROC against gold relevance, requests, tokens, cost and wall time, plus the planned run's flip rate at
P(yes) >= 0.5 and mean |change in P(yes)| against brute force. Also says whether the fitted pack size is the best hand-set row
of the matching filter-packing result.

    uv run --group bench python bench/run.py run filter-fit -- [--claims 120] [--fit-claims 20]
        [--claims 40 --fit-claims 10 --seed 1 --vendor openrouter --model liquid/d1.2-ultra --price-per-mtok 0.042]

Needs TYPESAFE_API_KEY (or the vendor's key). Spend-capped. The default run (Jev, seed 0) writes results/filter-fit.json; any
other model or seed writes results/runs/filter-fit.<model>.seed<k>.json, with failures recorded under `errors`.
"""

from __future__ import annotations

import argparse
import json
import time

import anyio
from filter_packing import DEFAULT_CLAIMS, QUESTION, compare
from runs import RESULTS, add_model_args, is_primary, make_backend, model_id, out_path, run_cost
from scifact_rank import load
from sklearn.metrics import roc_auc_score

from jephos import BackendExecutor, Filter
from jephos.algorithm import Usage
from jephos.primitives.filter import noise_ceiling
from jephos.schema import NoulQ

DEFAULT_FIT_CLAIMS = 20


def pairs(docs: dict, queries: list[dict]) -> tuple[list[str], list[bool]]:
    items, gold = [], []
    for q in queries:
        for d in q["bm25"]:
            items.append(f"Claim: {q['claim']}\nAbstract: {docs[d]}")
            gold.append(d in q["gold"])
    return items, gold


def usage(u: Usage, price_per_mtok: float, wall_time: float | None = None) -> dict:
    return {
        "requests": u.requests,
        "input_tokens": u.input_tokens,
        "cost_usd": round(run_cost(u.input_tokens, u.cost, price_per_mtok), 4),
        "wall_time_s": round(u.wall_time if wall_time is None else wall_time, 1),
    }


def best_hand_set(packing: dict, tolerance: float) -> dict:
    """The largest hand-set pack size that keeps the tolerance, under two flip-rate limits: the repeat run's own flip rate, and
    the fit's limit (a 95% Wilson upper bound on that flip rate plus one item)."""
    runs = packing["runs"]
    n = packing["n_pairs"]
    noise = runs["pack_1_run_b"]["flip_rate"]
    packed = sorted(
        ((int(k.split("_")[1]), r) for k, r in runs.items() if not k.startswith("pack_1_") and not k.endswith("_reversed")),
        key=lambda pair: pair[0],
    )

    def largest(limit: float) -> int | None:
        ok = [p for p, r in packed if r["decision_credit_ratio"] >= tolerance and r["flip_rate"] <= limit + 1e-9]
        return max(ok, default=None)

    return {
        "noise_flip_rate": noise,
        "by_repeat_flip_rate": largest(noise),
        "by_fit_rule": largest(noise_ceiling(noise, n) + 1 / n),
    }


async def main_async(args: argparse.Namespace, primary: bool) -> dict:
    docs, queries = load(args.claims + args.fit_claims, 10, args.seed)
    items, gold = pairs(docs, queries[: args.claims])
    slice_items, _ = pairs(docs, queries[args.claims :])
    packing_path = RESULTS / "filter-packing.json" if primary else out_path(args, "filter-packing", False)
    packing = json.loads(packing_path.read_text()) if packing_path.exists() and args.out is None else None
    if packing is not None and (len(items), sum(gold)) != (packing["n_pairs"], packing["n_gold"]):
        packing = None  # a different sample: no hand-set rows to compare with

    question = NoulQ(instructions=QUESTION)
    backend = make_backend(args)
    executor = BackendExecutor(backend)
    errors: dict[str, str] = {}
    out: dict = {
        "model": model_id(args),
        "vendor": args.vendor,
        "seed": args.seed,
        "price_per_mtok": args.price_per_mtok,
        "max_in_flight": backend.limits.max_in_flight,
        "dataset": "BeIR/scifact (BM25 top 10 per claim)",
        "n_claims": args.claims,
        "n_pairs": len(items),
        "n_gold": sum(gold),
        "fit_slice_claims": args.fit_claims,
        "fit_slice_pairs": len(slice_items),
        "tolerance": args.tolerance,
    }

    before = executor.totals()
    started = time.perf_counter()
    try:
        fitted = await Filter(question).fit_async(slice_items, executor, tolerance=args.tolerance, seed=args.seed)
    except Exception as error:  # noqa: BLE001 - a vendor failure is a result of the run, recorded rather than hidden
        errors["fit"] = f"{type(error).__name__}: {str(error)[:300]}"
        return {**out, "errors": errors, "spent_usd_estimate": round(backend.spent, 4)}
    fit_wall = time.perf_counter() - started
    delta = executor.totals()
    out["fit"] = usage(
        Usage(
            requests=delta.requests - before.requests,
            input_tokens=delta.input_tokens - before.input_tokens,
            cost=None if delta.cost is None else delta.cost - (before.cost or 0.0),
        ),
        args.price_per_mtok,
        fit_wall,
    )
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

    runs: dict[str, dict] = {}
    p_yes: dict[str, list[float]] = {}
    for name, selector in [("pack_1_brute_force", Filter(question, pack_size=1)), ("with_fitted_plan", fitted)]:
        try:
            result = await selector.run_async(items, executor)
        except Exception as error:  # noqa: BLE001
            errors[name] = f"{type(error).__name__}: {str(error)[:300]}"
            continue
        if result.failed:
            errors[name] = f"{len(result.failed)} of {len(items)} judgments failed"
            continue
        p_yes[name] = [p for p in result.p_yes if p is not None]
        runs[name] = {"auroc_vs_gold": round(roc_auc_score(gold, p_yes[name]), 4), **usage(result.run, args.price_per_mtok)}
    if len(p_yes) == 2:
        shift = compare(p_yes["pack_1_brute_force"], p_yes["with_fitted_plan"])
        runs["with_fitted_plan"].update(flip_rate=shift["flip_rate"], mean_abs_p_shift=shift["mean_abs_p_shift"])
        runs["with_fitted_plan"]["decision_credit_ratio"] = shift["decision_credit_ratio"]
    out["runs"] = runs

    fitted_pack = int(plan.knobs["pack_size"])
    if packing is not None:
        best = best_hand_set(packing, args.tolerance)
        out["vs_hand_set"] = {
            "compared_with": packing_path.name,
            "fitted_pack_size": fitted_pack,
            **best,
            "matches_best_by_repeat_flip_rate": fitted_pack == best["by_repeat_flip_rate"],
            "matches_best_by_fit_rule": fitted_pack == best["by_fit_rule"],
        }
    out["errors"] = errors
    out["spent_usd_estimate"] = round(backend.spent, 4)
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--claims", type=int, default=DEFAULT_CLAIMS)
    parser.add_argument("--fit-claims", type=int, default=DEFAULT_FIT_CLAIMS)
    parser.add_argument("--tolerance", type=float, default=0.97)
    add_model_args(parser)
    parser.add_argument("--max-usd", type=float, default=0.08)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    primary = is_primary(args, DEFAULT_CLAIMS, args.claims) and args.fit_claims == DEFAULT_FIT_CLAIMS
    summary = anyio.run(main_async, args, primary)
    path = out_path(args, "filter-fit", primary)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
