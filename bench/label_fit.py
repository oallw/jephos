"""Label.fit on CLINC150: does the label-free quality estimate predict what a reshape really keeps?

A text-embedding shortlist over the 150 intent names stands in for the caller's retrieval. `Label.fit` runs on a 200-item slice
and reports, for each option count k, its estimate of the quality kept and a lower bound. Then every k is run on 600 held-out
items against the full-option reference, and the estimate is compared with what was measured: accuracy kept against gold labels
(in-scope items), agreement with the reference's pick, and the real cost ratio.

    uv run --group bench python bench/label_fit.py [--fit 200] [--eval 600] [--tolerance 0.97]

Needs TYPESAFE_API_KEY. Spend-capped.
"""

from __future__ import annotations

import argparse
import json
import statistics

import anyio
import numpy as np
from clinc150_choice import HERE, QUESTION, load_splits
from clinc150_reshape import EMBEDDER, humanize
from common import JEV_PRICE_PER_MTOK
from fastembed import TextEmbedding

from jephos import BackendExecutor, CostCappedBackend, Label
from jephos.backend.direct_http import DirectHttpBackend
from jephos.schema import ChoiceQ

KS = (5, 10, 20, 40, 80)


def ranked_options(texts: list[str], intents: list[str]) -> dict[str, list[str]]:
    embedder = TextEmbedding(EMBEDDER)
    item_vecs = np.array(list(embedder.embed(texts)))
    option_vecs = np.array(list(embedder.embed([humanize(i) for i in intents])))
    sims = item_vecs @ option_vecs.T / (np.linalg.norm(item_vecs, axis=1)[:, None] * np.linalg.norm(option_vecs, axis=1)[None, :])
    order = np.argsort(-sims, axis=1)
    return {t: [intents[j] for j in order[i]] for i, t in enumerate(texts)}


async def main_async(args: argparse.Namespace) -> dict:
    test_all, _, intents = load_splits(args.seed)
    held_out = test_all[: args.eval]
    fit_slice = test_all[args.eval : args.eval + args.fit]
    ranked = ranked_options([t for t, _ in held_out + fit_slice], intents)
    question = ChoiceQ(instructions=QUESTION, criteria={name: None for name in intents})

    def shortlist(item: str, k: int) -> list[str]:
        return ranked[item][:k]

    backend = CostCappedBackend(DirectHttpBackend(), max_usd=args.max_usd, price_per_mtok=JEV_PRICE_PER_MTOK)
    executor = BackendExecutor(backend)
    labeler = Label(question, shortlist=shortlist, shortlist_id=EMBEDDER)

    before = executor.totals()
    fitted = await labeler.fit_async([t for t, _ in fit_slice], executor, tolerance=args.tolerance, seed=args.seed)
    fit_usage = executor.totals()
    plan = fitted.plan

    texts = [t for t, _ in held_out]
    gold = [g for _, g in held_out]
    in_scope = [g != "oos" for g in gold]
    ref_in = [i for i, s in enumerate(in_scope) if s]
    runs: dict[str, dict] = {}

    def usage_of(usage) -> dict:  # noqa: ANN001
        return {
            "requests": usage.requests,
            "input_tokens": usage.input_tokens,
            "cost_usd": round(usage.input_tokens * JEV_PRICE_PER_MTOK / 1e6, 5),
            "wall_time_s": round(usage.wall_time, 1),
        }

    reference = await Label(question).run_async(texts, executor)
    ref_acc = statistics.mean(reference.outcomes[i] == gold[i] for i in ref_in)
    runs["all_options"] = {"accuracy_in_scope": round(ref_acc, 4), "agreement_with_all_options": 1.0, **usage_of(reference.run)}

    async def measure(name: str, labeler_: Label) -> None:
        result = await labeler_.run_async(texts, executor)
        acc = statistics.mean(result.outcomes[i] == gold[i] for i in ref_in)
        agree = statistics.mean(
            1.0 if result.outcomes[i] is not None and result.outcomes[i] == reference.outcomes[i] else 0.0
            for i in range(len(texts))
        )
        runs[name] = {
            "accuracy_in_scope": round(acc, 4),
            "agreement_with_all_options": round(agree, 4),
            "failed": len(result.failed),
            **usage_of(result.run),
        }

    for k in KS:
        await measure(
            f"options_per_judgment_{k}", Label(question, shortlist=shortlist, shortlist_id=EMBEDDER, options_per_judgment=k)
        )
    await measure("with_fitted_plan", Label(question, shortlist=shortlist, shortlist_id=EMBEDDER, plan=plan))

    ref_tokens = reference.run.input_tokens
    measured = {
        k: {
            "accuracy_kept_vs_gold_in_scope": round(runs[f"options_per_judgment_{k}"]["accuracy_in_scope"] / ref_acc, 3),
            "agreement_with_reference": runs[f"options_per_judgment_{k}"]["agreement_with_all_options"],
            "cost_ratio": round(runs[f"options_per_judgment_{k}"]["input_tokens"] / ref_tokens, 3),
        }
        for k in KS
    }
    return {
        "dataset": "clinc/clinc_oos/plus",
        "model": "jev-1.14.0",
        "max_in_flight": backend.limits.max_in_flight,
        "pack_size": 25,
        "fit_slice": len(fit_slice),
        "eval_items": len(held_out),
        "tolerance": args.tolerance,
        "fit": {
            "requests": fit_usage.requests - before.requests,
            "input_tokens": fit_usage.input_tokens - before.input_tokens,
            "cost_usd": round((fit_usage.input_tokens - before.input_tokens) * JEV_PRICE_PER_MTOK / 1e6, 5),
            "wall_time_s": round(fit_usage.wall_time - before.wall_time, 1),
        },
        "plan": {
            "knobs": dict(plan.knobs),
            "quality_kept": round(plan.quality_kept, 3),
            "quality_lower": round(plan.quality_lower, 3),
            "cost_ratio": round(plan.cost_ratio, 3),
            "candidates": [
                {
                    "options_per_judgment": c.knobs["options_per_judgment"],
                    "estimate": round(c.quality_kept, 3),
                    "lower_bound": None if c.quality_lower is None else round(c.quality_lower, 3),
                    "estimated_cost_ratio": None if c.cost_ratio is None else round(c.cost_ratio, 3),
                    "note": c.note,
                }
                for c in plan.candidates
            ],
        },
        "runs": runs,
        "reference_accuracy_in_scope": round(ref_acc, 3),
        "measured_on_held_out": measured,
        "spent_usd_estimate": round(backend.spent, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", type=int, default=200)
    parser.add_argument("--eval", type=int, default=600)
    parser.add_argument("--tolerance", type=float, default=0.97)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-usd", type=float, default=0.25)
    args = parser.parse_args()
    summary = anyio.run(main_async, args)
    (HERE / "results" / "label-fit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
