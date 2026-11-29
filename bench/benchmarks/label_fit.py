"""Label.fit on CLINC150: does the label-free quality estimate predict what a reshape really keeps?

A text-embedding shortlist over the 150 intent names stands in for the caller's retrieval. `Label.fit` runs on a 200-item slice
and reports, for each option count k it tried (smallest first, up to the first that holds), its estimate of the quality kept and
a lower bound. Then every k is run on 600 held-out
items against the full-option reference, and the estimate is compared with what was measured: accuracy kept against gold labels
(in-scope items), agreement with the reference's pick, and the real cost ratio.

    uv run --group bench python bench/run.py run label-fit -- [--fit 200] [--eval 600] [--tolerance 0.97]
        [--seed 1 --vendor openrouter --model liquid/d1.2-ultra --price-per-mtok 0.042]

Needs TYPESAFE_API_KEY (or the vendor's key). Spend-capped. The default run (Jev, seed 0, 200 + 600 items) writes
results/label-fit.json; any other model, seed or size writes results/runs/label-fit.<model>.seed<k>.json, with failures
recorded under `errors`.
"""

from __future__ import annotations

import argparse
import json
import statistics

import anyio
import numpy as np
from clinc150_choice import QUESTION, load_splits
from clinc150_reshape import EMBEDDER, humanize
from fastembed import TextEmbedding
from runs import add_model_args, is_primary, make_backend, model_id, out_path

from jephos import BackendExecutor, Label
from jephos.schema import ChoiceQ

DEFAULT_FIT = 200
DEFAULT_EVAL = 600
KS = (5, 10, 20, 40, 80)


def ranked_options(texts: list[str], intents: list[str]) -> dict[str, list[str]]:
    embedder = TextEmbedding(EMBEDDER)
    item_vecs = np.array(list(embedder.embed(texts)))
    option_vecs = np.array(list(embedder.embed([humanize(i) for i in intents])))
    sims = item_vecs @ option_vecs.T / (np.linalg.norm(item_vecs, axis=1)[:, None] * np.linalg.norm(option_vecs, axis=1)[None, :])
    order = np.argsort(-sims, axis=1)
    return {t: [intents[j] for j in order[i]] for i, t in enumerate(texts)}


async def main_async(args: argparse.Namespace, primary: bool) -> dict:
    price = args.price_per_mtok
    test_all, _, intents = load_splits(args.seed)
    held_out = test_all[: args.eval]
    fit_slice = test_all[args.eval : args.eval + args.fit]
    ranked = ranked_options([t for t, _ in held_out + fit_slice], intents)
    question = ChoiceQ(instructions=QUESTION, criteria={name: None for name in intents})

    def shortlist(item: str, k: int) -> list[str]:
        return ranked[item][:k]

    backend = make_backend(args)
    executor = BackendExecutor(backend)
    labeler = Label(question, shortlist=shortlist, shortlist_id=EMBEDDER)
    errors: dict[str, str] = {}

    def fail(name: str, error: Exception) -> None:
        if primary:
            raise error
        errors[name] = f"{type(error).__name__}: {str(error)[:300]}"

    before = executor.totals()
    plan = None
    try:
        fitted = await labeler.fit_async([t for t, _ in fit_slice], executor, tolerance=args.tolerance, seed=args.seed)
        plan = fitted.plan
    except Exception as error:  # noqa: BLE001 - a vendor failure is a result of the run, recorded rather than hidden
        fail("fit", error)
    fit_usage = executor.totals()

    texts = [t for t, _ in held_out]
    gold = [g for _, g in held_out]
    in_scope = [g != "oos" for g in gold]
    ref_in = [i for i, s in enumerate(in_scope) if s]
    runs: dict[str, dict] = {}

    def usage_of(usage) -> dict:  # noqa: ANN001
        return {
            "requests": usage.requests,
            "input_tokens": usage.input_tokens,
            "cost_usd": round(usage.input_tokens * price / 1e6, 5),
            "wall_time_s": round(usage.wall_time, 1),
        }

    reference = None
    ref_acc = None
    try:
        reference = await Label(question).run_async(texts, executor)
        ref_acc = statistics.mean(reference.outcomes[i] == gold[i] for i in ref_in)
        runs["all_options"] = {
            "accuracy_in_scope": round(ref_acc, 4),
            "agreement_with_all_options": 1.0,
            **({} if primary else {"failed": len(reference.failed)}),
            **usage_of(reference.run),
        }
    except Exception as error:  # noqa: BLE001
        fail("all_options", error)

    async def measure(name: str, labeler_: Label) -> None:
        if reference is None:
            return
        try:
            result = await labeler_.run_async(texts, executor)
        except Exception as error:  # noqa: BLE001
            fail(name, error)
            return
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
    if plan is not None:
        await measure("with_fitted_plan", Label(question, shortlist=shortlist, shortlist_id=EMBEDDER, plan=plan))

    measured = {}
    if reference is not None and ref_acc:
        ref_tokens = reference.run.input_tokens
        measured = {
            k: {
                "accuracy_kept_vs_gold_in_scope": round(runs[f"options_per_judgment_{k}"]["accuracy_in_scope"] / ref_acc, 3),
                "agreement_with_reference": runs[f"options_per_judgment_{k}"]["agreement_with_all_options"],
                "cost_ratio": round(runs[f"options_per_judgment_{k}"]["input_tokens"] / ref_tokens, 3),
            }
            for k in KS
            if f"options_per_judgment_{k}" in runs
        }
    plan_out = None
    if plan is not None:
        plan_out = {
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
        }
    summary = {
        "dataset": "clinc/clinc_oos/plus",
        "model": model_id(args) if not primary else "jev-1.14.0",
        "max_in_flight": backend.limits.max_in_flight,
        "pack_size": 25,
        "fit_slice": len(fit_slice),
        "eval_items": len(held_out),
        "tolerance": args.tolerance,
        "fit": {
            "requests": fit_usage.requests - before.requests,
            "input_tokens": fit_usage.input_tokens - before.input_tokens,
            "cost_usd": round((fit_usage.input_tokens - before.input_tokens) * price / 1e6, 5),
            "wall_time_s": round(fit_usage.wall_time - before.wall_time, 1),
        },
        "plan": plan_out,
        "runs": runs,
        "reference_accuracy_in_scope": None if ref_acc is None else round(ref_acc, 3),
        "measured_on_held_out": measured,
        "spent_usd_estimate": round(backend.spent, 4),
    }
    if not primary:
        summary = {"vendor": args.vendor, "seed": args.seed, "price_per_mtok": price, **summary, "errors": errors}
    return summary


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--fit", type=int, default=DEFAULT_FIT)
    parser.add_argument("--eval", type=int, default=DEFAULT_EVAL)
    parser.add_argument("--tolerance", type=float, default=0.97)
    add_model_args(parser)
    parser.add_argument("--max-usd", type=float, default=0.25)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    primary = is_primary(args, DEFAULT_EVAL, args.eval) and args.fit == DEFAULT_FIT
    summary = anyio.run(main_async, args, primary)
    path = out_path(args, "label-fit", primary)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
