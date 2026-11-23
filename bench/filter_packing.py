"""Filter packing on SciFact pairs: how far do packed answers drift from one-question-per-request, and what does packing save?

Items are (claim, abstract) pairs from BM25's top candidates; the question is whether the abstract bears on the claim. The
reference is `pack_size=1`, run twice so the model's own run-to-run noise is known: drift smaller than that noise is not drift.
Reports, per pack size: requests and wall time, input tokens, flip rate at P(yes) >= 0.5 and mean |change in P(yes)| against the
reference, the share of P(yes)-weighted decisions kept (the label-free quality estimate), and AUROC against gold relevance.

    uv run --group bench python bench/filter_packing.py [--claims 120] [--packs 5 25 100]

Needs TYPESAFE_API_KEY. Spend-capped.
"""

from __future__ import annotations

import argparse
import json
import statistics

import anyio
from scifact_rank import HERE, load
from sklearn.metrics import roc_auc_score

from jephos import BackendExecutor, CostCappedBackend, Filter
from jephos.backend.direct_http import DirectHttpBackend
from jephos.schema import NoulQ

JEV_PRICE_PER_MTOK = 0.042
QUESTION = "Does this abstract provide evidence that bears on the claim?"


def compare(reference: list[float], other: list[float]) -> dict:
    flips = statistics.mean((a >= 0.5) != (b >= 0.5) for a, b in zip(reference, other, strict=True))
    shift = statistics.mean(abs(a - b) for a, b in zip(reference, other, strict=True))
    # Credit the reference's P(yes) where the other run keeps an item and 1 - P(yes) where it discards it, over the same for the
    # reference's own decisions.
    credit = sum(p if q >= 0.5 else 1 - p for p, q in zip(reference, other, strict=True))
    best = sum(p if p >= 0.5 else 1 - p for p in reference)
    return {"flip_rate": round(flips, 4), "mean_abs_p_shift": round(shift, 4), "decision_credit_ratio": round(credit / best, 4)}


async def main_async(args: argparse.Namespace) -> dict:
    docs, queries = load(args.claims, 10, args.seed)
    items, gold = [], []
    for q in queries:
        for d in q["bm25"]:
            items.append(f"Claim: {q['claim']}\nAbstract: {docs[d]}")
            gold.append(d in q["gold"])
    question = NoulQ(instructions=QUESTION)
    backend = CostCappedBackend(DirectHttpBackend(), max_usd=args.max_usd, price_per_mtok=JEV_PRICE_PER_MTOK)
    executor = BackendExecutor(backend)

    runs: dict[str, tuple[list[float], dict]] = {}
    for name, pack in [("pack_1_run_a", 1), ("pack_1_run_b", 1)] + [(f"pack_{p}", p) for p in args.packs]:
        result = await Filter(question, pack_size=pack).run_async(items, executor)
        assert not result.failed, f"{name}: {len(result.failed)} failed judgments"
        runs[name] = (
            [p for p in result.p_yes if p is not None],
            {
                "requests": result.run.requests,
                "input_tokens": result.run.input_tokens,
                "wall_time_s": round(result.run.wall_time, 1),
            },
        )
    reference = runs["pack_1_run_a"][0]
    out = {}
    for name, (p_yes, usage) in runs.items():
        out[name] = {**usage, "auroc_vs_gold": round(roc_auc_score(gold, p_yes), 4)}
        if name != "pack_1_run_a":
            out[name].update(compare(reference, p_yes))
    return {
        "dataset": "BeIR/scifact (BM25 top 10 per claim)",
        "n_pairs": len(items),
        "n_gold": sum(gold),
        "runs": out,
        "spent_usd_estimate": round(backend.spent, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--claims", type=int, default=120)
    parser.add_argument("--packs", type=int, nargs="+", default=[5, 25, 100])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-usd", type=float, default=0.2)
    args = parser.parse_args()
    summary = anyio.run(main_async, args)
    (HERE / "results" / "filter-packing.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
