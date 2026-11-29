"""Does the wording of the question matter for filter and match, and for which model?

group_prompts.py found one model very sensitive to wording on `group`. This runs three wordings of the question for `filter`
(SciFact claim and abstract pairs, scored by AUROC against gold relevance) and for `match` (Abt-Buy listings, 5 nearest
candidates per left record, scored by F1 against the gold matches): the plain question, the plain question with a description of
what yes and no mean (Noul criteria), and a reworded question. The question texts are this script's own; the datasets provide
none.

    uv run --group bench python bench/run.py run wording-checks -- [--claims 40] [--left 60 --extra 40]
        [--vendor openrouter --model liquid/d1.2-ultra]

Needs TYPESAFE_API_KEY (or the vendor's key). Spend-capped. Results go to results/runs/wording-checks.<model>.seed<k>.json.
"""

from __future__ import annotations

import argparse
import json

import anyio
from entity_match import nearest, sample
from runs import add_model_args, make_backend, model_id, out_path
from scifact_rank import load
from sklearn.metrics import roc_auc_score

from jephos import BackendExecutor, Filter
from jephos.primitives.match import Match
from jephos.schema import NoulCriteria, NoulQ

FILTER_WORDINGS = {
    "plain": NoulQ(instructions="Does this abstract provide evidence that bears on the claim?"),
    "with_criteria": NoulQ(
        instructions="Does this abstract provide evidence that bears on the claim?",
        criteria=NoulCriteria(
            true="The abstract reports findings that support or contradict the claim.",
            false="The abstract is on a related topic but reports nothing that supports or contradicts the claim.",
        ),
    ),
    "reworded": NoulQ(instructions="Would a scientist cite this abstract as evidence for or against the claim?"),
}
MATCH_WORDINGS = {
    "plain": NoulQ(instructions="Do these two product listings describe the same product?"),
    "with_criteria": NoulQ(
        instructions="Do these two product listings describe the same product?",
        criteria=NoulCriteria(
            true="The same make and model, even if the listings are worded differently or one adds details.",
            false="A different product, even from the same brand or product line.",
        ),
    ),
    "reworded": NoulQ(instructions="Is this the exact same item: the same brand and the same model?"),
}
NEIGHBOURS = 5


def prf(pairs: list[tuple[int, int]], gold: set[tuple[int, int]]) -> dict:
    found = set(pairs)
    tp = len(found & gold)
    precision = tp / len(found) if found else 0.0
    recall = tp / len(gold)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": round(precision, 4), "recall": round(recall, 4), "f1": round(f1, 4), "matched": len(found)}


async def main_async(args: argparse.Namespace) -> dict:
    backend = make_backend(args)
    executor = BackendExecutor(backend)
    errors: dict[str, str] = {}
    out_filter: dict[str, dict] = {}
    out_match: dict[str, dict] = {}

    docs, queries = load(args.claims, 10, args.seed)
    items, gold_f = [], []
    for q in queries:
        for d in q["bm25"]:
            items.append(f"Claim: {q['claim']}\nAbstract: {docs[d]}")
            gold_f.append(d in q["gold"])
    for name, question in FILTER_WORDINGS.items():
        try:
            r = await Filter(question, pack_size=25).run_async(items, executor)
        except Exception as error:  # noqa: BLE001 - a vendor failure is a result of the run, recorded rather than hidden
            errors[f"filter_{name}"] = f"{type(error).__name__}: {str(error)[:300]}"
            continue
        p = [x if x is not None else 0.5 for x in r.p_yes]
        out_filter[name] = {
            "auroc_vs_gold": round(roc_auc_score(gold_f, p), 4),
            "share_yes": round(sum(x >= 0.5 for x in p) / len(p), 3),
            "input_tokens": r.run.input_tokens,
        }

    left, right, gold_m = sample(args.seed, args.left, args.extra)
    order = nearest(left, right, NEIGHBOURS)

    def blocker(a: list, b: list, k: int) -> list[list[int]]:
        return [row[:k] for row in order]

    for name, question in MATCH_WORDINGS.items():
        try:
            r = await Match(question, blocker=blocker, blocker_id="bge-small", neighbours=NEIGHBOURS, pack_size=50).run_async(
                left, right, executor
            )
        except Exception as error:  # noqa: BLE001
            errors[f"match_{name}"] = f"{type(error).__name__}: {str(error)[:300]}"
            continue
        out_match[name] = {**prf(list(r.pairs), gold_m), "pairs_judged": len(r.p_match), "input_tokens": r.run.input_tokens}

    return {
        "model": model_id(args),
        "vendor": args.vendor,
        "seed": args.seed,
        "price_per_mtok": args.price_per_mtok,
        "filter": {
            "dataset": "BeIR/scifact (BM25 top 10 per claim)",
            "claims": args.claims,
            "pairs": len(items),
            "pack_size": 25,
            "runs": out_filter,
        },
        "match": {"dataset": "Abt-Buy", "left": args.left, "right": len(right), "neighbours": NEIGHBOURS, "runs": out_match},
        "wordings": {
            "filter": {
                k: {
                    "instructions": q.instructions,
                    "criteria": None if q.criteria is None else {"true": q.criteria.true, "false": q.criteria.false},
                }
                for k, q in FILTER_WORDINGS.items()
            },
            "match": {
                k: {
                    "instructions": q.instructions,
                    "criteria": None if q.criteria is None else {"true": q.criteria.true, "false": q.criteria.false},
                }
                for k, q in MATCH_WORDINGS.items()
            },
        },
        "errors": errors,
        "spent_usd_estimate": round(backend.spent, 4),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--claims", type=int, default=40)
    parser.add_argument("--left", type=int, default=60)
    parser.add_argument("--extra", type=int, default=40)
    add_model_args(parser)
    parser.add_argument("--max-usd", type=float, default=0.04)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = anyio.run(main_async, args)
    path = out_path(args, "wording-checks", False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
