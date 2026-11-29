"""Group on CLINC150 with different question wordings: how much does the prompt matter, per model?

The question text is the library user's to write; CLINC150 supplies only utterances and their intent names, no prompts. This
script asks four wordings of the same-intent question on the same shuffled utterances, judging each utterance against its 12
nearest neighbours by text embedding, and clusters the answers with the default method. Wordings: the plain question; the same
question with a description of what "same" and "different" mean (Noul criteria); a question about whether an assistant would
take the same action; and that question with criteria. Reports adjusted Rand index against the gold intents, clusters found (the
gold count is shown), pairs judged and tokens.

    uv run --group bench python bench/run.py run group-prompts -- [--intents 8] [--per-intent 12]
        [--vendor openrouter --model liquid/d1.2-ultra]

Needs TYPESAFE_API_KEY (or the vendor's key). Spend-capped. Results go to results/runs/group-prompts.<model>.seed<k>.json.
"""

from __future__ import annotations

import argparse
import json
import statistics

import anyio
from group_clinc import neighbour_order, sample
from runs import add_model_args, make_backend, model_id, out_path
from sklearn.metrics import adjusted_rand_score

from jephos import BackendExecutor
from jephos.primitives.group import Group
from jephos.schema import NoulCriteria, NoulQ

NEIGHBOURS = 12
CRITERIA = NoulCriteria(
    true="Both utterances ask a virtual assistant for the same kind of help, even if the wording, names or details differ.",
    false="They ask for different kinds of help, even if they share words or a topic.",
)
WORDINGS = {
    "plain": NoulQ(instructions="Do these two utterances express the same intent?"),
    "with_criteria": NoulQ(instructions="Do these two utterances express the same intent?", criteria=CRITERIA),
    "same_action": NoulQ(instructions="Would a virtual assistant handle these two utterances with the same action?"),
    "same_action_with_criteria": NoulQ(
        instructions="Would a virtual assistant handle these two utterances with the same action?", criteria=CRITERIA
    ),
}


async def main_async(args: argparse.Namespace) -> dict:
    texts, gold = sample(args)
    order = neighbour_order(texts, NEIGHBOURS)

    def blocker(items: list[str], k: int) -> list[list[int]]:
        return [row[:k] for row in order]

    backend = make_backend(args)
    executor = BackendExecutor(backend)
    out: dict = {}
    errors: dict[str, str] = {}
    for name, question in WORDINGS.items():
        try:
            result = await Group(question, blocker=blocker, neighbours=NEIGHBOURS, pack_size=50).run_async(texts, executor)
        except Exception as error:  # noqa: BLE001 - a vendor failure is a result of the run, recorded rather than hidden
            errors[name] = f"{type(error).__name__}: {str(error)[:300]}"
            continue
        values = list(result.p_same.values())
        out[name] = {
            "adjusted_rand_index": round(adjusted_rand_score(gold, list(result.assignment)), 4),
            "clusters": len(result.clusters),
            "pairs_judged": result.run.judgments,
            "share_judged_same": round(statistics.mean(p >= 0.5 for p in values), 3),
            "input_tokens": result.run.input_tokens,
            "requests": result.run.requests,
        }
    return {
        "model": model_id(args),
        "vendor": args.vendor,
        "seed": args.seed,
        "price_per_mtok": args.price_per_mtok,
        "dataset": "clinc/clinc_oos/plus (test split)",
        "items": len(texts),
        "gold_clusters": len(set(gold)),
        "neighbours": NEIGHBOURS,
        "wordings": {
            name: {
                "instructions": q.instructions,
                "criteria": None if q.criteria is None else {"true": q.criteria.true, "false": q.criteria.false},
            }
            for name, q in WORDINGS.items()
        },
        "runs": out,
        "errors": errors,
        "spent_usd_estimate": round(backend.spent, 4),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--intents", type=int, default=8)
    parser.add_argument("--per-intent", type=int, default=12)
    add_model_args(parser)
    parser.add_argument("--max-usd", type=float, default=0.012)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = anyio.run(main_async, args)
    path = out_path(args, "group-prompts", False)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
