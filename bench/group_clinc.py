"""Group on CLINC150: cluster utterances without being told the intents, with and without blocking.

Utterances from a few intents are shuffled together; the gold partition is the intent. Brute force judges every pair ("do these
express the same intent?"); the reshape judges only each utterance's nearest neighbours by text embedding (the caller's blocker,
not part of jephos) and lets clustering fill in the rest. Reports adjusted Rand index against the gold partition, pairs judged,
violations, and cost, for all pairs and for several neighbour counts.

    uv run --group bench python bench/group_clinc.py [--intents 12] [--per-intent 16] [--neighbours 3 6 12]

Needs TYPESAFE_API_KEY. Spend-capped.
"""

from __future__ import annotations

import argparse
import json
import random

import anyio
import numpy as np
from clinc150_choice import HERE, load_splits
from clinc150_reshape import EMBEDDER
from common import JEV_PRICE_PER_MTOK
from fastembed import TextEmbedding
from sklearn.metrics import adjusted_rand_score

from jephos import BackendExecutor, CostCappedBackend
from jephos.backend.direct_http import DirectHttpBackend
from jephos.primitives.group import Group
from jephos.schema import NoulQ

QUESTION = "Do these two utterances express the same intent?"


async def main_async(args: argparse.Namespace) -> dict:
    test_all, _, _ = load_splits(args.seed)
    rng = random.Random(args.seed)
    by_intent: dict[str, list[str]] = {}
    for text, intent in test_all:
        if intent != "oos":
            by_intent.setdefault(intent, []).append(text)
    chosen = rng.sample(sorted(by_intent), args.intents)
    rows = [(t, i) for i in chosen for t in by_intent[i][: args.per_intent]]
    rng.shuffle(rows)
    texts = [t for t, _ in rows]
    gold = [i for _, i in rows]

    vectors = np.array(list(TextEmbedding(EMBEDDER).embed(texts)))
    similarity = vectors @ vectors.T / (np.linalg.norm(vectors, axis=1)[:, None] * np.linalg.norm(vectors, axis=1)[None, :])
    np.fill_diagonal(similarity, -1)
    order = np.argsort(-similarity, axis=1)

    def blocker(items: list[str], k: int) -> list[list[int]]:
        return [[int(j) for j in order[i][:k]] for i in range(len(items))]

    backend = CostCappedBackend(DirectHttpBackend(), max_usd=args.max_usd, price_per_mtok=JEV_PRICE_PER_MTOK)
    executor = BackendExecutor(backend)
    question = NoulQ(instructions=QUESTION)
    n = len(texts)
    out: dict = {}
    for label_, group in [("all_pairs", Group(question, pack_size=50))] + [
        (f"neighbours_{k}", Group(question, blocker=blocker, neighbours=k, pack_size=50)) for k in args.neighbours
    ]:
        result = await group.run_async(texts, executor)
        out[label_] = {
            "adjusted_rand_index": round(adjusted_rand_score(gold, result.assignment), 4),
            "clusters": len(result.clusters),
            "pairs_judged": result.run.judgments,
            "share_of_all_pairs": round(result.run.judgments / (n * (n - 1) / 2), 3),
            "unjudged_pairs": result.unjudged_pairs,
            "violations": result.violations,
            "input_tokens": result.run.input_tokens,
            "requests": result.run.requests,
            "wall_time_s": round(result.run.wall_time, 1),
        }
    return {
        "dataset": "clinc/clinc_oos/plus (test split)",
        "items": n,
        "gold_clusters": len(chosen),
        "results": out,
        "spent_usd_estimate": round(backend.spent, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--intents", type=int, default=12)
    parser.add_argument("--per-intent", type=int, default=16)
    parser.add_argument("--neighbours", type=int, nargs="+", default=[3, 6, 12])
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-usd", type=float, default=0.2)
    args = parser.parse_args()
    summary = anyio.run(main_async, args)
    (HERE / "results" / "group-clinc.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
