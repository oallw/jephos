"""Group on CLINC150: cluster utterances without being told the intents, with and without blocking.

Utterances from a few intents are shuffled together; the gold partition is the intent. Brute force judges every pair ("do these
express the same intent?"); the reshape judges only each utterance's nearest neighbours by text embedding (the caller's blocker,
not part of jephos) and lets clustering fill in the rest. Reports adjusted Rand index against the gold partition, pairs judged,
violations, and cost, for all pairs and for several neighbour counts.

    uv run --group bench python bench/run.py run group-clinc -- [--intents 12] [--per-intent 16] [--neighbours 3 6 12]
    uv run --group bench python bench/run.py run group-clinc -- --offline [--clustering local_search]
    uv run --group bench python bench/run.py run group-clinc -- --intents 8 --per-intent 12 --seed 1 --vendor openrouter
        --model liquid/d1.2-ultra --price-per-mtok 0.042

A live run saves every judged P(same), the gold labels and the neighbour lists to bench/.cache/group-clinc-pairs.json;
`--offline` re-clusters those saved judgments instead of asking again (free, and what bench/group_clustering.py compares
clustering methods on). Usage fields of an offline summary are the live run's.

Needs TYPESAFE_API_KEY (or the vendor's key) for a live run. Spend-capped. The default run (Jev, seed 0, 12 x 16 items) writes
results/group-clinc.json; any other model, seed or size writes results/runs/group-clinc.<model>.seed<k>.json (clustered with
the chosen method, plus pivot for comparison) and saves its pairs under a name of its own, with failures recorded under `errors`.
"""

from __future__ import annotations

import argparse
import json
import random
import re
import time
from pathlib import Path

import anyio
import numpy as np
from clinc150_choice import load_splits
from clinc150_reshape import EMBEDDER
from common import CACHE
from runs import add_model_args, is_primary, make_backend, model_id, out_path
from sklearn.metrics import adjusted_rand_score

from jephos.primitives.group import CLUSTERINGS, cluster, count_violations

QUESTION = "Do these two utterances express the same intent?"
PAIRS = CACHE / "group-clinc-pairs.json"
DEFAULT_ITEMS = 12 * 16


def sample(args: argparse.Namespace) -> tuple[list[str], list[str]]:
    test_all, _, _ = load_splits(args.seed)
    rng = random.Random(args.seed)
    by_intent: dict[str, list[str]] = {}
    for text, intent in test_all:
        if intent != "oos":
            by_intent.setdefault(intent, []).append(text)
    chosen = rng.sample(sorted(by_intent), args.intents)
    rows = [(t, i) for i in chosen for t in by_intent[i][: args.per_intent]]
    rng.shuffle(rows)
    return [t for t, _ in rows], [i for _, i in rows]


def neighbour_order(texts: list[str], k: int) -> list[list[int]]:
    """Each position's k nearest other positions by cosine similarity of the embedding, nearest first."""
    from fastembed import TextEmbedding

    vectors = np.array(list(TextEmbedding(EMBEDDER).embed(texts)))
    unit = vectors / np.linalg.norm(vectors, axis=1)[:, None]
    similarity = unit @ unit.T
    np.fill_diagonal(similarity, -np.inf)
    return [[int(j) for j in row[:k]] for row in np.argsort(-similarity, axis=1)]


async def run_live(args: argparse.Namespace, primary: bool) -> dict:
    from jephos import BackendExecutor
    from jephos.primitives.group import Group
    from jephos.schema import NoulQ

    texts, gold = sample(args)
    order = neighbour_order(texts, max(args.neighbours))

    def blocker(items: list[str], k: int) -> list[list[int]]:
        return [row[:k] for row in order]

    backend = make_backend(args)
    executor = BackendExecutor(backend)
    question = NoulQ(instructions=QUESTION)
    saved: dict = {
        "dataset": "clinc/clinc_oos/plus (test split)",
        "texts": texts,
        "gold": gold,
        "neighbours": order,
        "runs": {},
        "errors": {},
    }
    pairs_path = PAIRS if primary else pairs_path_for(args)
    for label_, group in [("all_pairs", Group(question, pack_size=50))] + [
        (f"neighbours_{k}", Group(question, blocker=blocker, neighbours=k, pack_size=50)) for k in args.neighbours
    ]:
        try:
            result = await group.run_async(texts, executor)
        except Exception as error:  # noqa: BLE001 - a vendor failure is a result of the run, recorded rather than hidden
            if primary:
                raise
            saved["errors"][label_] = f"{type(error).__name__}: {str(error)[:300]}"
            continue
        if result.unjudged_pairs and label_ == "all_pairs":
            saved["errors"][label_] = f"{result.unjudged_pairs} pairs unjudged (failed judgments)"
        saved["runs"][label_] = {
            "neighbours": None if label_ == "all_pairs" else int(label_.split("_")[1]),
            "pairs": [[i, j, p] for (i, j), p in sorted(result.p_same.items())],
            "pairs_judged": result.run.judgments,
            "input_tokens": result.run.input_tokens,
            "requests": result.run.requests,
            "wall_time_s": round(result.run.wall_time, 1),
        }
        saved["spent_usd_estimate"] = round(backend.spent, 4)
        pairs_path.parent.mkdir(parents=True, exist_ok=True)
        pairs_path.write_text(json.dumps(saved) + "\n")
    return saved


def pairs_path_for(args: argparse.Namespace) -> Path:
    slug = re.sub(r"[^a-z0-9.]+", "-", model_id(args).lower()).strip("-")
    return CACHE / f"group-clinc-pairs.{slug}.seed{args.seed}.json"


def summarize(saved: dict, clustering: str, same_above: float, *, offline: bool) -> dict:
    gold = saved["gold"]
    n = len(gold)
    out: dict = {}
    for label_, run in saved["runs"].items():
        p_same = {(i, j): p for i, j, p in run["pairs"]}
        started = time.perf_counter()
        clusters = cluster(n, p_same, same_above, clustering)
        assignment = [0] * n
        for index, members in enumerate(clusters):
            for i in members:
                assignment[i] = index
        out[label_] = {
            "adjusted_rand_index": round(adjusted_rand_score(gold, assignment), 4),
            "clusters": len(clusters),
            "pairs_judged": run["pairs_judged"],
            "share_of_all_pairs": round(run["pairs_judged"] / (n * (n - 1) / 2), 3),
            "unjudged_pairs": n * (n - 1) // 2 - len(p_same),
            "violations": count_violations(n, p_same, same_above),
            "input_tokens": run["input_tokens"],
            "requests": run["requests"],
            "wall_time_s": run["wall_time_s"],
            "clustering_time_s": round(time.perf_counter() - started, 3),
        }
    return {
        "dataset": saved["dataset"],
        "items": n,
        "gold_clusters": len(set(gold)),
        "clustering": clustering,
        "same_above": same_above,
        "offline_from_saved_pairs": offline,
        "results": out,
        "spent_usd_estimate": saved["spent_usd_estimate"],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--intents", type=int, default=12)
    parser.add_argument("--per-intent", type=int, default=16)
    parser.add_argument("--neighbours", type=int, nargs="+", default=[3, 6, 12])
    add_model_args(parser)
    parser.add_argument("--max-usd", type=float, default=0.07)
    parser.add_argument("--clustering", choices=CLUSTERINGS, default="local_search")
    parser.add_argument("--same-above", type=float, default=0.5)
    parser.add_argument("--offline", action="store_true", help="re-cluster the saved judgments instead of asking again")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    primary = is_primary(args, DEFAULT_ITEMS, args.intents * args.per_intent)
    if args.offline:
        saved = json.loads((PAIRS if primary else pairs_path_for(args)).read_text())
    else:
        saved = anyio.run(run_live, args, primary)
    summary = summarize(saved, args.clustering, args.same_above, offline=args.offline)
    if not primary:
        summary = {
            "model": model_id(args),
            "vendor": args.vendor,
            "seed": args.seed,
            "price_per_mtok": args.price_per_mtok,
            "intents": args.intents,
            "per_intent": args.per_intent,
            **summary,
            "results_pivot": summarize(saved, "pivot", args.same_above, offline=args.offline)["results"],
            "errors": saved.get("errors", {}),
        }
    path = out_path(args, "group-clinc", primary)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
