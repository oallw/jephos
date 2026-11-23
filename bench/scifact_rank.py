"""SciFact re-ranking: how to order BM25's top-N candidates for a claim, and how the shape scales with N.

Brute force: one Noul judgment per (claim, abstract) pair, ranked by P(yes); cost is linear in N but is N judgments. Reshapes:
one Choice over all N abstracts (`Rank`), and windows of 10 whose top 3 go to a final Choice (`Rank` with a request cap). Reports
nDCG@10 against SciFact's gold relevance, the BM25 order for reference, cost and request counts, and how much of the pointwise
ordering each reshape keeps.

    uv run --group bench python bench/scifact_rank.py [--queries 60] [--ns 10 50 100]

Needs TYPESAFE_API_KEY and the per-pair answers journaled by an earlier run. Spend-capped.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import re
import statistics
import time
from pathlib import Path

import anyio
from common import JEV_PRICE_PER_MTOK
from datasets import load_dataset
from rank_bm25 import BM25Okapi

from jephos import BackendExecutor, CostCappedBackend, Filter
from jephos.backend.direct_http import DirectHttpBackend
from jephos.primitives.rank import Rank
from jephos.schema import ChoiceQ, NoulQ

HERE = Path(__file__).parent
BEIR = "BeIR/scifact"
BEIR_REVISION = "b3b5335604bf5ee3c4447671af975ea25143d4f5"
QRELS = "BeIR/scifact-qrels"
QRELS_REVISION = "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029"
DOC_CHARS = 1000


def tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def ndcg10(ranked: list[str], gold: set[str]) -> float:
    dcg = sum(1 / math.log2(i + 2) for i, d in enumerate(ranked[:10]) if d in gold)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(gold), 10)))
    return dcg / ideal


def load(n_queries: int, n_max: int, seed: int) -> tuple[dict, list[dict]]:
    corpus = load_dataset(BEIR, "corpus", revision=BEIR_REVISION)["corpus"]
    queries = load_dataset(BEIR, "queries", revision=BEIR_REVISION)["queries"]
    qrels = load_dataset(QRELS, revision=QRELS_REVISION)["test"]
    docs = {r["_id"]: f"{r['title']}. {r['text']}"[:DOC_CHARS] for r in corpus}
    gold: dict[str, set[str]] = {}
    for r in qrels:
        if r["score"] > 0:
            gold.setdefault(str(r["query-id"]), set()).add(str(r["corpus-id"]))
    claims = {r["_id"]: r["text"] for r in queries}
    qids = sorted(q for q in gold if q in claims)
    random.Random(seed).shuffle(qids)
    bm25 = BM25Okapi([tokens(t) for t in docs.values()])
    ids = list(docs)
    out = []
    for qid in qids[:n_queries]:
        scores = bm25.get_scores(tokens(claims[qid]))
        top = sorted(range(len(ids)), key=lambda i: -scores[i])[:n_max]
        out.append({"qid": qid, "claim": claims[qid], "gold": gold[qid], "bm25": [ids[i] for i in top]})
    return docs, out


def bootstrap_ci(values: list[float], seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(values, k=len(values))) for _ in range(1000))
    return means[25], means[974]


def order_by(cands: list[str], score: dict[str, float]) -> list[str]:
    """Descending score; ties keep the candidate list's (BM25) order."""
    position = {d: i for i, d in enumerate(cands)}
    return sorted(cands, key=lambda d: (-score.get(d, 0.0), position[d]))


def paired_diff_ci(a: dict[str, float], b: dict[str, float], seed: int = 0) -> list[float]:
    """Mean and 95% bootstrap interval of a - b over the queries both scored."""
    diffs = [a[q] - b[q] for q in a if q in b]
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(1000))
    return [round(statistics.mean(diffs), 3), round(means[25], 3), round(means[974], 3)]


async def timed_batch(queries: list[dict], work) -> tuple[dict[str, object], float]:  # noqa: ANN001
    """Run `work(query)` for every query concurrently (the executor's limiter bounds the requests); results and wall time."""
    results: dict[str, object] = {}

    async def one(q: dict) -> None:
        results[q["qid"]] = await work(q)

    started = time.monotonic()
    async with anyio.create_task_group() as tg:
        for q in queries:
            tg.start_soon(one, q)
    return results, time.monotonic() - started


async def main_async(args: argparse.Namespace) -> dict:
    n_max = max(args.ns)
    docs, queries = load(args.queries, n_max, args.seed)
    backend = CostCappedBackend(DirectHttpBackend(), max_usd=args.max_usd, price_per_mtok=JEV_PRICE_PER_MTOK)
    executor = BackendExecutor(backend)
    pair_question = NoulQ(instructions="Does this abstract provide evidence that bears on the claim?")

    summary: dict = {
        "dataset": f"{BEIR}@{BEIR_REVISION}",
        "model": "jev-1.14.0",
        "max_in_flight": backend.limits.max_in_flight,
        "n_queries": len(queries),
        "doc_chars": DOC_CHARS,
        "by_n": {},
    }
    for n in args.ns:
        rows: dict[str, dict] = {}
        rankings: dict[str, dict[str, list[str]]] = {}
        recall = statistics.mean(len(set(q["bm25"][:n]) & q["gold"]) / len(q["gold"]) for q in queries)

        def record(name: str, ranked: dict[str, list[str]], usage: dict, wall: float | None) -> None:
            rankings[name] = ranked
            scores = {qid: ndcg10(order, next(q["gold"] for q in queries if q["qid"] == qid)) for qid, order in ranked.items()}
            lo, hi = bootstrap_ci(list(scores.values()))
            rows[name] = {
                "ndcg10": round(statistics.mean(scores.values()), 4),
                "ndcg10_ci95": [round(lo, 3), round(hi, 3)],
                "queries_ranked": len(scores),
                **usage,
                "wall_time_s": None if wall is None else round(wall, 1),
                "_scores": scores,
            }

        record("bm25", {q["qid"]: q["bm25"][:n] for q in queries}, {"requests": 0, "input_tokens": 0, "cost_usd": 0.0}, None)

        async def pointwise(q: dict, n: int = n) -> object:
            items = [f"Claim: {q['claim']}\nAbstract: {docs[d]}" for d in q["bm25"][:n]]
            return await Filter(pair_question, pack_size=args.pair_pack_size).run_async(items, executor)

        results, wall = await timed_batch(queries, pointwise)
        record(
            "one_judgment_per_pair",
            {
                q["qid"]: order_by(
                    q["bm25"][:n], dict(zip(q["bm25"][:n], (p or 0.0 for p in results[q["qid"]].p_yes), strict=True))
                )
                for q in queries
            },
            {
                "requests": sum(r.run.requests for r in results.values()),
                "input_tokens": sum(r.run.input_tokens for r in results.values()),
                "cost_usd": round(sum(r.run.input_tokens for r in results.values()) * JEV_PRICE_PER_MTOK / 1e6, 4),
            },
            wall,
        )

        for variant, cap in [("one_choice_over_n", None)] + (
            [("windowed_choice", args.window_cap)] if args.window_cap and n > args.window_cap else []
        ):

            async def choose(q: dict, n: int = n, cap: int | None = cap) -> object:
                question = ChoiceQ(
                    instructions=f"Claim: {q['claim']}\nWhich abstract is the strongest evidence for or against this claim?",
                    criteria={},
                )
                return await Rank(question, top=n, max_candidates_per_request=cap, render=lambda d: docs[d]).run_async(
                    q["bm25"][:n], executor
                )

            results, wall = await timed_batch(queries, choose)
            ranked = {}
            for q in queries:
                r = results[q["qid"]]
                if not r.failed:
                    head = [q["bm25"][:n][i] for i in r.head]
                    ranked[q["qid"]] = head + [d for d in q["bm25"][:n] if d not in set(head)]
            record(
                variant if cap is None else f"{variant}_cap_{cap}",
                ranked,
                {
                    "requests": sum(r.run.requests for r in results.values()),
                    "input_tokens": sum(r.run.input_tokens for r in results.values()),
                    "cost_usd": round(sum(r.run.input_tokens for r in results.values()) * JEV_PRICE_PER_MTOK / 1e6, 4),
                },
                wall,
            )
        for name, row in rows.items():
            if name != "one_judgment_per_pair":
                row["ndcg10_minus_per_pair_mean_ci95"] = paired_diff_ci(row["_scores"], rows["one_judgment_per_pair"]["_scores"])
        for row in rows.values():
            row.pop("_scores")
        summary["by_n"][str(n)] = {"gold_recall_of_candidates": round(recall, 3), "variants": rows}
    summary["spent_usd_estimate"] = round(backend.spent, 4)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=50)
    parser.add_argument("--ns", type=int, nargs="+", default=[10, 50, 100])
    parser.add_argument(
        "--window-cap", type=int, default=50, help="candidates per request above which Rank uses windows; 0 skips"
    )
    parser.add_argument("--pair-pack-size", type=int, default=25)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-usd", type=float, default=0.35)
    args = parser.parse_args()
    summary = anyio.run(main_async, args)
    (HERE / "results" / "scifact-rank.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
