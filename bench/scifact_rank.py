"""SciFact re-ranking: how to order BM25's top-N candidates for a claim, and how the shape scales with N.

Brute force: one Noul judgment per (claim, abstract) pair, ranked by P(yes); cost is linear in N but is N judgments. Reshapes:
one Choice over all N abstracts (`rank`), and windows of 10 whose top 3 go to a final Choice. Reports nDCG@10 against SciFact's
gold relevance, the BM25 order for reference, cost and request counts, and how much of the pointwise ordering each reshape keeps.

    uv run --group bench python bench/scifact_rank.py [--queries 50] [--ns 10 20 50]

Needs TYPESAFE_API_KEY. Resumable and spend-capped.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import re
import statistics
from pathlib import Path

import anyio
from common import CACHE, JEV_PRICE_PER_MTOK, resumable_run
from datasets import load_dataset
from rank_bm25 import BM25Okapi

from jephos import BackendError, CostCappedBackend, FatalBackendError
from jephos.backend.direct_http import DirectHttpBackend
from jephos.orchestration.runner import Ask
from jephos.primitives.rank import rank_async
from jephos.schema import ChoiceQ, NoulQ

HERE = Path(__file__).parent
BEIR = "BeIR/scifact"
BEIR_REVISION = "b3b5335604bf5ee3c4447671af975ea25143d4f5"
QRELS = "BeIR/scifact-qrels"
QRELS_REVISION = "2938d17dc3b09882fdb8c12bbbe2e2dc0e75a029"
DOC_CHARS = 1000
WINDOW = 10
FINALISTS = 3
CACHE_FILE = CACHE / "scifact-rank-calls.json"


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


def paired_diff_ci(a: dict[str, float], b: dict[str, float], seed: int = 0) -> list[float]:
    """Mean and 95% bootstrap interval of a - b over the queries both scored."""
    diffs = [a[q] - b[q] for q in a if q in b]
    rng = random.Random(seed)
    means = sorted(statistics.mean(rng.choices(diffs, k=len(diffs))) for _ in range(1000))
    return [round(statistics.mean(diffs), 3), round(means[25], 3), round(means[974], 3)]


def load_calls() -> dict:
    return json.loads(CACHE_FILE.read_text()) if CACHE_FILE.exists() else {}


async def choice_call(backend: object, calls: dict, q: dict, cands: list[str], docs: dict) -> dict:
    """One Choice over the candidates, cached on (claim, candidate list)."""
    key = hashlib.sha256(f"{q['qid']}|{','.join(cands)}".encode()).hexdigest()
    if key not in calls:
        question = ChoiceQ(
            instructions=f"Claim: {q['claim']}\nWhich abstract is the strongest evidence for or against this claim?", criteria={}
        )
        try:
            result = await rank_async(cands, question, render=lambda d: docs[d], backend=backend)
            calls[key] = {
                "probs": {d: result.probabilities.get(d, 0.0) for d in cands},
                "in_tokens": result.run.input_tokens,
                "requests": result.run.requests,
                "failed": bool(result.run.failed),
            }
        except FatalBackendError:
            raise
        except (BackendError, ValueError, RuntimeError) as exc:
            calls[key] = {"error": str(exc)[:200], "in_tokens": 0, "requests": 0, "failed": True}
    return calls[key]


def order_by(cands: list[str], score: dict[str, float]) -> list[str]:
    """Descending score; ties keep the candidate list's (BM25) order."""
    position = {d: i for i, d in enumerate(cands)}
    return sorted(cands, key=lambda d: (-score.get(d, 0.0), position[d]))


async def main_async(args: argparse.Namespace) -> dict:
    CACHE.mkdir(exist_ok=True)
    n_max = max(args.ns)
    docs, queries = load(args.queries, n_max, args.seed)

    asks, ask_of = [], {}
    for q in queries:
        for d in q["bm25"]:
            key = hashlib.sha256(f"{q['qid']}|{d}|pointwise".encode()).hexdigest()
            question = NoulQ(
                instructions={
                    "question": f"Does this abstract provide evidence that bears on the claim: {q['claim']}",
                    "item": docs[d],
                }
            )
            asks.append(Ask(key=key, question=question))
            ask_of[(q["qid"], d)] = key
    point = await resumable_run(
        asks, journal=CACHE / "scifact-pointwise.jsonl", name="scifact-pointwise", pack_size=20, max_usd=args.max_usd_pointwise
    )
    point_score = {k: v.noul for k, v in point.answers.items()}
    chars_total = sum(len(docs[d]) for q in queries for d in q["bm25"])

    calls = load_calls()
    backend = CostCappedBackend(DirectHttpBackend(), max_usd=args.max_usd_choice, price_per_mtok=JEV_PRICE_PER_MTOK)
    limiter = anyio.CapacityLimiter(8)
    stopped: str | None = None
    results: dict[tuple[str, int, str], dict] = {}

    async def per_query(q: dict) -> None:
        nonlocal stopped
        async with limiter:
            try:
                for n in args.ns:
                    cands = q["bm25"][:n]
                    call = await choice_call(backend, calls, q, cands, docs)
                    results[(q["qid"], n, "choice")] = {"call": call, "cands": cands}
                    if n == args.window_n:
                        windows = [cands[i : i + WINDOW] for i in range(0, n, WINDOW)]
                        locals_ = [await choice_call(backend, calls, q, w, docs) for w in windows]
                        local = {d: p for c in locals_ for d, p in c.get("probs", {}).items()}
                        finalists = [
                            d for w, c in zip(windows, locals_, strict=True) for d in order_by(w, c.get("probs", {}))[:FINALISTS]
                        ]
                        final = await choice_call(backend, calls, q, finalists, docs)
                        results[(q["qid"], n, "windowed")] = {
                            "calls": locals_ + [final],
                            "cands": cands,
                            "local": local,
                            "finalists": finalists,
                            "final": final,
                        }
            except FatalBackendError as exc:
                stopped = str(exc)

    async with anyio.create_task_group() as tg:
        for q in queries:
            tg.start_soon(per_query, q)
    CACHE_FILE.write_text(json.dumps(calls))

    summary: dict = {
        "dataset": f"{BEIR}@{BEIR_REVISION}",
        "n_queries": len(queries),
        "doc_chars": DOC_CHARS,
        "stopped": stopped,
        "by_n": {},
    }
    for n in args.ns:
        rows: dict[str, dict] = {}
        per_query: dict[str, dict[str, float]] = {}
        recall = statistics.mean(len(set(q["bm25"][:n]) & q["gold"]) / len(q["gold"]) for q in queries)

        def record(
            name: str, rankings: dict[str, list[str]], tokens_per_q: float, requests_per_q: float, ref: dict[str, list[str]]
        ) -> None:
            scores = [ndcg10(rankings[q["qid"]], q["gold"]) for q in queries if q["qid"] in rankings]
            lo, hi = bootstrap_ci(scores) if scores else (0.0, 0.0)
            per_query[name] = {q["qid"]: ndcg10(rankings[q["qid"]], q["gold"]) for q in queries if q["qid"] in rankings}
            both = [q["qid"] for q in queries if q["qid"] in rankings]
            rows[name] = {
                "n_queries": len(scores),
                "ndcg10": round(statistics.mean(scores), 3) if scores else None,
                "ndcg10_ci95": [round(lo, 3), round(hi, 3)],
                "input_tokens_per_query": round(tokens_per_q),
                "requests_per_query": round(requests_per_q, 1),
                "cost_per_1k_queries_usd": round(tokens_per_q * JEV_PRICE_PER_MTOK / 1e6 * 1000, 2),
                "top1_agrees_with_pointwise": round(statistics.mean(rankings[i][0] == ref[i][0] for i in both), 3)
                if both
                else None,
                "top10_overlap_with_pointwise": round(
                    statistics.mean(len(set(rankings[i][:10]) & set(ref[i][:10])) / 10 for i in both), 3
                )
                if both
                else None,
            }

        bm25_rank = {q["qid"]: q["bm25"][:n] for q in queries}
        point_rank = {
            q["qid"]: order_by(
                q["bm25"][:n],
                {d: point_score[ask_of[(q["qid"], d)]] for d in q["bm25"][:n] if ask_of[(q["qid"], d)] in point_score},
            )
            for q in queries
        }
        share = statistics.mean(sum(len(docs[d]) for d in q["bm25"][:n]) for q in queries) / (chars_total / len(queries))
        point_tokens = (point.spent_usd / JEV_PRICE_PER_MTOK * 1e6 / len(queries)) * share
        record("bm25", bm25_rank, 0, 0, point_rank)
        record("pointwise_noul", point_rank, point_tokens, math.ceil(n / 20), point_rank)

        ok = [q for q in queries if (q["qid"], n, "choice") in results and not results[(q["qid"], n, "choice")]["call"]["failed"]]
        if ok:
            choice_rank = {q["qid"]: order_by(q["bm25"][:n], results[(q["qid"], n, "choice")]["call"]["probs"]) for q in ok}
            record(
                "choice_over_n",
                choice_rank,
                statistics.mean(results[(q["qid"], n, "choice")]["call"]["in_tokens"] for q in ok),
                1,
                point_rank,
            )
        failed = len(queries) - len(ok)
        wins = [
            q
            for q in queries
            if (q["qid"], n, "windowed") in results and not any(c["failed"] for c in results[(q["qid"], n, "windowed")]["calls"])
        ]
        if wins:
            win_rank = {}
            for q in wins:
                r = results[(q["qid"], n, "windowed")]
                head = order_by(r["finalists"], r["final"]["probs"])
                rest = order_by([d for d in r["cands"] if d not in set(head)], r["local"])
                win_rank[q["qid"]] = head + rest
            record(
                "windowed_choice",
                win_rank,
                statistics.mean(sum(c["in_tokens"] for c in results[(q["qid"], n, "windowed")]["calls"]) for q in wins),
                statistics.mean(len(results[(q["qid"], n, "windowed")]["calls"]) for q in wins),
                point_rank,
            )
        for name, row in rows.items():
            if name != "pointwise_noul" and per_query.get(name):
                row["ndcg10_minus_pointwise_mean_ci95"] = paired_diff_ci(per_query[name], per_query["pointwise_noul"])
        summary["by_n"][str(n)] = {
            "gold_recall_of_candidates": round(recall, 3),
            "choice_over_n_failed_queries": failed,
            "variants": rows,
        }
    summary["pointwise_spent_usd"] = point.spent_usd
    summary["choice_spent_usd_this_run"] = round(backend.spent, 4)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--queries", type=int, default=80)
    parser.add_argument("--ns", type=int, nargs="+", default=[10, 20, 50, 100])
    parser.add_argument("--window-n", type=int, default=50, help="candidate count at which the windowed variant runs")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-usd-pointwise", type=float, default=0.10)
    parser.add_argument("--max-usd-choice", type=float, default=0.20)
    args = parser.parse_args()
    summary = anyio.run(main_async, args)
    (HERE / "results" / "scifact-rank.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
