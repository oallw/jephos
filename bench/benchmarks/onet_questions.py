"""Many questions about one document: how far do packed answers drift from one-question-per-request, and what does packing save?

EvalSafe O*NET (TypeSafe, Apache-2.0, on Hugging Face) has synthetic workplace documents with 50 yes/no, ordinal-score and choice
questions each, and a reference answer per question taken from the consensus of two other models. A request carries one document
once plus up to `pack_size` of its questions, so packing divides the document's tokens across the questions. Packing here is the
library's own round packing with the document as the shared state. Brute force is one question per request, run twice on some
documents so the model's own run-to-run noise is known. Per pack size the script reports requests, input tokens, wall time,
the share of questions whose top answer differs from the brute force (flip rate), the mean total-variation distance between
answer distributions, and agreement of the top answer with the reference consensus. Questions the two reference models disagreed
on are left out.

    uv run --group bench python bench/run.py run onet-questions -- [--docs 6] [--repeat-docs 3] [--packs 5 10 25 50]
        [--vendor openrouter --model liquid/d1.2-ultra --docs 3 --repeat-docs 0]

Needs TYPESAFE_API_KEY (or the vendor's key). Spend-capped. The default run (Jev, seed 0, 6 documents) writes
results/onet-questions.json; any other model, seed or size writes results/runs/onet-questions.<model>.seed<k>.json.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections import defaultdict

import anyio
from datasets import load_dataset
from runs import add_model_args, is_primary, make_backend, model_id, out_path, run_cost

from jephos import BackendExecutor
from jephos.algorithm import Round
from jephos.orchestration.runner import Ask
from jephos.schema import Answer, ChoiceQ, NoulCriteria, NoulQ, Question, ScoreQ

REPO = "typesafeAI/evalsafe-onet"
DEFAULT_DOCS = 6


def build_question(row: dict) -> Question:
    spec = json.loads(row["question_json"])
    if row["kind"] == "noul":
        by_value = {level["value"]: level["description"] for level in spec["levels"]}
        return NoulQ(instructions=spec["instruction"], criteria=NoulCriteria(true=by_value[1], false=by_value[0]))
    if row["kind"] == "choice":
        return ChoiceQ(instructions=spec["instruction"], criteria={c["name"]: c["description"] for c in spec["choices"]})
    levels = sorted(spec["levels"], key=lambda level: level["value"])
    return ScoreQ(instructions=spec["instruction"], criteria=[level["description"] for level in levels])


def reference(row: dict) -> dict[str, float]:
    """The consensus distribution over answers, keyed like `distribution` keys a model's answer."""
    c = json.loads(row["consensus"]) if isinstance(row["consensus"], str) else row["consensus"]
    return {str(p["option"]).lower(): p["probability"] for p in c["probabilities"]}


def distribution(kind: str, answer: Answer) -> dict[str, float]:
    if kind == "noul":
        return {"true": answer.noul, "false": 1 - answer.noul}
    return {str(k).lower(): v for k, v in answer.probabilities.items()}


def load(docs: int, seed: int) -> list[tuple[str, list[dict]]]:
    questions = load_dataset(REPO, "questions", split="test")
    cases = load_dataset(REPO, "cases", split="test")
    text = {c["case_id"]: json.loads(c["input_json"]) for c in cases}
    by_case: dict[str, list[dict]] = defaultdict(list)
    for row in questions:
        if row["reference_disagreement"] is None or row["consensus"] is None:
            continue
        by_case[row["case_id"]].append(dict(row))
    ids = sorted(by_case)
    random.Random(seed).shuffle(ids)
    return [(text[i], by_case[i]) for i in ids[:docs]]


def top(dist: dict[str, float]) -> str:
    return max(dist, key=lambda k: dist[k])


def tv(a: dict[str, float], b: dict[str, float]) -> float:
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in set(a) | set(b))


async def run_all(
    executor: BackendExecutor, documents: list[tuple[str, list[dict]]], pack: int
) -> dict[tuple[int, str], dict[str, float]]:
    out: dict[tuple[int, str], dict[str, float]] = {}

    async def one(index: int, doc: str, rows: list[dict]) -> None:
        asks = [Ask(key=r["question_instance_id"], question=build_question(r)) for r in rows]
        result = await executor.run(Round(asks, state=doc, pack_size=pack, fresh=True))
        for r in rows:
            answer = result.answers.get(r["question_instance_id"])
            if answer is not None:
                out[(index, r["question_instance_id"])] = distribution(r["kind"], answer)

    async with anyio.create_task_group() as group:
        for index, (doc, rows) in enumerate(documents):
            group.start_soon(one, index, doc, rows)
    return out


async def main_async(args: argparse.Namespace) -> dict:
    documents = load(args.docs, args.seed)
    rows = {(i, r["question_instance_id"]): r for i, (_, rs) in enumerate(documents) for r in rs}
    ref = {k: reference(r) for k, r in rows.items()}
    backend = make_backend(args)
    executor = BackendExecutor(backend)
    errors: dict[str, str] = {}
    runs: dict[str, tuple[dict, dict]] = {}
    plan = [("pack_1_run_a", 1, documents)]
    if args.repeat_docs:
        plan.append(("pack_1_run_b", 1, documents[: args.repeat_docs]))
    plan += [(f"pack_{p}", p, documents) for p in args.packs]
    for name, pack, docs in plan:
        before = executor.totals()
        try:
            answers = await run_all(executor, docs, pack)
        except Exception as error:  # noqa: BLE001 - a vendor failure is a result of the run, recorded rather than hidden
            errors[name] = f"{type(error).__name__}: {str(error)[:300]}"
            continue
        after = executor.totals()
        usage = {
            "requests": after.requests - before.requests,
            "input_tokens": after.input_tokens - before.input_tokens,
            "wall_time_s": round(after.wall_time - before.wall_time, 1),
        }
        usage["cost_usd"] = round(
            run_cost(
                usage["input_tokens"], None if after.cost is None else after.cost - (before.cost or 0.0), args.price_per_mtok
            ),
            4,
        )
        runs[name] = (answers, usage)
    base = runs["pack_1_run_a"][0]

    def compare(first: dict, other: dict) -> dict:
        keys = [k for k in first if k in other]
        by_kind: dict[str, list[bool]] = defaultdict(list)
        flips = []
        for k in keys:
            flipped = top(first[k]) != top(other[k])
            flips.append(flipped)
            by_kind[rows[k]["kind"]].append(flipped)
        return {
            "questions": len(keys),
            "flip_rate": round(statistics.mean(flips), 4),
            "flip_rate_by_kind": {kind: round(statistics.mean(v), 4) for kind, v in sorted(by_kind.items())},
            "mean_tv_distance": round(statistics.mean(tv(first[k], other[k]) for k in keys), 4),
        }

    out = {}
    for name, (answers, usage) in runs.items():
        keys = list(answers)
        out[name] = {
            **usage,
            "answered": len(keys),
            "agreement_with_reference": round(statistics.mean(top(answers[k]) == top(ref[k]) for k in keys), 4),
        }
        if name != "pack_1_run_a":
            out[name].update(compare(base, answers))
    return {
        "model": model_id(args),
        "vendor": args.vendor,
        "seed": args.seed,
        "price_per_mtok": args.price_per_mtok,
        "max_in_flight": backend.limits.max_in_flight,
        "dataset": REPO,
        "documents": len(documents),
        "questions": len(rows),
        "kinds": {k: sum(1 for r in rows.values() if r["kind"] == k) for k in ("noul", "choice", "score")},
        "repeat_documents": args.repeat_docs,
        "runs": out,
        "errors": errors,
        "spent_usd_estimate": round(backend.spent, 4),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--docs", type=int, default=DEFAULT_DOCS)
    parser.add_argument("--repeat-docs", type=int, default=3, help="documents whose brute force is run a second time (0: none)")
    parser.add_argument("--packs", type=int, nargs="+", default=[5, 10, 25, 50])
    add_model_args(parser)
    parser.add_argument("--max-usd", type=float, default=0.06)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    primary = is_primary(args, DEFAULT_DOCS, args.docs)
    summary = anyio.run(main_async, args)
    path = out_path(args, "onet-questions", primary)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
