"""When2Call: classify what kind of reply a tool-calling request needs, and how far packing drifts from one request per task.

NVIDIA's When2Call (CC BY 4.0, on Hugging Face) gives a user request plus the tools on offer and one correct reply type: answer
directly, call a tool, ask for more information, or say it cannot answer. Each task here is a four-way Choice question over the
request and its tool list; unlike the O*NET documents, no two tasks share any text, so packing can only save per-request
overhead, not repeated content. Brute force is one task per request, run twice so the model's run-to-run noise is known. Per pack
size the script reports requests, input tokens, wall time, accuracy against the gold reply type and the share of tasks whose
answer differs from the brute force (flip rate).

    uv run --group bench python bench/run.py run when2call-pack -- [--tasks 150] [--packs 5 25]
        [--vendor openrouter --model liquid/d1.2-ultra --tasks 60]

Needs TYPESAFE_API_KEY (or the vendor's key). Spend-capped. The default run (Jev, seed 0) writes results/when2call-pack.json;
any other model, seed or size writes results/runs/when2call-pack.<model>.seed<k>.json.
"""

from __future__ import annotations

import argparse
import ast
import json
import random
import statistics

import anyio
from datasets import load_dataset
from runs import add_model_args, is_primary, make_backend, model_id, out_path, run_cost

from jephos import BackendExecutor
from jephos.primitives.label import Label
from jephos.schema import ChoiceQ

DEFAULT_TASKS = 150
QUESTION = "Given the user's request and the tools on offer, what is the right kind of reply?"
CRITERIA = {
    "direct": "Answer the request directly in words, without calling a tool.",
    "tool_call": "Call one of the tools, because it fits the request and every required parameter is given.",
    "request_for_info": "Ask the user for information a required parameter is missing.",
    "cannot_answer": "Say the request cannot be done: no tool fits it, or it is out of scope.",
}
MAX_TOOL_CHARS = 1500


def render(row: dict) -> str:
    tools = []
    for raw in ast.literal_eval(row["tools"]) if isinstance(row["tools"], str) else row["tools"]:
        spec = json.loads(raw) if isinstance(raw, str) else raw
        params = ", ".join(spec.get("parameters", {}).get("properties", {}))
        tools.append(f"- {spec['name']}({params}): {spec.get('description', '')}")
    listing = "\n".join(tools)[:MAX_TOOL_CHARS]
    return f"User request: {row['question']}\nTools on offer:\n{listing}"


def load(tasks: int, seed: int) -> tuple[list[str], list[str]]:
    data = load_dataset("nvidia/When2Call", "test", split="mcq")
    by_class: dict[str, list[dict]] = {}
    for row in data:
        by_class.setdefault(row["correct_answer"], []).append(dict(row))
    rng = random.Random(seed)
    per = tasks // len(by_class)
    picked = []
    for name in sorted(by_class):
        rng.shuffle(by_class[name])
        picked += by_class[name][:per]
    rng.shuffle(picked)
    return [render(r) for r in picked], [r["correct_answer"] for r in picked]


async def main_async(args: argparse.Namespace) -> dict:
    items, gold = load(args.tasks, args.seed)
    question = ChoiceQ(instructions=QUESTION, criteria=CRITERIA)
    backend = make_backend(args)
    executor = BackendExecutor(backend)
    errors: dict[str, str] = {}
    runs: dict[str, tuple[list, dict]] = {}
    for name, pack in [("pack_1_run_a", 1), ("pack_1_run_b", 1)] + [(f"pack_{p}", p) for p in args.packs]:
        try:
            result = await Label(question, pack_size=pack).run_async(items, executor)
        except Exception as error:  # noqa: BLE001 - a vendor failure is a result of the run, recorded rather than hidden
            errors[name] = f"{type(error).__name__}: {str(error)[:300]}"
            continue
        usage = result.run
        runs[name] = (
            list(result.outcomes),
            {
                "requests": usage.requests,
                "input_tokens": usage.input_tokens,
                "wall_time_s": round(usage.wall_time, 1),
                "cost_usd": round(run_cost(usage.input_tokens, usage.cost, args.price_per_mtok), 4),
                "failed": len(result.failed),
            },
        )
    base = runs["pack_1_run_a"][0]
    out = {}
    for name, (labels, usage) in runs.items():
        out[name] = {**usage, "accuracy_vs_gold": round(statistics.mean(a == g for a, g in zip(labels, gold, strict=True)), 4)}
        if name != "pack_1_run_a":
            out[name]["flip_rate"] = round(statistics.mean(a != b for a, b in zip(base, labels, strict=True)), 4)
    return {
        "model": model_id(args),
        "vendor": args.vendor,
        "seed": args.seed,
        "price_per_mtok": args.price_per_mtok,
        "max_in_flight": backend.limits.max_in_flight,
        "dataset": "nvidia/When2Call (test config, mcq split), balanced by reply type",
        "tasks": len(items),
        "runs": out,
        "errors": errors,
        "spent_usd_estimate": round(backend.spent, 4),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", type=int, default=DEFAULT_TASKS)
    parser.add_argument("--packs", type=int, nargs="+", default=[5, 25])
    add_model_args(parser)
    parser.add_argument("--max-usd", type=float, default=0.03)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    primary = is_primary(args, DEFAULT_TASKS, args.tasks)
    summary = anyio.run(main_async, args)
    path = out_path(args, "when2call-pack", primary)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
