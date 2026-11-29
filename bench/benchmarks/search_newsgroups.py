"""Search on a real hierarchy: 20 Newsgroups posts routed to their group through the topic tree (topic, then group).

19 of the 20 groups (misc.forsale, a group with no topic siblings, is left out) sit under five topics taken from the group
names: comp (5 groups), rec (4), sci (4), politics (3: the talk.politics groups) and religion (3: alt.atheism,
soc.religion.christian, talk.religion.misc). A post is routed by one Choice per level. The reference is a single flat Choice over
all 19 groups, which fits in one question here; the reshapes walk the tree at beam 1, 2 and 3 or at the beam `Search.fit` chooses.
Reports leaf (group) accuracy against the gold group, topic accuracy, agreement with the flat answer, judgments, requests, input
tokens and wall time.

    uv run --group bench python bench/run.py run search-newsgroups -- [--posts 120] [--fit-posts 40]
        [--vendor openrouter --model liquid/d1.2-ultra --posts 40 --fit-posts 20]

Needs TYPESAFE_API_KEY (or the vendor's key). Spend-capped. The default run (Jev, seed 0) writes results/search-newsgroups.json;
any other model, seed or size writes results/runs/search-newsgroups.<model>.seed<k>.json. The posts are downloaded at first use
by scikit-learn (headers, footers and quotes removed) and cut to 700 characters.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics

import anyio
from runs import add_model_args, is_primary, make_backend, model_id, out_path, run_cost
from sklearn.datasets import fetch_20newsgroups

from jephos import BackendExecutor
from jephos.primitives.label import Label
from jephos.primitives.search import Search
from jephos.schema import ChoiceQ

DEFAULT_POSTS = 120
MAX_CHARS = 700
QUESTION = "Which newsgroup or topic does this post belong in?"
TOPICS = {
    "comp": ["comp.graphics", "comp.os.ms-windows.misc", "comp.sys.ibm.pc.hardware", "comp.sys.mac.hardware", "comp.windows.x"],
    "rec": ["rec.autos", "rec.motorcycles", "rec.sport.baseball", "rec.sport.hockey"],
    "sci": ["sci.crypt", "sci.electronics", "sci.med", "sci.space"],
    "politics": ["talk.politics.guns", "talk.politics.mideast", "talk.politics.misc"],
    "religion": ["alt.atheism", "soc.religion.christian", "talk.religion.misc"],
}
GROUPS = [g for groups in TOPICS.values() for g in groups]
TOPIC_OF = {g: t for t, groups in TOPICS.items() for g in groups}
Node = tuple[str, ...]


class NewsgroupTree:
    def root(self) -> Node:
        return ()

    def children(self, node: Node) -> list[Node]:
        if not node:
            return [(t,) for t in TOPICS]
        return [(node[0], g) for g in TOPICS[node[0]]] if len(node) == 1 else []

    def describe(self, node: Node) -> str:
        return node[-1]

    def is_leaf(self, node: Node) -> bool:
        return len(node) == 2


def load(posts: int, seed: int) -> tuple[list[str], list[str]]:
    data = fetch_20newsgroups(subset="test", remove=("headers", "footers", "quotes"))
    names = data.target_names
    pool = [
        (" ".join(text.split())[:MAX_CHARS], names[t])
        for text, t in zip(data.data, data.target, strict=True)
        if names[t] in TOPIC_OF and len(text.split()) >= 20
    ]
    random.Random(seed).shuffle(pool)
    chosen = pool[:posts]
    return [t for t, _ in chosen], [g for _, g in chosen]


def usage_row(usage: object, price: float) -> dict:
    return {
        "judgments": usage.judgments,  # type: ignore[attr-defined]
        "requests": usage.requests,  # type: ignore[attr-defined]
        "input_tokens": usage.input_tokens,  # type: ignore[attr-defined]
        "cost_usd": round(run_cost(usage.input_tokens, usage.cost, price), 4),  # type: ignore[attr-defined]
        "wall_time_s": round(usage.wall_time, 1),  # type: ignore[attr-defined]
    }


async def main_async(args: argparse.Namespace) -> dict:
    posts, gold = load(args.posts + args.fit_posts, args.seed)
    fit_posts, posts, gold = posts[: args.fit_posts], posts[args.fit_posts :], gold[args.fit_posts :]
    backend = make_backend(args)
    executor = BackendExecutor(backend)
    errors: dict[str, str] = {}
    runs: dict[str, dict] = {}

    flat_labels: list[str | None] = []
    try:
        flat = await Label(ChoiceQ(instructions=QUESTION, criteria={g: g for g in GROUPS})).run_async(posts, executor)
        flat_labels = list(flat.outcomes)
        runs["flat_choice_over_19_groups"] = {
            "leaf_accuracy": round(statistics.mean(a == g for a, g in zip(flat_labels, gold, strict=True)), 4),
            "topic_accuracy": round(
                statistics.mean(a is not None and TOPIC_OF[a] == TOPIC_OF[g] for a, g in zip(flat_labels, gold, strict=True)), 4
            ),
            **usage_row(flat.run, args.price_per_mtok),
        }
    except Exception as error:  # noqa: BLE001 - a vendor failure is a result of the run, recorded rather than hidden
        errors["flat"] = f"{type(error).__name__}: {str(error)[:300]}"

    question = ChoiceQ(instructions=QUESTION, criteria={})

    async def walk(name: str, searcher: Search) -> None:
        try:
            result = await searcher.run_async(posts, executor)
        except Exception as error:  # noqa: BLE001
            errors[name] = f"{type(error).__name__}: {str(error)[:300]}"
            return
        leaves = [leaf[1] if leaf else None for leaf in result.leaves]
        runs[name] = {
            "leaf_accuracy": round(statistics.mean(a == g for a, g in zip(leaves, gold, strict=True)), 4),
            "topic_accuracy": round(
                statistics.mean(a is not None and TOPIC_OF[a] == TOPIC_OF[g] for a, g in zip(leaves, gold, strict=True)), 4
            ),
            **(
                {"agreement_with_flat": round(statistics.mean(a == b for a, b in zip(leaves, flat_labels, strict=True)), 4)}
                if flat_labels
                else {}
            ),
            **usage_row(result.run, args.price_per_mtok),
        }

    for beam in args.beams:
        await walk(f"beam_{beam}", Search(NewsgroupTree(), question, beam=beam))

    out: dict = {}
    before = executor.totals()
    try:
        fitted = await Search(NewsgroupTree(), question).fit_async(fit_posts, executor, tolerance=args.tolerance, seed=args.seed)
    except Exception as error:  # noqa: BLE001
        errors["fit"] = f"{type(error).__name__}: {str(error)[:300]}"
    else:
        after = executor.totals()
        out["fit"] = {
            "requests": after.requests - before.requests,
            "input_tokens": after.input_tokens - before.input_tokens,
            "cost_usd": round(
                run_cost(
                    after.input_tokens - before.input_tokens,
                    None if after.cost is None else after.cost - (before.cost or 0.0),
                    args.price_per_mtok,
                ),
                4,
            ),
        }
        plan = fitted.plan
        assert plan is not None
        out["plan"] = {
            "knobs": dict(plan.knobs),
            "quality_kept": round(plan.quality_kept, 4),
            "quality_lower": round(plan.quality_lower, 4),
            "cost_ratio": round(plan.cost_ratio, 4),
            "metric": plan.metric,
            "candidates": [
                {
                    "knobs": dict(c.knobs),
                    "quality_kept": round(c.quality_kept, 4),
                    "quality_lower": None if c.quality_lower is None else round(c.quality_lower, 4),
                    "note": c.note,
                }
                for c in plan.candidates
            ],
        }
        await walk("with_fitted_plan", fitted)
    return {
        "model": model_id(args),
        "vendor": args.vendor,
        "seed": args.seed,
        "price_per_mtok": args.price_per_mtok,
        "max_in_flight": backend.limits.max_in_flight,
        "dataset": "20 Newsgroups (test split), 19 groups under 5 topics",
        "posts": len(posts),
        "fit_posts": len(fit_posts),
        "tolerance": args.tolerance,
        **out,
        "runs": runs,
        "errors": errors,
        "spent_usd_estimate": round(backend.spent, 4),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--posts", type=int, default=DEFAULT_POSTS)
    parser.add_argument("--fit-posts", type=int, default=40)
    parser.add_argument("--beams", type=int, nargs="+", default=[1, 2, 3])
    parser.add_argument("--tolerance", type=float, default=0.97)
    add_model_args(parser)
    parser.add_argument("--max-usd", type=float, default=0.03)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    primary = is_primary(args, DEFAULT_POSTS, args.posts)
    summary = anyio.run(main_async, args)
    path = out_path(args, "search-newsgroups", primary)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
