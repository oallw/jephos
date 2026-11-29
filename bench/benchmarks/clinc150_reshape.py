"""CLINC150, label-free reshapes of a many-option Choice, measured against the brute-force run.

Brute force: one Choice over all 150 options per item (clinc150_choice.py's journal). Reshape: show each item only its k nearest
options by text-embedding similarity (no labels, no training), then Choice over those k. For each k this reports the cost per
1,000 items, accuracy against gold and how much of the brute-force accuracy it keeps, and how often the top pick agrees with the
brute-force pick, split by the brute-force confidence. A second experiment varies the option count K itself.

    uv run --group bench python bench/run.py run clinc150-reshape -- [--n 2000] [--ks 5 10 20 40]

Needs TYPESAFE_API_KEY. Run clinc150_choice.py first so the brute-force answers are journaled. Resumable, spend-capped per run.
"""

from __future__ import annotations

import argparse
import json
import random

import anyio
import numpy as np
from clinc150_choice import ask_all, load_splits
from clinc150_shortlist import shortlist_run
from fastembed import TextEmbedding
from paths import RESULTS

EMBEDDER = "BAAI/bge-small-en-v1.5"
BANDS = ((0.0, 0.5), (0.5, 0.9), (0.9, 1.01))


def humanize(name: str) -> str:
    return name.replace("_", " ")


def agreement_by_band(pairs: list[tuple[str, str, float]]) -> dict:
    """(reshaped pick, brute-force pick, brute-force confidence) -> agreement overall and per confidence band."""
    out = {"all": round(sum(a == b for a, b, _ in pairs) / max(1, len(pairs)), 3)}
    for lo, hi in BANDS:
        sub = [(a, b) for a, b, c in pairs if lo <= c < hi]
        out[f"conf_{lo}-{min(hi, 1.0)}"] = {"n": len(sub), "agreement": round(sum(a == b for a, b in sub) / max(1, len(sub)), 3)}
    return out


def accuracy_in_scope(sample: list[tuple[str, str]], pick: dict[str, str]) -> float:
    rows = [pick[t] == g for t, g in sample if t in pick and g != "oos"]
    return sum(rows) / max(1, len(rows))


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=2000)
    parser.add_argument("--ks", type=int, nargs="+", default=[5, 10, 20, 40])
    parser.add_argument("--option-counts", type=int, nargs="+", default=[10, 25, 50])
    parser.add_argument("--option-count-items", type=int, default=600)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-usd", type=float, default=0.06, help="cap per variant")
    parser.add_argument("--pack-size", type=int, default=20)
    return parser


def main() -> None:
    args = build_parser().parse_args()

    test_all, _, intents = load_splits(args.seed)
    items = test_all[400 : 400 + args.n]  # the calibration pool of clinc150_choice.py is the first 400
    texts = [t for t, _ in items]
    embedder = TextEmbedding(EMBEDDER)
    item_vecs = np.array(list(embedder.embed(texts)))
    option_vecs = np.array(list(embedder.embed([humanize(i) for i in intents])))
    sims = item_vecs @ option_vecs.T / (np.linalg.norm(item_vecs, axis=1)[:, None] * np.linalg.norm(option_vecs, axis=1)[None, :])
    order = np.argsort(-sims, axis=1)
    top = {t: [intents[j] for j in order[i]] for i, t in enumerate(texts)}

    async def go() -> dict:
        brute = await ask_all(texts, intents, "base", 0.35, 5)
        shortlisted = {k: await shortlist_run(texts, top, k, args.max_usd, args.pack_size, tag="embedshortlist") for k in args.ks}
        return {"brute": brute, "short": shortlisted}

    res = anyio.run(go)
    brute, brute_report = res["brute"]
    brute_pick = {t: a.choice for t, a in brute.items()}
    brute_acc = accuracy_in_scope(items, brute_pick)
    summary: dict = {
        "embedder": EMBEDDER,
        "n_items": len(items),
        "brute_force": {"top1_accuracy_in_scope": round(brute_acc, 3), "cost_per_1k_usd_estimate": 0.056},
        "shortlist": {},
    }
    for k, (answers, report) in res["short"].items():
        pick = {t: a.choice for t, a in answers.items()}
        acc = accuracy_in_scope(items, pick)
        both = [(pick[t], brute_pick[t], brute[t].confidence) for t in texts if t in pick and t in brute_pick]
        in_scope = [g != "oos" for _, g in items]
        summary["shortlist"][str(k)] = {
            "n_answered": len(answers),
            "recall_of_gold_in_scope": round(
                sum(g in top[t][:k] for (t, g), s in zip(items, in_scope, strict=True) if s) / sum(in_scope), 3
            ),
            "recall_of_brute_force_pick": round(
                sum(brute_pick[t] in top[t][:k] for t in texts if t in brute_pick) / max(1, len(brute_pick)), 3
            ),
            "top1_accuracy_in_scope": round(acc, 3),
            "accuracy_kept": round(acc / brute_acc, 3),
            "agreement_with_brute_force": agreement_by_band(both),
            "cost_per_1k_usd": round(report.spent_usd / max(1, len(answers)) * 1000, 4),
            "stopped": report.stopped,
        }

    async def option_counts() -> dict:
        rng = random.Random(args.seed + 3)
        rows = {}
        for count in args.option_counts:
            subset = sorted(rng.sample(intents, count))
            sample = [(t, g) for t, g in test_all[400:] if g in subset][: args.option_count_items]
            answers, report = await ask_all([t for t, _ in sample], subset, f"options{count}", args.max_usd, args.pack_size)
            rows[str(count)] = {
                "n": len(answers),
                "top1_accuracy": round(sum(answers[t].choice == g for t, g in sample if t in answers) / max(1, len(answers)), 3),
                "mean_confidence": round(sum(a.confidence for a in answers.values()) / max(1, len(answers)), 3),
                "cost_per_1k_usd": round(report.spent_usd / max(1, len(answers)) * 1000, 4),
            }
        return rows

    summary["option_count_axis"] = anyio.run(option_counts)
    (RESULTS / "clinc150-reshape.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
