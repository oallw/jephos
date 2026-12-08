"""Group fit offline: what `Group.fit` picks on the saved CLINC150 pair judgments, without asking a model anything.

The three samples are group-clinc's saved runs (Jev seeds 0 and 1, and the second model). A stand-in executor answers every fit
question from the saved all-pairs judgments, so the fit sees exactly what a live fit would. Reports per sample the chosen
neighbour count, the estimated agreement and its lower bound, the pairs the fit judged against one full run at `max_neighbours`,
and the adjusted Rand index against the gold intents that the chosen count, the best count and every candidate reach.

    uv run --group bench python bench/run.py run group-fit-offline -- [--anchors 60] [--tolerance 0.9] [--seeds 0 1 2]

Needs no key; embeds the saved utterances locally for the neighbour lists.
"""

from __future__ import annotations

import argparse
import json

from group_clinc import PAIRS, QUESTION, neighbour_order
from runs import RESULTS
from sklearn.metrics import adjusted_rand_score

from jephos.algorithm import Round, RoundResult, Usage, drive_with
from jephos.primitives.group import GROUP_TOLERANCE, LADDER, Group, candidate_pairs, cluster
from jephos.schema import NoulA, NoulQ

SAMPLES = {
    "jev seed0": PAIRS,
    "jev seed1": PAIRS.with_name("group-clinc-pairs.jev-1.14.0.seed1.json"),
    "second model seed0": PAIRS.with_name("group-clinc-pairs.liquid-d1.2-ultra.seed0.json"),
    **{f"subq seed{k}": PAIRS.with_name(f"group-clinc-pairs.subq-snap-1.3.seed{k}.json") for k in range(5)},
}
SAME_ABOVE = 0.5


def true_ari(saved: dict, order: list[list[int]], k: int) -> float:
    """Adjusted Rand index against gold of a run that judges each item's k nearest neighbours."""
    n = len(saved["gold"])
    p_same = {(i, j): p for i, j, p in saved["runs"]["all_pairs"]["pairs"]}
    pairs = candidate_pairs(n, [row[:k] for row in order])
    clusters = cluster(n, {pair: p_same[pair] for pair in pairs}, SAME_ABOVE)
    assignment = [0] * n
    for index, members in enumerate(clusters):
        for i in members:
            assignment[i] = index
    return adjusted_rand_score(saved["gold"], assignment)


def fit_sample(saved: dict, order: list[list[int]], max_neighbours: int, anchors: int, tolerance: float, seed: int) -> dict:
    texts = saved["texts"]
    p_same = {(i, j): p for i, j, p in saved["runs"]["all_pairs"]["pairs"]}
    judged = 0

    def send(round_: Round) -> RoundResult:
        nonlocal judged
        judged += len(round_.asks)
        answers = {}
        for ask in round_.asks:
            a, b = ask.question.instructions["a"], ask.question.instructions["b"]
            i, j = sorted((texts.index(a), texts.index(b)))
            answers[ask.key] = NoulA(noul=p_same[(i, j)])
        return RoundResult(answers=answers, failed=(), usage=Usage(judgments=len(round_.asks)), model="offline")

    grouper = Group(NoulQ(instructions=QUESTION), same_above=SAME_ABOVE, pack_size=50)
    plan = drive_with(
        grouper.fit_steps(
            texts,
            [row[:max_neighbours] for row in order],
            tolerance=tolerance,
            anchors=anchors,
            max_neighbours=max_neighbours,
            seed=seed,
        ),
        send,
    ).plan
    full = len(candidate_pairs(len(texts), [row[:max_neighbours] for row in order]))
    ks = [c.knobs["neighbours"] for c in plan.candidates]
    ari = {k: true_ari(saved, order, k) for k in ks}
    chosen = plan.knobs["neighbours"]
    best = max(ari.values())
    return {
        "chosen": chosen,
        "agreement": plan.quality_kept,
        "lower_bound": plan.quality_lower,
        "fit_pairs": judged,
        "full_run_pairs": full,
        "ari_chosen": ari[chosen],
        "ari_best": best,
        "ari_by_k": ari,
        "candidates": [(c.knobs["neighbours"], c.quality_kept, c.quality_lower) for c in plan.candidates],
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--anchors", type=int, default=60)
    parser.add_argument("--tolerance", type=float, default=GROUP_TOLERANCE)
    parser.add_argument("--max-neighbours", type=int, default=50)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    return parser


def main() -> None:
    args = build_parser().parse_args()
    rows = {}
    print(f"anchors={args.anchors} tolerance={args.tolerance} ladder={LADDER}")
    for name, path in SAMPLES.items():
        saved = json.loads(path.read_text())
        max_neighbours = min(args.max_neighbours, len(saved["gold"]) - 1)
        order = neighbour_order(saved["texts"], max_neighbours)
        rows[name] = []
        for seed in args.seeds:
            r = fit_sample(saved, order, max_neighbours, args.anchors, args.tolerance, seed)
            rows[name].append(r)
            print(
                f"{name:20s} seed {seed}: chose k={r['chosen']:2d}  agreement {r['agreement']:.3f}  "
                f"lower {r['lower_bound']:.3f}  "
                f"fit pairs {r['fit_pairs']} of {r['full_run_pairs']} ({r['fit_pairs'] / r['full_run_pairs']:.0%})  "
                f"ARI chosen {r['ari_chosen']:.3f} best {r['ari_best']:.3f}"
            )
        print("   ARI by k:", {k: round(v, 3) for k, v in rows[name][0]["ari_by_k"].items()})
        print(
            f"   (k, agreement, lower), seed {args.seeds[0]}:",
            [(k, round(a, 2), round(lo, 2)) for k, a, lo in rows[name][0]["candidates"]],
        )
    (RESULTS / "group-fit-offline.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
