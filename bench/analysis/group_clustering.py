"""Clustering methods for `group`, compared offline on the CLINC150 pair judgments group_clinc.py saved.

The same judged P(same) values are clustered by each method: jephos's pivot, average linkage and local search, plus two
references: connected components of the thresholded graph, and a moves-only local search (single items moved to the cluster with
the most edges minus non-edges to them, from the pivot result; no cluster merges, no weights). Cases: all pairs, and the
all-pairs judgments restricted to each item's 3, 6 and 12 nearest embedding neighbours (blocking leaves most pairs unjudged);
the live blocked runs' own answers are a cross-check. Each case is also clustered under shuffled input orders, since a method
that depends on input order is fragile. A threshold sweep is included only to understand the data. Synthetic data with a known
partition and independent errors (false negatives and false positives at set rates) checks how each method holds up as the item
count grows, and gives runtimes at 1,000 and 3,000 items.

    uv run --group bench python bench/run.py run group-clinc  # once, live: saves bench/.cache/group-clinc-pairs.json
    uv run --group bench python bench/run.py run group-clustering -- [--orders 10]

Needs no API key once the pairs are saved.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import time
from collections.abc import Callable, Mapping

from group_clinc import PAIRS
from paths import RESULTS
from sklearn.metrics import adjusted_rand_score

from jephos.primitives.group import cluster

PSame = Mapping[tuple[int, int], float]


def components(n: int, p_same: PSame, same_above: float) -> list[list[int]]:
    parent = list(range(n))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for (i, j), p in p_same.items():
        if p >= same_above:
            parent[root(i)] = root(j)
    found: dict[int, list[int]] = {}
    for i in range(n):
        found.setdefault(root(i), []).append(i)
    return list(found.values())


def moves_only(n: int, p_same: PSame, same_above: float, max_passes: int = 50) -> list[list[int]]:
    sign: list[dict[int, int]] = [{} for _ in range(n)]
    for (i, j), p in p_same.items():
        sign[i][j] = sign[j][i] = 1 if p >= same_above else -1
    label = assignment(n, cluster(n, p_same, same_above, "pivot"))
    size: dict[int, int] = {}
    for c in label:
        size[c] = size.get(c, 0) + 1
    fresh = n
    for _ in range(max_passes):
        moved = False
        for i in range(n):
            score: dict[int, int] = {}
            for j, s in sign[i].items():
                score[label[j]] = score.get(label[j], 0) + s
            best, target = score.get(label[i], 0), label[i]
            for c in sorted(score):
                if score[c] > best:
                    best, target = score[c], c
            if best < 0 and size[label[i]] > 1:
                target, fresh = fresh, fresh + 1
            if target != label[i]:
                size[label[i]] -= 1
                size[target] = size.get(target, 0) + 1
                label[i], moved = target, True
        if not moved:
            break
    found: dict[int, list[int]] = {}
    for i, c in enumerate(label):
        found.setdefault(c, []).append(i)
    return list(found.values())


METHODS: dict[str, Callable[[int, PSame, float], list[list[int]]]] = {
    "pivot": lambda n, p, t: cluster(n, p, t, "pivot"),
    "average": lambda n, p, t: cluster(n, p, t, "average"),
    "local_search": lambda n, p, t: cluster(n, p, t, "local_search"),
    "components": components,
    "moves_only": moves_only,
}


def assignment(n: int, clusters: list[list[int]]) -> list[int]:
    out = [0] * n
    for index, members in enumerate(clusters):
        for i in members:
            out[i] = index
    return out


def score(method: str, gold: list[str], p_same: PSame, same_above: float, perm: list[int] | None = None) -> tuple[float, int]:
    """ARI and cluster count; `perm[new] = old` presents the items to the method in a different order."""
    n = len(gold)
    if perm is None:
        clusters = METHODS[method](n, p_same, same_above)
        return adjusted_rand_score(gold, assignment(n, clusters)), len(clusters)
    new_of = {old: new for new, old in enumerate(perm)}
    shuffled = {(min(new_of[i], new_of[j]), max(new_of[i], new_of[j])): p for (i, j), p in p_same.items()}
    clusters = [[perm[i] for i in c] for c in METHODS[method](n, shuffled, same_above)]
    return adjusted_rand_score(gold, assignment(n, clusters)), len(clusters)


def restrict(p_same: PSame, neighbours: list[list[int]], k: int) -> dict[tuple[int, int], float]:
    pairs = {(min(i, j), max(i, j)) for i, row in enumerate(neighbours) for j in row[:k]}
    return {pair: p_same[pair] for pair in pairs if pair in p_same}


def synthetic(n: int, k: int | None, fn: float, fp: float, seed: int) -> tuple[list[int], dict[tuple[int, int], float]]:
    """A partition of n items into clusters of 16 and P(same) per judged pair: about 0.8 when the answer is "same" and 0.2 when
    "different" (Gaussian, sd 0.12), wrong for a same-cluster pair with probability `fn` and for a cross pair with `fp`. With
    k, each item judges k partners, half from its own cluster and half at random (a blocker that finds some true neighbours)."""
    rng = random.Random(seed)
    label = [i // 16 for i in range(n)]
    rng.shuffle(label)
    by: dict[int, list[int]] = {}
    for i, c in enumerate(label):
        by.setdefault(c, []).append(i)

    def judge(i: int, j: int) -> float:
        same = label[i] == label[j]
        says_same = same != (rng.random() < (fn if same else fp))
        return min(0.999, max(0.001, rng.gauss(0.8 if says_same else 0.2, 0.12)))

    if k is None:
        return label, {(i, j): judge(i, j) for i in range(n) for j in range(i + 1, n)}
    out: dict[tuple[int, int], float] = {}
    for i in range(n):
        for _ in range(k):
            j = rng.choice(by[label[i]]) if rng.random() < 0.5 else rng.randrange(n)
            if j != i:
                out[(min(i, j), max(i, j))] = judge(i, j)
    return label, out


SYNTHETIC_CASES = [  # (items, neighbours or None for all pairs, false-negative rate, false-positive rate)
    (192, None, 0.1, 0.1),
    (192, 6, 0.1, 0.1),
    (192, None, 0.3, 0.03),
    (192, 6, 0.3, 0.03),
    (1000, None, 0.3, 0.03),
    (1000, 12, 0.3, 0.03),
    (1000, 12, 0.1, 0.1),
    (1000, None, 0.5, 0.005),
    (1000, 12, 0.5, 0.005),
]


def synthetic_quality(seed: int) -> dict:
    out: dict = {}
    for n, k, fn, fp in SYNTHETIC_CASES:
        gold, p_same = synthetic(n, k, fn, fp, seed)
        out[f"n={n},neighbours={k or 'all'},fn={fn},fp={fp}"] = {
            method: round(adjusted_rand_score(gold, assignment(n, fn_(n, p_same, 0.5))), 4) for method, fn_ in METHODS.items()
        }
    return out


def runtimes(seed: int) -> dict:
    out: dict = {}
    for n, k in [(192, None), (1000, None), (1000, 12), (3000, 12), (3000, 50)]:
        _, p_same = synthetic(n, k, 0.3, 0.03, seed)
        row: dict = {"pairs": len(p_same)}
        for method in ("pivot", "average", "local_search"):
            started = time.perf_counter()
            cluster(n, p_same, 0.5, method)  # type: ignore[arg-type]
            row[f"{method}_s"] = round(time.perf_counter() - started, 3)
        out[f"n={n},neighbours={k or 'all'}"] = row
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--orders", type=int, default=10, help="shuffled input orders per case")
    parser.add_argument("--same-above", type=float, default=0.5)
    parser.add_argument("--sweep", type=float, nargs="+", default=[0.3, 0.4, 0.5, 0.6, 0.7])
    parser.add_argument("--seed", type=int, default=0)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    saved = json.loads(PAIRS.read_text())
    gold, neighbours = saved["gold"], saved["neighbours"]
    n = len(gold)
    full = {(i, j): p for i, j, p in saved["runs"]["all_pairs"]["pairs"]}
    cases = {"all_pairs": full}
    for k in (12, 6, 3):
        cases[f"neighbours_{k}"] = restrict(full, neighbours, k)
    for label_, run in saved["runs"].items():
        if label_ != "all_pairs":
            cases[f"{label_}_live"] = {(i, j): p for i, j, p in run["pairs"]}
    rng = random.Random(args.seed)
    perms = [rng.sample(range(n), n) for _ in range(args.orders)]

    comparison: dict = {}
    for case, p_same in cases.items():
        row: dict = {"pairs_judged": len(p_same)}
        for method in METHODS:
            ari, count = score(method, gold, p_same, args.same_above)
            shuffled = [score(method, gold, p_same, args.same_above, perm)[0] for perm in perms]
            row[method] = {
                "adjusted_rand_index": round(ari, 4),
                "clusters": count,
                "shuffled_mean": round(statistics.mean(shuffled), 4),
                "shuffled_min": round(min(shuffled), 4),
            }
        comparison[case] = row
    sweep = {
        f"same_above={t}": {
            case: {method: round(score(method, gold, cases[case], t)[0], 4) for method in METHODS}
            for case in ("all_pairs", "neighbours_12", "neighbours_6", "neighbours_3")
        }
        for t in args.sweep
    }
    summary = {
        "dataset": saved["dataset"],
        "items": n,
        "gold_clusters": len(set(gold)),
        "same_above": args.same_above,
        "shuffled_orders": args.orders,
        "offline_from_saved_pairs": True,
        "comparison": comparison,
        "threshold_sweep": sweep,
        "synthetic": synthetic_quality(args.seed),
        "runtime_synthetic": runtimes(args.seed),
    }
    (RESULTS / "group-clustering.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
