"""How many iterations (independent data samples, one seed each) every benchmark has per model, and how stable they are.

An iteration is one result file: one seed, one sample, one run. Files of one benchmark and model count as iterations of the same
setting only when they share a sample size. For each such group: the brute force's score over the iterations (mean, min, max)
and, per reshape, the share of iterations in which it keeps at least `TOLERANCE` of that iteration's brute-force score, and the
score share each iteration kept.
"""

from __future__ import annotations

import json
import statistics
from collections.abc import Callable
from pathlib import Path

from paths import BENCH

RESULTS = BENCH / "results"  # never a smoke-run override
TOLERANCE = 0.97
JEV = "jev-1.14.0"

Rows = list[tuple[str, float]]  # (setting, score); the first row is the brute force


def _runs(prefix: str, brute: str, settings: dict[str, str], metric: str) -> Callable[[dict], Rows]:
    def rows(d: dict) -> Rows:
        r = d.get(prefix, d) if prefix else d
        out = [(brute.split(":")[0], r[brute.split(":")[1]][metric])]
        out += [(label, r[key][metric]) for label, key in settings.items() if key in r]
        return out

    return rows


def _rank(d: dict) -> Rows:
    n = max(d["by_n"], key=int)
    v = d["by_n"][n]["variants"]
    out = [(f"per pair (N={n})", v["one_judgment_per_pair"]["ndcg10"]), ("one Choice", v["one_choice_over_n"]["ndcg10"])]
    if "windowed_choice_cap_50" in v:
        out.append(("windows", v["windowed_choice_cap_50"]["ndcg10"]))
    return out


def _size(d: dict) -> tuple:
    keys = ("n_pairs", "eval_items", "fit_slice", "n_queries", "items", "left", "right", "documents", "tasks", "posts")
    by_n = (max(d["by_n"], key=int),) if "by_n" in d else ()  # the extractor scores the largest N
    return (*(d.get(k) for k in keys), by_n)


_PACKS = {f"{n} per request": f"pack_{n}" for n in (5, 10, 25, 50, 100)}
_NEIGHBOURS = {f"{k} neighbours": f"neighbours_{k}" for k in (3, 6, 12)}
_NEAREST = {f"{k} nearest": f"neighbours_{k}" for k in (1, 3, 5, 10)}
EXTRACT: dict[str, Callable[[dict], Rows]] = {
    "filter-packing": _runs("runs", "1 per request:pack_1_run_a", _PACKS, "auroc_vs_gold"),
    "label-fit": _runs(
        "runs",
        "all options:all_options",
        {f"{k} options": f"options_per_judgment_{k}" for k in (5, 10, 20, 40, 80)},
        "accuracy_in_scope",
    ),
    "scifact-rank": _rank,
    "group-clinc": _runs("results", "all pairs:all_pairs", _NEIGHBOURS, "adjusted_rand_index"),
    "group-criteria": _runs("runs", "all pairs:all_pairs", _NEIGHBOURS, "adjusted_rand_index"),
    "match-abtbuy": _runs("runs", "all pairs:all_pairs", _NEAREST, "f1"),
    "match-amazon-google-small": _runs("runs", "all pairs:all_pairs", _NEAREST, "f1"),
    "match-amazon-google": _runs("runs", "all pairs:all_pairs", _NEAREST, "f1"),  # blocked-only runs have no brute force
    "onet-questions": _runs("runs", "1 per request:pack_1_run_a", _PACKS, "agreement_with_reference"),
    "when2call-pack": _runs("runs", "1 per request:pack_1_run_a", _PACKS, "accuracy_vs_gold"),
    "search-newsgroups": _runs(
        "runs", "flat Choice:flat_choice_over_19_groups", {f"beam {b}": f"beam_{b}" for b in (1, 2, 3)}, "leaf_accuracy"
    ),
}


def _files(bench: str, results: Path) -> list[tuple[Path, dict]]:
    found = []
    primary = results / f"{bench}.json"
    if primary.exists():
        found.append((primary, {"model": JEV, "seed": 0, **json.loads(primary.read_text())}))
    for path in sorted((results / "runs").glob(f"{bench}.*.json")):
        found.append((path, json.loads(path.read_text())))
    return found


def summarize(results: Path = RESULTS, model: str | None = None) -> list[dict]:
    """One row per (benchmark, model, sample size): the seeds found and, for two or more, the spread and keep shares."""
    out = []
    for bench, extract in EXTRACT.items():
        groups: dict[tuple, list[tuple[int, Rows]]] = {}
        for path, d in _files(bench, results):
            name = str(d.get("model") or JEV)
            if model and model not in name:
                continue
            try:
                rows = extract(d)
            except (KeyError, ValueError):
                continue  # an older layout or a partial run: not comparable
            members = groups.setdefault((name, _size(d)), [])
            if all(seed != d.get("seed", 0) for seed, _ in members):  # a rerun of a seed is the same sample, not an iteration
                members.append((d.get("seed", 0), rows))
        for (name, size), members in groups.items():
            seeds = sorted(s for s, _ in members)
            row: dict = {"bench": bench, "model": name, "size": size, "seeds": seeds, "iterations": len(members)}
            if len(members) > 1:
                brute = [rows[0][1] for _, rows in members]
                row["brute_name"] = members[0][1][0][0]
                row["brute_mean"] = statistics.mean(brute)
                row["brute_min"], row["brute_max"] = min(brute), max(brute)
                keeps: dict[str, list[bool]] = {}
                retained: dict[str, list[tuple[int, float]]] = {}
                for seed, rows in members:
                    for label, score in rows[1:]:
                        keeps.setdefault(label, []).append(score >= TOLERANCE * rows[0][1])
                        retained.setdefault(label, []).append((seed, score / rows[0][1]))
                row["keeps"] = {label: (sum(k), len(k)) for label, k in keeps.items()}
                row["retained"] = retained  # per reshape: (seed, its score as a share of that seed's brute force)
            out.append(row)
    return out


def size_label(size: tuple) -> str:
    names = ("pairs", "eval items", "fit slice", "claims", "items", "left", "right", "documents", "tasks", "posts")
    parts = [f"{v} {n}" for n, v in zip(names, size[:-1], strict=True) if v is not None]
    if size[-1]:
        parts.append(f"N={size[-1][0]}")
    return ", ".join(parts)
