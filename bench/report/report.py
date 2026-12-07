"""The tables of bench/RESULTS.md, built from the result files in bench/results, and the checks run on the page.

    uv run --group bench python bench/run.py report --write   # figures, then the generated blocks of RESULTS.md
    uv run --group bench python bench/run.py report --check   # stale blocks, links, cross-references, prose numbers, stale figures

RESULTS.md is written by hand. Each table computed from the results sits between `<!-- generated: NAME -->` and
`<!-- /generated: NAME -->`, and `BLOCKS` maps NAME to the function that builds it; `--write` rewrites only those blocks (and the
Contents list, built from the page's own headings), never the prose. The numbers in the prose are therefore frozen until someone
edits them: `--check` lists every number in the prose that appears neither in a block nor in a result file, for a person to review.
Cost is input tokens at the run's price per million (Jev: $0.042; output is free).
"""

from __future__ import annotations

import glob
import hashlib
import json
import re
import statistics
import subprocess
import tempfile
from collections.abc import Callable
from pathlib import Path

import blocks
import iterations
import pareto_data
from pareto_data import FOURTH, JEV, MODEL_ID, SECOND, SERIES, THIRD, extra_models, run_groups
from paths import BENCH, COMMITTED_FIGURES

RESULTS = BENCH / "results"
PAGE = BENCH / "RESULTS.md"
TOLERANCE = 0.97  # a reshape "keeps" quality when its score is at least this share of the brute force's


def use_results(path: Path) -> None:
    """Read results from `path` instead of bench/results (to try a change on a copy)."""
    global RESULTS
    RESULTS = pareto_data.RESULTS = Path(path)


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def load_runs(bench: str) -> list[dict]:
    """Extra runs of one benchmark (other seeds, other models), sorted by model then seed. Files without a model field are repeats of a primary run that saved per-item answers."""
    runs = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(RESULTS / "runs" / f"{bench}.*.json")))]
    return sorted((r for r in runs if "model" in r), key=lambda r: (str(r.get("model")), r.get("seed", 0)))


def table(headers: list[str], rows: list[list[object]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def money(x: float) -> str:
    return f"${x:.4f}"


def pct(x: float, digits: int = 0) -> str:
    return f"{x * 100:.{digits}f}%"


def interval(x: dict, digits: int = 3) -> str:
    return f"{x['estimate']:+.{digits}f} [{x['low']:+.{digits}f}, {x['high']:+.{digits}f}]"


def mark(rows: list[list[object]], best: int | None) -> list[list[object]]:
    """Bold the picked row and prefix it with a star."""
    if best is None:
        return rows
    out = [list(r) for r in rows]
    out[best] = [("★ **" + str(out[best][0]) + "**")] + [f"**{c}**" for c in out[best][1:]]
    return out


def cheapest(candidates: list[tuple[int, float, float, float]]) -> int | None:
    """Among (row index, cost, requests, time) tuples, the cheapest; ties on requests then time."""
    return min(candidates, key=lambda c: (c[1], c[2], c[3]))[0] if candidates else None


def with_primary(name: str, **defaults: object) -> list[dict]:
    """The primary result file (the reference Jev run) followed by the benchmark's other runs."""
    return [load(name) | defaults] + load_runs(name)


def fit_runs(name: str) -> list[tuple[str, dict]]:
    """The primary fit result (Jev) and the other models' fit runs."""
    first = load(name)
    return [(first.get("model", JEV), first)] + [(str(r.get("model")), r) for r in load_runs(name)]


# ---------------------------------------------------------------------------------------------------------------------------
# filter


def filter_choice() -> dict:
    """The packed row the ★ goes to: the cheapest that keeps AUROC within the tolerance and drifts no more than the repeat run."""
    d = load("filter-packing")
    runs = d["runs"]
    ref, noise, n = runs["pack_1_run_a"], runs["pack_1_run_b"], d["n_pairs"]
    qualifying = []
    for i, key in enumerate(["pack_5", "pack_25", "pack_100"]):
        r = runs[key]
        if (
            r["auroc_vs_gold"] >= TOLERANCE * ref["auroc_vs_gold"]
            and r["flip_rate"] <= noise["flip_rate"] + 1 / n
            and r["mean_abs_p_shift"] <= noise["mean_abs_p_shift"] * 1.1
            and r["input_tokens"] < ref["input_tokens"]
        ):
            qualifying.append((i + 2, r["input_tokens"], r["requests"], r["wall_time_s"]))
    best = cheapest(qualifying)
    pick = runs[{4: "pack_100", 3: "pack_25"}.get(best, "pack_5")]
    return {"d": d, "best": best, "ref": ref, "noise": noise, "pack": pick}


def filter_packing() -> str:
    c = filter_choice()
    runs = c["d"]["runs"]
    cost = lambda r: r["input_tokens"] * 0.042 / 1e6  # noqa: E731
    ref, noise = c["ref"], c["noise"]
    rows = [
        [
            "1 question per request (brute force)",
            f"{ref['auroc_vs_gold']:.3f}",
            "-",
            "-",
            ref["requests"],
            f"{ref['input_tokens']:,}",
            money(cost(ref)),
            f"{ref['wall_time_s']} s",
        ],
        [
            "1 per request again (how much the model differs from itself)",
            f"{noise['auroc_vs_gold']:.3f}",
            f"{noise['flip_rate'] * 100:.2f}%",
            f"{noise['mean_abs_p_shift']:.4f}",
            noise["requests"],
            f"{noise['input_tokens']:,}",
            money(cost(noise)),
            f"{noise['wall_time_s']} s",
        ],
    ]
    for key, label in {"pack_5": "5 per request", "pack_25": "25 per request", "pack_100": "100 per request"}.items():
        r = runs[key]
        rows.append(
            [
                label,
                f"{r['auroc_vs_gold']:.3f}",
                f"{r['flip_rate'] * 100:.2f}%",
                f"{r['mean_abs_p_shift']:.4f}",
                r["requests"],
                f"{r['input_tokens']:,}",
                money(cost(r)),
                f"{r['wall_time_s']} s",
            ]
        )
    return table(
        ["Run", "AUROC ↑", "Flip rate ↓", "Mean change in P(yes) ↓", "Requests ↓", "Input tokens ↓", "Cost ↓", "Wall time ↓"],
        mark(rows, c["best"]),
    )


def filter_more_runs() -> str:
    rows = []
    for r in with_primary("filter-packing", seed=0, model=JEV):
        rr = r["runs"]
        a, b, p = rr["pack_1_run_a"], rr["pack_1_run_b"], rr["pack_100"]
        rows.append(
            [
                r["model"],
                r["seed"],
                r["n_pairs"],
                f"{a['auroc_vs_gold']:.3f} → {p['auroc_vs_gold']:.3f}",
                f"{b['flip_rate'] * 100:.2f}% ({round(b['flip_rate'] * r['n_pairs'])}) / {p['flip_rate'] * 100:.2f}% ({round(p['flip_rate'] * r['n_pairs'])})",
                f"{b['mean_abs_p_shift']:.4f} / {p['mean_abs_p_shift']:.4f}",
                f"{a['requests']} → {p['requests']}",
                f"-{(1 - p['input_tokens'] / a['input_tokens']) * 100:.0f}%",
                f"{a['wall_time_s']} s → {p['wall_time_s']} s",
            ]
        )
    headers = ["Model", "Seed", "Pairs", "AUROC: brute → 100/request", "Flip rate", "Change in P(yes)", "Requests", "Tokens"]
    return table([*headers, "Wall time"], rows)


def filter_fitted_plan() -> str:
    rows = []
    for model, d in fit_runs("filter-fit"):
        bf, fit_run, f = d["runs"]["pack_1_brute_force"], d["runs"]["with_fitted_plan"], d["fit"]
        k = d["plan"]["knobs"]["pack_size"]
        rows += [
            [
                model,
                f"1 per request (brute force, {d['n_pairs']} pairs)",
                f"{bf['auroc_vs_gold']:.3f}",
                "-",
                bf["requests"],
                f"{bf['input_tokens']:,}",
                money(bf["cost_usd"]),
                f"{bf['wall_time_s']} s",
            ],
            [
                model,
                f"with the fitted plan ({k} per request)",
                f"{fit_run['auroc_vs_gold']:.3f}",
                f"{fit_run['flip_rate'] * 100:.2f}% ({round(fit_run['flip_rate'] * d['n_pairs'])} pairs)",
                fit_run["requests"],
                f"{fit_run['input_tokens']:,}",
                money(fit_run["cost_usd"]),
                f"{fit_run['wall_time_s']} s",
            ],
            [
                model,
                f"fitting the plan (once, on {d['fit_slice_pairs']} other pairs)",
                "-",
                "-",
                f["requests"],
                f"{f['input_tokens']:,}",
                money(f["cost_usd"]),
                f"{f['wall_time_s']} s",
            ],
        ]
    return table(
        ["Model", "Run", "AUROC ↑", "Flip rate vs brute force ↓", "Requests ↓", "Input tokens ↓", "Cost ↓", "Wall time ↓"], rows
    )


PAIRED_MODELS = [
    ("jev-1.14.0", "packing-paired.jev-1.14.0"),
    ("liquid/d1.2-ultra", "packing-paired.liquid-d1.2-ultra"),
    ("perplexity/pplx-decider-v1.2", "packing-paired.perplexity-pplx-decider-v1.2"),
    ("subq-snap-1.3", "packing-paired.subq-snap-1.3"),
]


def packing_token_saving(paired: dict, key: str) -> float:
    """Share of input tokens a pack size saves against one per request, summed over the files the pooled analysis used."""
    runs = [json.loads((RESULTS / "runs" / name).read_text())["runs"] for name in paired["files"]]
    return 1 - sum(r[key]["input_tokens"] for r in runs) / sum(r["pack_1_run_a"]["input_tokens"] for r in runs)


def pooled_packing() -> str:
    rows = []
    for model, name in PAIRED_MODELS:
        p = load(name)
        for n in (5, 25, 100):
            key = f"pack_{n}"
            pos = p.get(f"position_{key}")
            rows.append(
                [
                    model,
                    f"{p['n_claims']} ({p['n_pairs']:,})",
                    f"{n}",
                    interval(p[key]["auroc_minus_reference"]),
                    f"{p[key]['flip_rate'] * 100:.1f}% vs {p[key]['repeat_flip_rate'] * 100:.1f}%",
                    interval(p[key]["flip_rate_minus_repeat"]),
                    interval(pos["forward_minus_reversed, late half minus early half"]) if pos else "-",
                    interval(pos["drift_from_reference_by_own_slot"]["forward"]["edge_quarters_minus_middle_quarters"])
                    if pos
                    else "-",
                    f"-{pct(packing_token_saving(p, key))}",
                ]
            )
    headers = ["Model", "Claims (pairs)", "Per request", "AUROC change ↑", "Decisions flipped", "Extra flips ↓"]
    return table([*headers, "Late minus early slot", "Edge minus middle slots", "Tokens"], rows)


# ---------------------------------------------------------------------------------------------------------------------------
# label

LABEL_HAND_SET = [
    ("options_per_judgment_5", "5 nearest options"),
    ("options_per_judgment_10", "10 nearest"),
    ("options_per_judgment_20", "20 nearest"),
    ("options_per_judgment_40", "40 nearest"),
    ("options_per_judgment_80", "80 nearest"),
]


def label_choice() -> dict:
    """The hand-set row the ★ goes to: the cheapest whose accuracy is within the tolerance of all options'."""
    d = load("label-fit")
    runs, ref = d["runs"], d["runs"]["all_options"]
    qualifying = [
        (i, runs[key]["cost_usd"], runs[key]["requests"], runs[key]["wall_time_s"])
        for i, (key, _) in enumerate(LABEL_HAND_SET, 1)
        if runs[key]["accuracy_in_scope"] >= TOLERANCE * ref["accuracy_in_scope"] and runs[key]["cost_usd"] < ref["cost_usd"]
    ]
    best = cheapest(qualifying)
    key = LABEL_HAND_SET[best - 1][0] if best else None
    return {
        "d": d,
        "best": best,
        "ref": ref,
        "best_row": runs[key] if key else None,
        "k": int(key.rsplit("_", 1)[1]) if key else None,
    }


def label_fit() -> str:
    c = label_choice()
    d, ref = c["d"], c["ref"]
    runs, plan_k, f = d["runs"], d["plan"]["knobs"]["options_per_judgment"], d["fit"]

    def row(label: str, r: dict) -> list[object]:
        return [
            label,
            f"{r['accuracy_in_scope']:.3f}",
            pct(r["agreement_with_all_options"], 1),
            r["requests"],
            f"{r['input_tokens']:,}",
            money(r["cost_usd"]),
            f"{r['wall_time_s']} s",
        ]

    rows = [
        [
            "all 150 options (brute force)",
            f"{ref['accuracy_in_scope']:.3f}",
            "100%",
            ref["requests"],
            f"{ref['input_tokens']:,}",
            money(ref["cost_usd"]),
            f"{ref['wall_time_s']} s",
        ]
    ]
    rows += [row(label + " (set by hand)", runs[key]) for key, label in LABEL_HAND_SET]
    rows.append(row(f"with the fitted plan ({plan_k if plan_k else 'all'} options)", runs["with_fitted_plan"]))
    rows.append(
        [
            "fitting the plan (once, on 200 other items)",
            "-",
            "-",
            f["requests"],
            f"{f['input_tokens']:,}",
            money(f["cost_usd"]),
            f"{f['wall_time_s']} s",
        ]
    )
    return table(
        ["Run", "Accuracy ↑", "Agrees with all options ↑", "Requests ↓", "Input tokens ↓", "Cost ↓", "Wall time ↓"],
        mark(rows, c["best"]),
    )


def label_fit_candidates() -> str:
    d = load("label-fit")
    rows = [
        [
            c["options_per_judgment"],
            f"{c['estimate']:.3f}",
            "-" if c["lower_bound"] is None else f"{c['lower_bound']:.3f}",
            "chosen"
            if c["lower_bound"] is not None and c["lower_bound"] >= d["tolerance"]
            else "lower bound below the 0.97 tolerance",
        ]
        for c in d["plan"]["candidates"]
    ]
    headers = ["Options per judgment", "Estimated share of the brute force's quality kept", "Lower bound (what selection uses)"]
    return table([*headers, "Outcome"], rows)


def label_estimators() -> str:
    """Per dataset and seed, the option count the fit would choose / the cheapest that really kept the tolerance."""
    est = load("label-estimators")
    rows = []
    for ds in est["datasets"]:
        for seed in est["seeds"]:
            cs = sorted((c for c in est["cells"] if c["dataset"] == ds and c["seed"] == seed), key=lambda c: c["k"])

            def pick(tol: float, source: str, cs: list[dict] = cs) -> str:
                for c in cs:
                    v = c[source]["E7_split"] if isinstance(c[source], dict) else c[source]
                    if v >= tol:
                        return str(c["k"])
                return "all"

            rows.append(
                [ds, seed, *(f"{pick(t, 'fit_slice_lower')} / {pick(t, 'measured_held_out')}" for t in (0.97, 0.95, 0.90))]
            )
    return table(["Dataset", "Seed", "Tolerance 0.97", "Tolerance 0.95", "Tolerance 0.90"], rows)


def label_more_runs() -> str:
    rows = []
    for r in with_primary("label-fit", seed=0, model=JEV):
        rr, k = r["runs"], r["plan"]["knobs"]["options_per_judgment"]
        rows.append(
            [
                r["model"],
                r["seed"],
                f"{r['fit_slice']} / {r['eval_items']}",
                f"{rr['all_options']['accuracy_in_scope']:.3f}",
                f"{rr['options_per_judgment_20']['accuracy_in_scope']:.3f} ({pct(rr['options_per_judgment_20']['cost_usd'] / rr['all_options']['cost_usd'])} of the cost)",
                f"{k} options" if k else "all options (none passed)",
            ]
        )
    return table(["Model", "Seed", "Fit / eval items", "All options: accuracy", "20 options: accuracy (cost)", "Plan"], rows)


def label_paired() -> str:
    d = load("paired-label")
    rows = []
    for name, label in (
        ("results_600", "600 items (the table above)"),
        ("reshape_2000", "2,000 items (embedding shortlist)"),
        ("classifier_5500", "5,500 items (classifier shortlist)"),
    ):
        for k, o in d["sets"][name]["options"].items():
            rows.append(
                [
                    label,
                    f"{k} nearest",
                    f"{o['n_in_scope']:,}",
                    f"{o['accuracy_a']:.3f}",
                    f"{o['accuracy_b']:.3f}",
                    pct(o["accuracy_a"] / o["accuracy_b"], 1),
                    f"{o['difference_a_minus_b']:+.3f} [{o['paired_95_interval'][0]:+.3f}, {o['paired_95_interval'][1]:+.3f}]",
                    f"±{o['unpaired_95_halfwidth']:.3f}",
                    f"{o['only_a_right']} / {o['only_b_right']}",
                    f"{o['mcnemar_exact_p']:.3f}",
                ]
            )
    headers = ["Items", "Options", "In scope", "Fewer options", "All options", "Kept", "Difference [95%]", "Unpaired ±"]
    return table([*headers, "Only fewer / only all", "p"], rows)


FAILED = "failed, see errors"


def same_pick(share: float, n: int, digits: int) -> str:
    """A same-answer share with how many items changed, e.g. "92.7% (22 of 300 changed)"."""
    return f"{pct(share, digits)} ({n - round(share * n)} of {n} changed)"


def label_order() -> str:
    """Every label-order run against the first original-order run: the repeat of the original order, then each shuffle."""
    rows = []
    for r in load_runs("label-order"):
        head = [r["model"], r["seed"], f"{r['n_items']} ({r['n_in_scope']})"]
        names = [("orig_b", "repeat of the original order")]
        names += [(f"shuffle_{k}", f"shuffle {k}") for k in range(1, r["shuffles"] + 1)]
        for key, label in names:
            c = r["comparisons"].get(f"{key}_vs_orig_a")
            if c is None:
                rows.append([*head, label, FAILED, "-", "-", "-", "-"])
                continue
            d = c["accuracy_b_minus_a_mean_ci95"]
            rows.append(
                [
                    *head,
                    label,
                    same_pick(c["same_pick"], c["n_both_answered"], 1),
                    f"{c['accuracy_a']:.3f} → {c['accuracy_b']:.3f}",
                    f"{d[0]:+.3f} [{d[1]:+.3f}, {d[2]:+.3f}]",
                    f"{c['only_a_right']} / {c['only_b_right']}",
                    f"{c['mcnemar_exact_p']:.3f}",
                ]
            )
    headers = ["Model", "Seed", "Utterances (in scope)", "Run", "Same pick as the original order", "Accuracy: original → run"]
    return table([*headers, "Difference [95%]", "Only original / only run right", "p"], rows)


# ---------------------------------------------------------------------------------------------------------------------------
# rank

RANK_VARIANTS = {
    "bm25": "BM25 order (free; the starting order)",
    "one_judgment_per_pair": "one judgment per pair (brute force)",
    "one_choice_over_n": "one Choice over all N",
    "windowed_choice_cap_50": "windows of 10 + final Choice (50 per request cap)",
}


def rank_by_n() -> str:
    """One table per list length N, each under a line giving the candidate set's recall of the relevant abstracts."""
    out = []
    for n, x in load("scifact-rank")["by_n"].items():
        v = x["variants"]
        ref = v["one_judgment_per_pair"]
        qualifying, rows = [], []
        for key, label in RANK_VARIANTS.items():
            r = v.get(key)
            if r is None:
                continue
            diff = r.get("ndcg10_minus_per_pair_mean_ci95")
            rows.append(
                [
                    label,
                    f"{r['ndcg10']:.3f}",
                    f"[{r['ndcg10_ci95'][0]:.2f}, {r['ndcg10_ci95'][1]:.2f}]",
                    "-" if diff is None else f"{diff[0]:+.3f} [{diff[1]:+.3f}, {diff[2]:+.3f}]",
                    r["requests"],
                    f"{r['input_tokens']:,}",
                    money(r["cost_usd"]),
                    "-" if r["wall_time_s"] is None else f"{r['wall_time_s']} s",
                ]
            )
            if (
                key not in ("bm25", "one_judgment_per_pair")
                and r["cost_usd"] < ref["cost_usd"]
                and r["ndcg10"] >= TOLERANCE * ref["ndcg10"]
                and diff[2] > 0
            ):
                qualifying.append((len(rows) - 1, r["cost_usd"], r["requests"], r["wall_time_s"]))
        headers = ["Run", "nDCG@10 ↑", "95% interval", "Change vs brute force (+ better)", "Requests ↓", "Input tokens ↓"]
        out.append(
            f"**N = {n} candidates per claim** (the candidate set contains {x['gold_recall_of_candidates'] * 100:.0f}% of the relevant abstracts, which caps every score):\n\n"
            + table([*headers, "Cost ↓", "Wall time ↓"], mark(rows, cheapest(qualifying)))
        )
    return "\n\n".join(out)


def rank_more_runs() -> str:
    rows = []
    for r in with_primary("scifact-rank", seed=0):
        for n, x in r["by_n"].items():
            v = x["variants"]
            a = v["one_judgment_per_pair"]
            for key, name in (("one_choice_over_n", "one Choice"), ("windowed_choice_cap_50", "windows")):
                b = v.get(key)
                if b is None or "ndcg10_minus_per_pair_mean_ci95" not in b:
                    continue
                diff = b["ndcg10_minus_per_pair_mean_ci95"]
                rows.append(
                    [
                        r.get("model", JEV),
                        r["seed"],
                        r["n_queries"],
                        n,
                        name,
                        f"{a['ndcg10']:.3f}",
                        f"{b['ndcg10']:.3f}",
                        f"{diff[0]:+.3f} [{diff[1]:+.3f}, {diff[2]:+.3f}]",
                        f"{a['requests']} → {b['requests']}",
                        f"{(b['cost_usd'] / a['cost_usd'] - 1) * 100:+.0f}%" if a["cost_usd"] else "-",
                    ]
                )
    headers = ["Model", "Seed", "Claims", "N", "Variant", "Per pair nDCG@10", "Variant nDCG@10", "Change", "Requests"]
    return table([*headers, "Cost"], rows)


def rank_shuffles() -> str:
    """Every shuffled-order repeat of the one-Choice run at N=100."""
    rows = []
    for r in load_runs("scifact-rank"):
        v = r["by_n"].get("100", {}).get("variants", {})
        for k in (1, 2, 3):
            x = v.get(f"one_choice_shuffled_{k}")
            if x is None:
                continue
            ci = x["ndcg10_minus_unshuffled_choice_mean_ci95"]
            rows.append(
                [
                    r["seed"],
                    f"shuffle {k}",
                    f"{v['one_choice_over_n']['ndcg10']:.3f}",
                    f"{x['ndcg10']:.3f}",
                    f"{ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]",
                    pct(x["top1_agrees_with_unshuffled_choice"]),
                ]
            )
    return table(["Seed", "Run", "Original order nDCG@10", "Shuffled nDCG@10", "Change", "Same top pick"], rows)


def rank_order() -> str:
    """Every one-Choice rerun at N=100 against the original BM25-order run: the repeats of the identical question, then the shuffles."""
    rows = []
    for r in load_runs("scifact-rank-order"):
        v = r["by_n"]["100"]["variants"]
        ref = v["one_choice_over_n"]["ndcg10"]
        head = [r["model"], r["seed"], r["n_queries"]]
        names = [(f"one_choice_repeat_{k}", "repeat of the identical question") for k in range(1, r["repeats"] + 1)]
        names += [(f"one_choice_shuffled_{k}", f"shuffle {k}") for k in range(1, r["shuffles"] + 1)]
        for key, label in names:
            x = v.get(key)
            if x is None:
                rows.append([*head, label, FAILED, "-", "-"])
                continue
            ci = x["ndcg10_minus_unshuffled_choice_mean_ci95"]
            rows.append(
                [
                    *head,
                    label,
                    same_pick(x["top1_agrees_with_unshuffled_choice"], x["queries_ranked"], 0),
                    f"{ref:.3f} → {x['ndcg10']:.3f}",
                    f"{ci[0]:+.3f} [{ci[1]:+.3f}, {ci[2]:+.3f}]",
                ]
            )
    headers = ["Model", "Seed", "Claims", "Run", "Same top pick as the original order", "nDCG@10: original → run"]
    return table([*headers, "Change [95%]"], rows)


# ---------------------------------------------------------------------------------------------------------------------------
# group


def group_clinc() -> str:
    res = load("group-clinc")["results"]
    ref = res["all_pairs"]
    rows, qualifying = [], []
    for key, r in res.items():
        label = "all pairs (brute force)" if key == "all_pairs" else key.replace("neighbours_", "") + " nearest neighbours judged"
        rows.append(
            [
                label,
                f"{r['adjusted_rand_index']:.3f}",
                r["clusters"],
                f"{r['pairs_judged']:,} ({r['share_of_all_pairs'] * 100:.1f}%)",
                r["requests"],
                f"{r['input_tokens']:,}",
                money(r["input_tokens"] * 0.042 / 1e6),
                f"{r['wall_time_s']} s",
            ]
        )
        if key != "all_pairs" and r["adjusted_rand_index"] >= TOLERANCE * ref["adjusted_rand_index"]:
            qualifying.append((len(rows) - 1, r["input_tokens"], r["requests"], r["wall_time_s"]))
    return table(
        ["Run", "ARI ↑", "Clusters", "Pairs judged ↓", "Requests ↓", "Input tokens ↓", "Cost ↓", "Wall time ↓"],
        mark(rows, cheapest(qualifying)),
    )


def group_more_runs() -> str:
    rows = []
    for r in with_primary("group-clinc", seed=0, model=JEV):
        rr = r["results"]
        a = rr["all_pairs"]
        rows.append(
            [
                r["model"],
                r["seed"],
                r["items"],
                f"{a['adjusted_rand_index']:.3f}",
                *(
                    f"{rr[k]['adjusted_rand_index']:.3f}" if k in rr else "-"
                    for k in ("neighbours_3", "neighbours_6", "neighbours_12")
                ),
                f"{a['requests']} → {rr['neighbours_12']['requests']}" if "neighbours_12" in rr else "-",
            ]
        )
    return table(["Model", "Seed", "Items", "All pairs", "k=3", "k=6", "k=12", "Requests: all pairs → k=12"], rows)


def group_fitted_plan() -> str:
    rows = []
    for model, d in fit_runs("group-fit"):
        ref = d["reference"]["all_pairs"]
        run, plan, f = d["fitted_run"], d["plan"], d["fit"]
        rows += [
            [
                model,
                f"all pairs (brute force, {d['items']} items)",
                f"{ref['adjusted_rand_index']:.3f}",
                "100%",
                ref["requests"],
                f"{ref['input_tokens']:,}",
                money(ref["input_tokens"] * 0.042 / 1e6),
                f"{ref['wall_time_s']} s",
            ],
            [
                model,
                f"with the fitted plan ({plan['knobs']['neighbours']} neighbours)",
                f"{run['adjusted_rand_index']:.3f}",
                pct(run["share_of_all_pairs"], 1),
                run["requests"],
                f"{run['input_tokens']:,}",
                money(run["cost_usd"]),
                f"{run['wall_time_s']} s",
            ],
            [
                model,
                f"fitting the plan (once, {d['anchors']} anchors)",
                "-",
                f"{f['pairs_judged']:,} pairs",
                f["requests"],
                f"{f['input_tokens']:,}",
                money(f["cost_usd"]),
                f"{f['wall_time_s']} s",
            ],
        ]
    return table(["Model", "Run", "ARI ↑", "Pairs judged ↓", "Requests ↓", "Input tokens ↓", "Cost ↓", "Wall time ↓"], rows)


def group_improved_runs() -> list[tuple[str, dict]]:
    return [(JEV, load("group-criteria"))] + [(str(r.get("model")), r) for r in load_runs("group-criteria")]


def group_improved() -> str:
    rows = []
    for model, d in group_improved_runs():
        r = d["runs"]
        rows.append(
            [
                model,
                d["seed"],
                f"{d['items']} ({d['gold_clusters']} intents)",
                f"{r['all_pairs']['adjusted_rand_index']:.3f}",
                *(f"{r[k]['adjusted_rand_index']:.3f}" for k in ("neighbours_3", "neighbours_6", "neighbours_12")),
                f"{r['all_pairs']['requests']} → {r['neighbours_6']['requests']}",
            ]
        )
    return table(["Model", "Seed", "Items", "All pairs", "k=3", "k=6", "k=12", "Requests: all pairs → k=6"], rows)


# ---------------------------------------------------------------------------------------------------------------------------
# match


def match_rows() -> tuple[dict, list[tuple[str, str]], list[list[object]], int | None]:
    """The Abt-Buy table's rows and the ★ row: the cheapest blocked row whose F1 is within the tolerance of all pairs'."""
    d = load("match-abtbuy")
    r_all = d["runs"]["all_pairs"]
    names = [
        ("all_pairs", f"all pairs (brute force, {d['all_pairs']:,} pairs)"),
        ("neighbours_1", "1 nearest neighbour"),
        ("neighbours_3", "3 nearest"),
        ("neighbours_5", "5 nearest"),
        ("neighbours_10", "10 nearest"),
        ("with_fitted_plan", f"with the fitted plan ({d['plan']['knobs']['neighbours']} nearest)"),
    ]
    rows, qualifying = [], []
    for key, label in names:
        r = d["runs"][key]
        rows.append(
            [
                label,
                f"{r['precision']:.3f}",
                f"{r['recall']:.3f}",
                f"{r['f1']:.3f}",
                f"{r['pairs_judged']:,} ({pct(r['share_of_all_pairs'], 1)})",
                r["requests"],
                f"{r['input_tokens']:,}",
                money(r["cost_usd"]),
                f"{r['wall_time_s']} s",
            ]
        )
        if key.startswith("neighbours_") and r["f1"] >= TOLERANCE * r_all["f1"] and r["input_tokens"] < r_all["input_tokens"]:
            qualifying.append((len(rows) - 1, r["input_tokens"], r["requests"], r["wall_time_s"]))
    f = d["fit"]
    rows.append(
        [
            "fitting the plan (once, on 60 left records)",
            "-",
            "-",
            "-",
            f"{f['pairs_judged']:,}",
            f["requests"],
            f"{f['input_tokens']:,}",
            money(f["cost_usd"]),
            f"{f['wall_time_s']} s",
        ]
    )
    return d, names, rows, cheapest(qualifying)


def match_abtbuy() -> str:
    _, _, rows, best = match_rows()
    headers = ["Run", "Precision ↑", "Recall ↑", "F1 ↑", "Pairs judged ↓", "Requests ↓", "Input tokens ↓", "Cost ↓"]
    return table([*headers, "Wall time ↓"], mark(rows, best))


def match_more_runs() -> str:
    rows = []
    for r in with_primary("match-abtbuy", model=JEV):
        a, k3, fp = r["runs"]["all_pairs"], r["runs"]["neighbours_3"], r["runs"].get("with_fitted_plan")
        kk = r.get("plan", {}).get("knobs", {}).get("neighbours")
        rows.append(
            [
                r["model"],
                f"{r['left']} x {r['right']}",
                f"{a['f1']:.3f}",
                f"{k3['f1']:.3f} ({pct(k3['share_of_all_pairs'], 1)} of pairs)",
                f"{kk} neighbours: {fp['f1']:.3f} ({pct(fp['share_of_all_pairs'], 1)} of pairs)" if fp else "-",
                f"{a['requests']} → {k3['requests']}",
                f"{a['input_tokens']:,} → {k3['input_tokens']:,}",
            ]
        )
    headers = ["Model", "Sample", "All pairs F1", "3 neighbours F1", "Fitted plan F1", "Requests: all pairs → 3 neighbours"]
    return table([*headers, "Tokens: all pairs → 3 neighbours"], rows)


def match_assignment() -> str:
    rows = []
    for r in with_primary("match-abtbuy", model=JEV):
        for key, label in (
            ("optimal_one_to_one", "optimal one-to-one"),
            ("greedy_one_to_one", "greedy one-to-one"),
            ("many_to_one", "many-to-one"),
        ):
            a = r.get("assignment_on_all_pairs", {}).get(key)
            if a:
                rows.append([r["model"], label, f"{a['precision']:.3f}", f"{a['recall']:.3f}", f"{a['f1']:.3f}", a["matched"]])
    return table(["Model", "Assignment", "Precision ↑", "Recall ↑", "F1 ↑", "Pairs returned"], rows)


# ---------------------------------------------------------------------------------------------------------------------------
# minimize and search (simulated)


def minimize_cells() -> dict[tuple[int, float], dict[int, dict]]:
    """The simulation's results by (lines, noise), then by votes."""
    cells: dict[tuple[int, float], dict[int, dict]] = {}
    for key, r in load("minimize-sim")["results"].items():
        parts = dict(p.split("=") for p in key.split(","))
        cells.setdefault((int(parts["n"]), float(parts["noise"])), {})[int(parts.get("votes", 1))] = r
    return cells


def minimize_sim() -> str:
    rows = []
    for (n, noise), by_votes in sorted(minimize_cells().items()):
        base = by_votes[1]

        def cell(v: int, by_votes: dict = by_votes) -> str:
            return f"{by_votes[v]['jephos_exact'] * 100:.0f}% ({by_votes[v]['jephos_judgments']:.0f})" if v in by_votes else "-"

        rows.append(
            [
                n,
                f"{noise * 100:.0f}%",
                cell(1),
                cell(3),
                cell(5),
                f"{base['sequential_exact'] * 100:.0f}% ({base['sequential_judgments']:.0f})",
                f"{base['jephos_steps']:.0f} vs {base['sequential_steps']:.0f}",
            ]
        )
    headers = [
        "Lines",
        "Noise",
        "jephos, 1 vote: exact (judgments)",
        "3 votes",
        "5 votes",
        "Sequential baseline: exact (judgments)",
    ]
    return table([*headers, "Steps, 1 vote: jephos vs sequential"], rows)


def search_by_error() -> dict[str, list[tuple[int, dict]]]:
    by_error: dict[str, list[tuple[int, dict]]] = {}
    for key, r in load("search-sim")["results"].items():
        error, beam = key.split(",")
        by_error.setdefault(error, []).append((int(beam.split("=")[1]), r))
    return by_error


def search_sim() -> str:
    """★ on the narrowest beam within the tolerance of the best accuracy at each error rate."""
    rows = []
    for error, items in search_by_error().items():
        top = max(r["leaf_accuracy"] for _, r in items)
        pick = min(b for b, r in items if r["leaf_accuracy"] >= TOLERANCE * top)
        for b, r in items:
            row = [error.replace("error=", "") + " per node", b, f"{r['leaf_accuracy'] * 100:.1f}%", r["judgments_per_item"]]
            rows.append(["★ **" + row[0] + "**", f"**{b}**", f"**{row[2]}**", f"**{row[3]}**"] if b == pick else row)
    return table(["Per-node error", "Beam", "Leaf accuracy ↑", "Judgments per item ↓"], rows)


# ---------------------------------------------------------------------------------------------------------------------------
# more datasets


def packed_keys(runs: dict) -> list[str]:
    """The packed runs of a result (pack_5, pack_25, ...), in pack-size order; pack_1* are the brute force and its repeat."""
    return sorted((k for k in runs if k.startswith("pack_") and not k.startswith("pack_1")), key=lambda k: int(k.split("_")[1]))


def onet_questions() -> str:
    rows = []
    for model, d in [(JEV, load("onet-questions"))] + [(str(r.get("model")), r) for r in load_runs("onet-questions")]:
        r = d["runs"]
        base, noise = r["pack_1_run_a"], r.get("pack_1_run_b")
        rows.append(
            [
                model,
                f"1 per request (brute force, {d['questions']} questions)",
                "-",
                f"{base['agreement_with_reference']:.3f}",
                base["requests"],
                f"{base['input_tokens']:,}",
                money(base["cost_usd"]),
                f"{base['wall_time_s']} s",
            ]
        )
        if noise:
            rows.append(
                [
                    model,
                    f"1 per request again (first {noise['questions']} questions)",
                    f"{noise['flip_rate'] * 100:.1f}%",
                    f"{noise['agreement_with_reference']:.3f}",
                    noise["requests"],
                    f"{noise['input_tokens']:,}",
                    "-",
                    "-",
                ]
            )
        for key in packed_keys(r):
            x = r[key]
            rows.append(
                [
                    model,
                    f"{key.split('_')[1]} per request",
                    f"{x['flip_rate'] * 100:.1f}%",
                    f"{x['agreement_with_reference']:.3f}",
                    x["requests"],
                    f"{x['input_tokens']:,}",
                    money(x["cost_usd"]),
                    f"{x['wall_time_s']} s",
                ]
            )
    headers = ["Model", "Run", "Differs from brute force ↓", "Agrees with reference ↑", "Requests ↓", "Input tokens ↓"]
    return table([*headers, "Cost ↓", "Wall time ↓"], rows)


def when2call() -> str:
    rows = []
    for model, d in [(JEV, load("when2call-pack"))] + [(str(r.get("model")), r) for r in load_runs("when2call-pack")]:
        r = d["runs"]
        for key in ["pack_1_run_a", "pack_1_run_b", *packed_keys(r)]:
            x = r[key]
            label = {
                "pack_1_run_a": f"1 per request (brute force, {d['tasks']} tasks)",
                "pack_1_run_b": "1 per request again",
            }.get(key, f"{key.split('_')[1]} per request")
            rows.append(
                [
                    model,
                    label,
                    "-" if "flip_rate" not in x else f"{x['flip_rate'] * 100:.1f}%",
                    f"{x['accuracy_vs_gold']:.3f}",
                    x["requests"],
                    f"{x['input_tokens']:,}",
                    money(x["cost_usd"]),
                    f"{x['wall_time_s']} s",
                ]
            )
    headers = ["Model", "Run", "Differs from brute force ↓", "Accuracy ↑", "Requests ↓", "Input tokens ↓", "Cost ↓"]
    return table([*headers, "Wall time ↓"], rows)


def amazon_google() -> str:
    ag = load_runs("match-amazon-google")[0]
    r = ag["runs"]
    rows = []
    for key, label in [
        ("neighbours_1", "1 nearest"),
        ("neighbours_3", "3 nearest"),
        ("neighbours_5", "5 nearest"),
        ("neighbours_10", "10 nearest"),
        ("with_fitted_plan", f"with the fitted plan ({ag['plan']['knobs']['neighbours']} nearest)"),
    ]:
        x = r[key]
        rows.append(
            [
                label,
                f"{x['precision']:.3f}",
                f"{x['recall']:.3f}",
                f"{x['f1']:.3f}",
                f"{x['pairs_judged']:,} ({pct(x['share_of_all_pairs'], 2)})",
                x["requests"],
                f"{x['input_tokens']:,}",
                money(x["cost_usd"]),
            ]
        )
    f = ag["fit"]
    rows.append(
        [
            f"fitting the plan (once, {f['pairs_judged']:,} pairs)",
            "-",
            "-",
            "-",
            f"{f['pairs_judged']:,}",
            f["requests"],
            f"{f['input_tokens']:,}",
            money(f["cost_usd"]),
        ]
    )
    return table(["Run", "Precision ↑", "Recall ↑", "F1 ↑", "Pairs judged ↓", "Requests ↓", "Input tokens ↓", "Cost ↓"], rows)


def amazon_google_brute_force() -> str:
    runs = [(str(r.get("model")), r) for r in load_runs("match-amazon-google-small")]
    runs += [(str(r.get("model")), r) for r in load_runs("match-amazon-google") if "perplexity" in str(r.get("model"))]
    rows = []
    for model, d in runs:
        r = d["runs"]
        for key, label in [
            ("all_pairs", f"all pairs ({d['left'] * d['right']:,})"),
            ("neighbours_1", "1 nearest"),
            ("neighbours_3", "3 nearest"),
            ("neighbours_5", "5 nearest"),
            ("neighbours_10", "10 nearest"),
            ("with_fitted_plan", f"fitted plan ({d['plan']['knobs']['neighbours']} nearest)"),
        ]:
            x = r[key]
            rows.append(
                [
                    model,
                    f"{d['left']} x {d['right']}",
                    label,
                    f"{x['precision']:.3f}",
                    f"{x['recall']:.3f}",
                    f"{x['f1']:.3f}",
                    f"{x['pairs_judged']:,}",
                    f"{x['input_tokens']:,}",
                    money(x["cost_usd"]),
                ]
            )
    headers = ["Model", "Sample", "Run", "Precision ↑", "Recall ↑", "F1 ↑", "Pairs judged ↓", "Input tokens ↓", "Cost ↓"]
    return table(headers, rows)


def newsgroups() -> str:
    ng = load("search-newsgroups")
    r = ng["runs"]
    rows = []
    for key, label in [
        ("flat_choice_over_19_groups", "one Choice over all 19 groups (reference)"),
        ("beam_1", "tree walk, beam 1"),
        ("beam_2", "tree walk, beam 2"),
        ("beam_3", "tree walk, beam 3"),
        ("with_fitted_plan", f"tree walk with the fitted plan (beam {ng['plan']['knobs']['beam']})"),
    ]:
        x = r[key]
        rows.append(
            [
                label,
                f"{x['leaf_accuracy']:.3f}",
                f"{x['topic_accuracy']:.3f}",
                "-" if "agreement_with_flat" not in x else f"{x['agreement_with_flat']:.3f}",
                x["judgments"],
                x["requests"],
                f"{x['input_tokens']:,}",
                money(x["cost_usd"]),
            ]
        )
    f = ng["fit"]
    rows.append(
        [
            f"fitting the plan (once, {ng['fit_posts']} posts)",
            "-",
            "-",
            "-",
            "-",
            f["requests"],
            f"{f['input_tokens']:,}",
            money(f["cost_usd"]),
        ]
    )
    headers = ["Run", "Group accuracy ↑", "Topic accuracy ↑", "Agrees with flat ↑", "Judgments ↓", "Requests ↓", "Input tokens ↓"]
    return table([*headers, "Cost ↓"], rows)


def group_prompts() -> str:
    names = [
        ("plain", 'plain: "Do these two utterances express the same intent?"'),
        ("with_criteria", "plain, with criteria"),
        ("same_action", '"Would a virtual assistant handle these two utterances with the same action?"'),
        ("same_action_with_criteria", "same-action question, with criteria"),
    ]
    rows = []
    for r in load_runs("group-prompts"):
        for key, label in names:
            x = r["runs"][key]
            rows.append(
                [
                    str(r.get("model")),
                    label,
                    f"{x['adjusted_rand_index']:.3f}",
                    f"{x['clusters']} (gold: {r['gold_clusters']})",
                    pct(x["share_judged_same"], 0),
                    f"{x['input_tokens']:,}",
                ]
            )
    return table(["Model", "Question", "ARI ↑", "Clusters found", "Pairs judged same", "Input tokens ↓"], rows)


def wording_checks() -> str:
    rows = []
    for r in load_runs("wording-checks"):
        for key, label in [("plain", "plain"), ("with_criteria", "plain, with criteria"), ("reworded", "reworded")]:
            f, m = r["filter"]["runs"][key], r["match"]["runs"][key]
            rows.append(
                [
                    str(r.get("model")),
                    label,
                    f"{f['auroc_vs_gold']:.3f}",
                    pct(f["share_yes"], 1),
                    f"{m['f1']:.3f}",
                    f"{m['precision']:.3f} / {m['recall']:.3f}",
                ]
            )
    return table(
        ["Model", "Question", "filter AUROC ↑", "filter: share judged yes", "match F1 ↑", "match precision / recall"], rows
    )


# ---------------------------------------------------------------------------------------------------------------------------
# how much the numbers move


def group_repeats() -> str:
    """The repeated improved-question `group` runs: ARI range and mean per setting, and the neighbour counts the fit chose."""
    reps = [(str(r.get("model")), r) for r in load_runs("group-criteria-repeat")]
    models = {
        JEV: (load("group-criteria"), [r for m, r in reps if "jev" in m]),
        MODEL_ID[SECOND]: (
            next((r for r in load_runs("group-criteria") if "liquid" in str(r.get("model"))), None),
            [r for m, r in reps if "liquid" in m],
        ),
    }
    rows = []
    for model, (first, rs) in models.items():
        if first is None:
            continue
        allr = [first] + rs
        for key, label in [
            ("neighbours_3", "3 neighbours"),
            ("neighbours_6", "6 neighbours"),
            ("neighbours_12", "12 neighbours"),
            ("with_fitted_plan", "the fitted plan's run"),
        ]:
            vals = [r["runs"][key]["adjusted_rand_index"] for r in allr if key in r["runs"]]
            rows.append([model, label, len(vals), f"{min(vals):.3f} to {max(vals):.3f}", f"{sum(vals) / len(vals):.3f}"])
        ks = [r["plan"]["knobs"]["neighbours"] for r in allr if "plan" in r]
        rows.append([model, "neighbours the fit chose", len(ks), ", ".join(str(k) for k in ks), "-"])
    return table(["Model", "Run", "Repeats", "ARI range", "ARI mean"], rows)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return centre - half, centre + half


def proportion_intervals() -> str:
    """95% Wilson intervals of proportions measured on a known number of items."""
    rows = []

    def add(label: str, k: int, n: int) -> None:
        lo, hi = wilson(k, n)
        rows.append([label, f"{k}/{n}", pct(k / n, 1), f"{pct(lo, 1)} to {pct(hi, 1)}"])

    r = load("onet-questions")["runs"]
    n, nb = r["pack_50"]["questions"], r["pack_1_run_b"]["questions"]
    add("O*NET, Jev: answers changed by 50 questions per request", round(r["pack_50"]["flip_rate"] * n), n)
    add("O*NET, Jev: answers changed by a repeat of the brute force", round(r["pack_1_run_b"]["flip_rate"] * nb), nb)
    for rr in load_runs("onet-questions"):
        if "liquid" in str(rr.get("model")):
            n = rr["runs"]["pack_50"]["questions"]
            add("O*NET, second model: answers changed by 50 per request", round(rr["runs"]["pack_50"]["flip_rate"] * n), n)
    w = load("when2call-pack")
    add("When2Call, Jev: brute-force accuracy", round(w["runs"]["pack_1_run_a"]["accuracy_vs_gold"] * w["tasks"]), w["tasks"])
    ng = load("search-newsgroups")
    for key, label in (("flat_choice_over_19_groups", "flat Choice"), ("beam_1", "tree walk (beam 1)")):
        add(f"Newsgroups, Jev: {label} group accuracy", round(ng["runs"][key]["leaf_accuracy"] * ng["posts"]), ng["posts"])
    add("Abt-Buy, Jev: recall of all pairs", round(load("match-abtbuy")["runs"]["all_pairs"]["recall"] * 100), 100)
    return table(["Quantity", "Count", "Value", "95% interval"], rows)


def scaling() -> str:
    d = load("scaling")
    rows = []
    for row in d["rows"]:
        if row["n"] not in (100, 2000, 10000, 100000):
            continue
        c = row["formula"]
        cell = lambda k: f"{c[k]['judgments']:,} ({c[k]['requests']:,})"  # noqa: E731
        keys = ("filter_brute", "filter_packed", "group_all_pairs", "group_blocked", "match_all_pairs", "match_blocked")
        rows.append([f"{row['n']:,}", *(cell(k) for k in keys)])
    return table(
        [
            "n",
            "filter, 1 per request",
            f"filter, {d['pack']} per request",
            "group, all pairs",
            f"group, {d['neighbours']} neighbours",
            "match, all pairs",
            f"match, {d['neighbours']} neighbours",
        ],
        rows,
    )


# ---------------------------------------------------------------------------------------------------------------------------
# summary, iterations, model comparison


def summary_table() -> str:
    """Per primitive: did the cheapest reshape within the tolerance match the brute force, and what it saved."""
    f = filter_choice()
    lab = label_choice()
    rank = load("scifact-rank")["by_n"]
    n_max = max(rank, key=int)
    one, rk_ref = rank[n_max]["variants"]["one_choice_over_n"], rank[n_max]["variants"]["one_judgment_per_pair"]
    m_d, m_names, _, m_best = match_rows()
    m_pick, m_ref = (m_d["runs"][m_names[m_best][0]] if m_best is not None else None), m_d["runs"]["all_pairs"]
    zero = [c[1] for k, c in minimize_cells().items() if k[1] == 0.0]
    j_ratio = statistics.mean(r["jephos_judgments"] / r["sequential_judgments"] for r in zero)
    s_ratio = statistics.mean(r["sequential_steps"] / r["jephos_steps"] for r in zero)
    a1, a2 = (next(r for b, r in search_by_error()["error=0.05"] if b == k) for k in (1, 2))
    pack, ref, noise = f["pack"], f["ref"], f["noise"]
    rows = [
        [
            "`filter`: pack questions into fewer requests",
            f"{'Yes' if f['best'] is not None else 'No'}: AUROC {pack['auroc_vs_gold']:.3f} vs {ref['auroc_vs_gold']:.3f}; changed decisions {pack['flip_rate'] * 100:.2f}% vs {noise['flip_rate'] * 100:.2f}% between two identical brute-force runs (on Jev; d1.2-ultra and pplx-decider-v1.2 change more answers than their own noise, so check it per model)",
            f"{ref['requests'] / pack['requests']:.0f}x fewer requests, {pct(1 - pack['input_tokens'] / ref['input_tokens'])} fewer tokens, {ref['wall_time_s'] / pack['wall_time_s']:.0f}x faster",
        ],
        [
            "`label`: show fewer options",
            f"Yes at {lab['k']} options: accuracy {lab['best_row']['accuracy_in_scope']:.3f} vs {lab['ref']['accuracy_in_scope']:.3f}; the automatic plan is more cautious than needed on CLINC"
            if lab["best"]
            else "No setting stayed within 3%",
            f"{pct(1 - lab['best_row']['cost_usd'] / lab['ref']['cost_usd'])} cheaper (same request count)"
            if lab["best"]
            else "-",
        ],
        [
            "`rank`: one question over all candidates",
            f"Yes, no measurable loss: {one['ndcg10']:.3f} vs {rk_ref['ndcg10']:.3f} nDCG@10 at N={n_max} (interval includes 0); windows: no gain",
            f"{rk_ref['requests'] / one['requests']:.0f}x fewer requests, {pct(1 - one['cost_usd'] / rk_ref['cost_usd'])} cheaper, {rk_ref['wall_time_s'] / one['wall_time_s']:.1f}x faster",
        ],
        group_verdict(),
    ]
    if m_pick:
        rows.append(
            [
                "`match`: judge only near candidates",
                f"Yes: F1 {m_pick['f1']:.3f} vs {m_ref['f1']:.3f} at {m_pick['pairs_judged']:,} of {m_d['all_pairs']:,} pairs (an easy benchmark)",
                f"{pct(m_pick['pairs_judged'] / m_d['all_pairs'], 1)} of the pairs, {m_ref['requests'] / m_pick['requests']:.0f}x fewer requests",
            ]
        )
    rows += [
        [
            "`minimize`: batch the candidates (simulated)",
            "Yes with a perfect judge; with noisy verdicts it needs repeated judgments",
            f"With a perfect judge: {pct(1 - j_ratio)} fewer judgments and about {s_ratio:.0f}x fewer sequential steps; with repeated judgments (3 votes) it uses about 2 to 3 times the baseline's judgments",
        ],
        [
            "`search`: beam (simulated)",
            "Cannot say against a brute force (none is possible); within the simulation a beam of 2 repairs most early errors",
            f"Costs {a2['judgments_per_item'] / a1['judgments_per_item']:.1f}x the judgments of beam 1 and finds the leaf {(a2['leaf_accuracy'] - a1['leaf_accuracy']) * 100:.0f} points more often (5% error)",
        ],
    ]
    return table(["What is reshaped", "Did it match the brute force?", "What it saved"], rows)


def group_verdict() -> list[str]:
    """The Summary's `group` row, from the improved-question runs on Jev (the question the Jev figure above it uses)."""
    runs = [d for model, d in group_improved_runs() if model == JEV]
    k = "neighbours_6"
    pairs = [(r["runs"][k]["adjusted_rand_index"], r["runs"]["all_pairs"]["adjusted_rand_index"]) for r in runs]
    kept = sum(b >= TOLERANCE * a for b, a in pairs)
    ref, six = runs[0]["runs"]["all_pairs"], runs[0]["runs"][k]
    plain = load("group-clinc")["results"]["all_pairs"]["adjusted_rand_index"]
    improved, wording = "4.4.1 With the improved question", "4.8.5 Does the wording of the question matter? (group)"
    return [
        "`group`: judge only near neighbours",
        f"With the improved question, yes on {kept} of {len(runs)} Jev samples: 6 neighbours score "
        + ", ".join(f"{b:.3f} vs {a:.3f}" for b, a in pairs)
        + f" ARI against all pairs. With the plain wording the brute force itself is weak ({plain:.3f}), which is why section 4.4 looks different "
        f"([4.4.1](#{blocks.anchor(improved)}), [4.8.5](#{blocks.anchor(wording)}))",
        f"{pct(six['pairs_judged'] / ref['pairs_judged'], 1)} of the pairs, {ref['requests'] / six['requests']:.0f}x fewer requests",
    ]


def iterations_table() -> str:
    """Every benchmark and model with more than one iteration: brute-force score over them, and how often each reshape kept 97%."""
    rows = []
    for r in iterations.summarize(RESULTS):
        if r["iterations"] < 2:
            continue
        rows.append(
            [
                f"`{r['bench']}`",
                r["model"],
                iterations.size_label(r["size"]),
                f"{r['iterations']} (seeds {', '.join(map(str, r['seeds']))})",
                f"{r['brute_mean']:.3f} [{r['brute_min']:.3f}, {r['brute_max']:.3f}]",
                ", ".join(f"{label} {kept}/{n}" for label, (kept, n) in r["keeps"].items()),
            ]
        )
    headers = ["Benchmark", "Model", "Sample", "Iterations", "Brute force mean [min, max]", "Within 3% of the brute force"]
    return table(headers, rows)


def model_comparison(model: str) -> Callable[[], str]:
    """One model's brute force and cheapest reshape within the tolerance, per primitive and dataset."""

    def build() -> str:
        with extra_models():
            groups = [g for g in run_groups() if g["model"] == model]
        rows = []
        for g in sorted(groups, key=lambda g: SERIES[g["prim"]][:2]):
            prim, dataset, metric = SERIES[g["prim"]]
            bf = next(r for r in g["rows"] if r["kind"] == "brute")
            pk = next((r for r in g["rows"] if r["pick"]), None)
            head = [f"`{prim}`", f"{dataset} ({metric})", f"{bf['score']:.3f}", f"{bf['tokens']:,}"]
            if pk is None:
                rows.append(head + ["none within 3%", "-", "-", "-"])
            else:
                saving = f"**{pct(1 - pk['tokens'] / bf['tokens'])} fewer**"
                rows.append(head + [f"★ **{pk['name']}**", f"**{pk['score']:.3f}**", f"**{pk['tokens']:,}**", saving])
        headers = ["Primitive", "Dataset (metric)", "Brute force score", "Brute force tokens", "Cheapest within 3%", "Score"]
        return table([*headers, "Tokens", "Saving"], rows)

    return build


# ---------------------------------------------------------------------------------------------------------------------------
# the page

BLOCKS: dict[str, Callable[[], str]] = {
    "summary-table": summary_table,
    "iterations": iterations_table,
    "model-comparison-jev": model_comparison(JEV),
    "model-comparison-d12": model_comparison(SECOND),
    "model-comparison-pplx": model_comparison(THIRD),
    "model-comparison-subq": model_comparison(FOURTH),
    "filter-packing": filter_packing,
    "filter-more-runs": filter_more_runs,
    "filter-fitted-plan": filter_fitted_plan,
    "pooled-packing": pooled_packing,
    "label-fit": label_fit,
    "label-fit-candidates": label_fit_candidates,
    "label-estimators": label_estimators,
    "label-more-runs": label_more_runs,
    "label-paired": label_paired,
    "label-order": label_order,
    "rank-by-n": rank_by_n,
    "rank-more-runs": rank_more_runs,
    "rank-shuffles": rank_shuffles,
    "rank-order": rank_order,
    "group-clinc": group_clinc,
    "group-more-runs": group_more_runs,
    "group-fitted-plan": group_fitted_plan,
    "group-improved": group_improved,
    "match-abtbuy": match_abtbuy,
    "match-more-runs": match_more_runs,
    "match-assignment": match_assignment,
    "minimize-sim": minimize_sim,
    "search-sim": search_sim,
    "onet-questions": onet_questions,
    "when2call": when2call,
    "amazon-google": amazon_google,
    "amazon-google-brute-force": amazon_google_brute_force,
    "newsgroups": newsgroups,
    "group-prompts": group_prompts,
    "wording-checks": wording_checks,
    "group-repeats": group_repeats,
    "proportion-intervals": proportion_intervals,
    "scaling": scaling,
}
CONTENTS = "contents"  # built from the page's own headings once every other block is in place


def validate(text: str) -> None:
    """Raise BlockError unless the page's markers are well formed and match BLOCKS (plus the Contents block) one to one."""
    blocks.check_names(blocks.parse(text), {*BLOCKS, CONTENTS})


def render(text: str) -> str:
    """The page with every generated block rebuilt from the results; the prose is copied unchanged."""
    validate(text)
    bodies = {name: build() for name, build in BLOCKS.items()}
    page = blocks.inject(text, {**bodies, CONTENTS: ""})
    return blocks.inject(page, {**bodies, CONTENTS: blocks.contents(page)})


def read(path: Path) -> str:
    return path.read_bytes().decode("utf-8")  # not read_text(): it would turn \r\n into \n


def write(path: Path = PAGE) -> int:
    text = read(path)
    page = render(text)
    old = {b.name: blocks.inner(text, b) for b in blocks.parse(text)}
    changed = [b.name for b in blocks.parse(page) if blocks.inner(page, b) != old[b.name]]
    if page != text:
        path.write_bytes(page.encode("utf-8"))
    print(f"wrote {path}: " + (f"{len(changed)} block(s) changed: {', '.join(changed)}" if changed else "no block changed"))
    return 0


def result_numbers() -> list[float]:
    """Every number in the result files: values, and numbers inside keys and strings ("pack_100", "N=50")."""
    out: list[float] = []

    def walk(x: object) -> None:
        if isinstance(x, bool):
            return
        if isinstance(x, int | float):
            out.append(float(x))
        elif isinstance(x, str):
            out.extend(float(s) for s in re.findall(r"\d+(?:\.\d+)?", x))
        elif isinstance(x, dict):
            for k, v in x.items():
                walk(k)
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    for p in sorted(RESULTS.rglob("*.json")):
        walk(json.loads(p.read_text()))
    return out


def tracked_figures() -> list[Path]:
    try:
        out = subprocess.run(["git", "ls-files", "figures"], cwd=BENCH, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        return []
    return [BENCH / p for p in out.split()]


def figure_drift(drawn: Path, committed: Path) -> tuple[list[str], list[str]]:
    """The PNGs in `drawn` whose SHA-256 differs from the copy in `committed` (stale), and those with no copy there (missing)."""

    def digest(p: Path) -> str:
        return hashlib.sha256(p.read_bytes()).hexdigest()

    stale, missing = [], []
    for p in sorted(drawn.glob("*.png")):
        twin = committed / p.name
        if not twin.exists():
            missing.append(p.name)
        elif digest(p) != digest(twin):
            stale.append(p.name)
    return stale, missing


def figure_check(draw: Callable[[Path], int], committed: Path = COMMITTED_FIGURES) -> tuple[list[str], bool]:
    """Draw every figure into a temporary directory with `draw` (which returns an exit code) and compare it with `committed`.

    Returns the lines to print and whether the check failed."""
    with tempfile.TemporaryDirectory(prefix="jephos-figures-") as tmp:
        code = draw(Path(tmp))
        if code:
            return [f"(f) drawing the figures failed (exit code {code})"], True
        if not any(Path(tmp).glob("*.png")):
            return ["(f) drawing the figures wrote no PNG"], True
        stale, missing = figure_drift(Path(tmp), committed)
    if not stale and not missing:
        return ["(f) every figure matches a fresh drawing from the results"], False
    lines = ["(f) figures that differ from a fresh drawing of the results (run `run.py report --write`):"]
    if stale:
        lines.append(f"    stale: {', '.join(stale)}")
    if missing:
        lines.append(f"    missing from {committed.name}/: {', '.join(missing)}")
    return lines, True


def check(path: Path = PAGE, draw: Callable[[Path], int] | None = None) -> int:
    """Print what is out of step in the page; 1 if a block is stale, a link or cross-reference is broken, or a figure is missing
    or stale. `draw(directory)` draws every figure into a directory; without it the figures are not compared.

    The prose-number audit is printed too but never fails: it lists numbers a person should look at, not errors."""
    text = read(path)
    try:
        expected = render(text)
    except blocks.BlockError as e:
        print(f"markers: {e}")
        return 1
    failures = 0
    have = {b.name: blocks.inner(text, b) for b in blocks.parse(text)}
    stale = [b.name for b in blocks.parse(expected) if blocks.inner(expected, b) != have[b.name]]
    print(f"(a) stale blocks: {', '.join(stale)} (run `run.py report --write`)" if stale else "(a) every block is up to date")
    failures += bool(stale)

    anchors = {slug for _, _, slug in blocks.headings(expected)}
    broken = []
    for heading, target in blocks.links(expected):
        if target.startswith("#"):
            ok = target[1:] in anchors
        elif re.match(r"[a-z]+:", target):
            continue
        else:
            ok = (path.resolve().parent / target.split("#")[0]).exists() or (BENCH / target.split("#")[0]).exists()
        if not ok:
            broken.append(f"    [{heading}] {target}")
    print(f"(b) broken links: {len(broken)}" if broken else "(b) every link and Contents entry resolves", *broken, sep="\n")
    failures += bool(broken)

    bad = blocks.bad_xrefs(expected)
    print(f"(c) cross-references to a missing section: {len(bad)}" if bad else "(c) every section reference names a heading")
    for heading, written, number in bad:
        print(f"    [{heading}] {written!r}: no section {number}")
    failures += bool(bad)

    pool = blocks.number_pool(
        [float(s.replace(",", "")) for body in blocks_text(expected) for s in re.findall(r"\d[\d,]*(?:\.\d+)?", body)]
        + result_numbers()
    )
    loose = blocks.unmatched_numbers(expected, pool)
    print(f"(d) prose numbers found neither in a block nor in a result file: {len(loose)} (review by hand; not an error)")
    last = None
    for heading, number, context in loose:
        if heading != last:
            print(f"    {heading}")
            last = heading
        print(f"      {number:>8}  {context}")

    shown = {target for _, target in blocks.links(expected) if target.startswith("figures/")}
    missing = sorted(t for t in shown if not (BENCH / t).exists())
    unused = sorted(
        str(p.relative_to(BENCH)) for p in tracked_figures() if str(p.relative_to(BENCH)) not in shown or not p.exists()
    )
    print(
        "(e) every figure the page shows exists and every tracked figure is shown"
        if not missing and not unused
        else f"(e) figures missing: {', '.join(missing) or 'none'}; tracked but not shown or missing: {', '.join(unused) or 'none'}"
    )
    failures += bool(missing or unused)

    if draw is None:
        print("(f) figures not compared with a fresh drawing")
    else:
        lines, failed = figure_check(draw)
        print(*lines, sep="\n")
        failures += failed
    return 1 if failures else 0


def blocks_text(text: str) -> list[str]:
    return [blocks.inner(text, b) for b in blocks.parse(text)]
