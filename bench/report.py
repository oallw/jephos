"""Build bench/RESULTS.md from the result files in bench/results: one table per primitive and model.

    uv run python bench/report.py

Cost is input tokens at $0.042 per million (Jev's price; output is free). Wall time is the whole batch with the stated number of
requests in flight, so times are comparable only between rows of one table.
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results"
PRICE = 0.042 / 1e6


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def usd(tokens: int) -> str:
    return f"${tokens * PRICE:.4f}"


def table(headers: list[str], rows: list[list[str]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def filter_section() -> str:
    d = load("filter-packing")
    runs = d["runs"]
    names = {
        "pack_1_run_a": "1 question per request (reference)",
        "pack_1_run_b": "1 question per request, second run (noise floor)",
        "pack_5": "5 per request",
        "pack_25": "25 per request",
        "pack_100": "100 per request",
    }
    rows = []
    for key, label in names.items():
        r = runs[key]
        rows.append(
            [
                label,
                f"{r['auroc_vs_gold']:.3f}",
                "-" if "flip_rate" not in r else f"{r['flip_rate'] * 100:.2f}%",
                "-" if "mean_abs_p_shift" not in r else f"{r['mean_abs_p_shift']:.4f}",
                r["requests"],
                f"{r['input_tokens']:,}",
                usd(r["input_tokens"]),
                f"{r['wall_time_s']} s",
            ]
        )
    return (
        f"### filter: SciFact (claim, abstract) pairs, {d['n_pairs']:,} pairs ({d['n_gold']} gold), jev-1.14.0, 8 requests in flight\n\n"
        "Question: does the abstract bear on the claim? Score is AUROC of P(yes) against gold relevance; drift is measured against the first one-per-request run. "
        "The packing knob is the only one; fitting it is not implemented, so there is no plan column.\n\n"
        + table(
            [
                "Run",
                "AUROC vs gold",
                "Flip rate at 0.5",
                "Mean change in P(yes)",
                "Requests",
                "Input tokens",
                "Cost",
                "Wall time",
            ],
            rows,
        )
    )


def label_section() -> str:
    d = load("label-fit")
    runs = d["runs"]
    rows = []
    order = [
        ("all_options", "all 150 options per item (brute force)"),
        ("options_per_judgment_5", "5 nearest options, set by hand"),
        ("options_per_judgment_10", "10 nearest, by hand"),
        ("options_per_judgment_20", "20 nearest, by hand"),
        ("options_per_judgment_40", "40 nearest, by hand"),
        ("options_per_judgment_80", "80 nearest, by hand"),
        ("with_fitted_plan", f"with the fitted plan ({d['plan']['knobs']['options_per_judgment']} options)"),
    ]
    for key, label in order:
        r = runs[key]
        rows.append(
            [
                label,
                f"{r['accuracy_in_scope']:.3f}",
                f"{r['agreement_with_all_options'] * 100:.1f}%",
                r["requests"],
                f"{r['input_tokens']:,}",
                f"${r['cost_usd']:.4f}",
                f"{r['wall_time_s']} s",
            ]
        )
    f = d["fit"]
    rows.append(
        [
            "fitting the plan (200-item slice, once)",
            "-",
            "-",
            f["requests"],
            f"{f['input_tokens']:,}",
            f"${f['cost_usd']:.4f}",
            f"{f['wall_time_s']} s",
        ]
    )
    est = {c["options_per_judgment"]: c for c in d["plan"]["candidates"]}
    est_rows = [
        [k, f"{c['estimate']:.3f}", "-" if c["lower_bound"] is None else f"{c['lower_bound']:.3f}", c["note"] or "run"]
        for k, c in sorted(est.items())
    ]
    older = load("clinc150-reshape")
    older_rows = [
        [
            f"{k} nearest options",
            f"{v['accuracy_kept']:.3f}",
            f"{v['agreement_with_brute_force']['all'] * 100:.1f}%",
            f"${v['cost_per_1k_usd']:.4f}",
        ]
        for k, v in older["shortlist"].items()
    ]
    return (
        f"### label: CLINC150 intents, {d['eval_items']} held-out utterances, jev-1.14.0, 8 requests in flight, 25 questions per request\n\n"
        "A text-embedding shortlist over the 150 intent names stands in for the caller's retrieval. Accuracy is over in-scope utterances against the gold intent; "
        "agreement is how often the pick equals the all-options pick. The plan was fitted on a separate 200-item slice at tolerance 0.97.\n\n"
        + table(["Run", "Accuracy (in-scope)", "Agrees with all options", "Requests", "Input tokens", "Cost", "Wall time"], rows)
        + "\n\nWhat the fit estimated for each option count (and what it did):\n\n"
        + table(["Options per judgment", "Estimated quality kept", "Lower bound", "Outcome"], est_rows)
        + f"\n\nOn the same data the estimate can be set against the measured accuracy kept: k=20 measured {runs['options_per_judgment_20']['accuracy_in_scope'] / runs['all_options']['accuracy_in_scope']:.3f}, k=40 {runs['options_per_judgment_40']['accuracy_in_scope'] / runs['all_options']['accuracy_in_scope']:.3f}, k=80 {runs['options_per_judgment_80']['accuracy_in_scope'] / runs['all_options']['accuracy_in_scope']:.3f}.\n\n"
        f"Earlier, larger run with the previous runner (same model, {older['n_items']:,} utterances; requests and time were not recorded). Brute-force in-scope accuracy {older['brute_force']['top1_accuracy_in_scope']:.3f} at about ${older['brute_force']['cost_per_1k_usd_estimate']:.3f} per 1,000 items:\n\n"
        + table(["Option count", "Accuracy kept vs brute force", "Agrees with brute force", "Cost per 1,000 items"], older_rows)
    )


def rank_section() -> str:
    d = load("scifact-rank")
    names = {
        "bm25": "BM25 order (free)",
        "one_judgment_per_pair": "one judgment per pair (brute force)",
        "one_choice_over_n": "one Choice over all N",
        "windowed_choice_cap_50": "windows of 10 + final Choice (cap 50 per request)",
    }
    blocks = []
    for n, x in d["by_n"].items():
        rows = []
        for key, label in names.items():
            r = x["variants"].get(key)
            if r is None:
                continue
            diff = r.get("ndcg10_minus_per_pair_mean_ci95")
            rows.append(
                [
                    label,
                    f"{r['ndcg10']:.3f} [{r['ndcg10_ci95'][0]:.2f}, {r['ndcg10_ci95'][1]:.2f}]",
                    "-" if diff is None else f"{diff[0]:+.3f} [{diff[1]:+.3f}, {diff[2]:+.3f}]",
                    r["requests"],
                    f"{r['input_tokens']:,}",
                    f"${r['cost_usd']:.4f}",
                    "-" if r["wall_time_s"] is None else f"{r['wall_time_s']} s",
                ]
            )
        blocks.append(
            f"N = {n} candidates per claim (gold recall of the candidate set {x['gold_recall_of_candidates']:.2f}):\n\n"
            + table(["Run", "nDCG@10 [95% CI]", "Minus per-pair [95% CI]", "Requests", "Input tokens", "Cost", "Wall time"], rows)
        )
    return (
        f"### rank: SciFact claims, BM25 top-N, {d['n_queries']} claims, jev-1.14.0, {d['max_in_flight']} requests in flight\n\n"
        "Requests, tokens, cost and time are totals over all claims, each variant run as one concurrent batch. Rank has no fit, so there is no plan column. "
        "The per-pair run puts the claim inside each item; an earlier run that put it in the question scored lower (see the design doc).\n\n"
        + "\n\n".join(blocks)
    )


def group_section() -> str:
    d = load("group-clinc")
    rows = []
    for key, r in d["results"].items():
        label = (
            "all pairs (brute force)" if key == "all_pairs" else key.replace("neighbours_", "") + " nearest neighbours (blocking)"
        )
        rows.append(
            [
                label,
                f"{r['adjusted_rand_index']:.3f}",
                r["clusters"],
                f"{r['pairs_judged']:,} ({r['share_of_all_pairs'] * 100:.1f}%)",
                r["violations"],
                r["requests"],
                f"{r['input_tokens']:,}",
                usd(r["input_tokens"]),
                f"{r['wall_time_s']} s",
            ]
        )
    return (
        f"### group: CLINC150 utterances, {d['items']} items from {d['gold_clusters']} intents, jev-1.14.0, 8 requests in flight, 50 pairs per request\n\n"
        "Score is the adjusted Rand index against the intent partition. The blocker (nearest neighbours by text embedding) is the caller's; fitting the neighbour count is not implemented, so there is no plan column.\n\n"
        + table(
            ["Run", "ARI", "Clusters", "Pairs judged", "Contradicting triples", "Requests", "Input tokens", "Cost", "Wall time"],
            rows,
        )
    )


def minimize_section() -> str:
    d = load("minimize-sim")
    rows = []
    for key, r in d["results"].items():
        rows.append(
            [
                key.replace("n=", "").replace(",noise=", " lines, noise "),
                f"{r['jephos_exact'] * 100:.0f}%",
                f"{r['jephos_confirmed'] * 100:.0f}%",
                f"{r['jephos_judgments']:.1f}",
                f"{r['jephos_steps']:.1f}",
                f"{r['sequential_exact'] * 100:.0f}%",
                f"{r['sequential_judgments']:.1f}",
                f"{r['sequential_steps']:.1f}",
            ]
        )
    return (
        f"### minimize: simulated oracle (no model), {d['trials']} trials per row\n\n"
        "Two required lines among n; the oracle flips its verdict with the stated probability. A step is one round for jephos (all candidates judged together) and one oracle call for the sequential baseline, so steps stand in for latency. Minimize has no fit.\n\n"
        + table(
            [
                "Input",
                "jephos exact",
                "jephos confirmed",
                "jephos judgments",
                "jephos steps",
                "sequential exact",
                "sequential judgments",
                "sequential steps",
            ],
            rows,
        )
    )


def search_section() -> str:
    d = load("search-sim")
    rows = []
    for key, r in d["results"].items():
        error, beam = key.split(",")
        rows.append(
            [
                error.replace("error=", ""),
                beam.replace("beam=", ""),
                f"{r['leaf_accuracy'] * 100:.1f}%",
                r["judgments_per_item"],
                r["requests"],
            ]
        )
    return (
        f"### search: simulated chooser (no model), {d['leaves']} leaves, {d['items']} items\n\n"
        "Per-node error is the chance the simulated model's top pick is a wrong child. Identical items share judgments, so judgments per item is averaged over all input items. Fitting the beam is not implemented, so there is no plan column.\n\n"
        + table(["Per-node error", "Beam", "Leaf accuracy", "Judgments per item", "Requests"], rows)
    )


def main() -> None:
    parts = [
        "# Measured results",
        "Generated by `bench/report.py` from the files in `bench/results/`; rerun the scripts in `bench/` to refresh them. Every live row is jev-1.14.0 through TypeSafe's API with 8 requests in flight; cost is input tokens at $0.042 per million (output is free). Each row is one run, so differences between rows of a few hundredths are often within noise: where a confidence interval is given, read it. The `minimize` and `search` tables use simulated models, since no public benchmark fits. Wall time is comparable only inside one table. No other model has been benchmarked.",
        filter_section(),
        label_section(),
        rank_section(),
        group_section(),
        minimize_section(),
        search_section(),
    ]
    (HERE / "RESULTS.md").write_text("\n\n".join(parts) + "\n")
    print("wrote", HERE / "RESULTS.md")


if __name__ == "__main__":
    main()
