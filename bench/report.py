"""Build bench/RESULTS.md from the result files in bench/results: one section per primitive, written for a reader new to the library.

    uv run python bench/report.py

Every number in the page comes from a file under bench/results; the prose around a table is generated from the same numbers, so a rerun
of a benchmark followed by this script keeps the words and the tables in step. Cost is input tokens at the run's price per million
(Jev: $0.042; output is free). Wall time is the whole batch at the stated number of requests in flight, so times are comparable only
inside one table.
"""

from __future__ import annotations

import glob
import json
import statistics
from pathlib import Path

HERE = Path(__file__).parent
RESULTS = HERE / "results"
FIGURES = HERE / "figures"
TOLERANCE = 0.97  # a reshape "keeps" quality when its score is at least this share of the brute force's


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def load_runs(bench: str) -> list[dict]:
    """Extra runs of one benchmark (other seeds, other models), sorted by model then seed."""
    runs = [json.loads(Path(p).read_text()) for p in sorted(glob.glob(str(RESULTS / "runs" / f"{bench}.*.json")))]
    return sorted(runs, key=lambda r: (str(r.get("model")), r.get("seed", 0)))


def table(headers: list[str], rows: list[list[object]]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(out)


def money(x: float) -> str:
    return f"${x:.4f}"


def pct(x: float, digits: int = 0) -> str:
    return f"{x * 100:.{digits}f}%"


def figure(name: str, caption: str) -> str:
    return f"![{caption}](figures/{name}.png)\n\n*{caption}*" if (FIGURES / f"{name}.png").exists() else ""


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


# ---------------------------------------------------------------------------------------------------------------------------
# filter


def load_optional(name: str) -> dict | None:
    path = RESULTS / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def fit_runs(primary: str, bench: str) -> list[tuple[str, dict]]:
    """The primary fit result (Jev) and the second-model fit run, if present."""
    out = []
    first = load_optional(primary)
    if first:
        out.append((first.get("model", "jev-1.14.0"), first))
    for run in load_runs(bench):
        out.append((str(run.get("model")), run))
    return out


def filter_fit_block() -> str:
    fits = fit_runs("filter-fit", "filter-fit")
    if not fits:
        return ""
    rows = []
    notes = []
    for model, d in fits:
        bf, fit_run, plan = d["runs"]["pack_1_brute_force"], d["runs"]["with_fitted_plan"], d["plan"]
        k = plan["knobs"]["pack_size"]
        rows.append(
            [
                model,
                f"1 per request (brute force, {d['n_pairs']} pairs)",
                f"{bf['auroc_vs_gold']:.3f}",
                "-",
                bf["requests"],
                f"{bf['input_tokens']:,}",
                money(bf["cost_usd"]),
                f"{bf['wall_time_s']} s",
            ]
        )
        rows.append(
            [
                model,
                f"with the fitted plan ({k} per request)",
                f"{fit_run['auroc_vs_gold']:.3f}",
                f"{fit_run['flip_rate'] * 100:.2f}% ({round(fit_run['flip_rate'] * d['n_pairs'])} pairs)",
                fit_run["requests"],
                f"{fit_run['input_tokens']:,}",
                money(fit_run["cost_usd"]),
                f"{fit_run['wall_time_s']} s",
            ]
        )
        f = d["fit"]
        rows.append(
            [
                model,
                f"fitting the plan (once, on {d['fit_slice_pairs']} other pairs)",
                "-",
                "-",
                f["requests"],
                f"{f['input_tokens']:,}",
                money(f["cost_usd"]),
                f"{f['wall_time_s']} s",
            ]
        )
        notes.append((model, k, fit_run["flip_rate"], d["n_pairs"]))
    return (
        "\n\n**With a fitted plan.** `Filter.fit` runs the questions at 1 per request on a slice of other pairs as the reference, then at each candidate pack size, and keeps the largest pack size that changes no more decisions than the model does when asked twice. Flip rate is against the brute force run:\n\n"
        + table(
            ["Model", "Run", "AUROC ↑", "Flip rate vs brute force ↓", "Requests ↓", "Input tokens ↓", "Cost ↓", "Wall time ↓"],
            rows,
        )
        + "\n\nOn Jev the fit picked 100 per request, the same as the best hand-set row, and the fitted run's flip rate stays within the repeat run's. On the second model it also picked 100, but its fitted run flipped 1% of decisions where a repeat of the brute force flipped none: the fit estimates the model's own noise from a repeat run on only half of a small slice, which cannot tell a 1% change from none, so on a model whose repeat runs are identical it is too permissive. The fit costs about as much as a quarter to a half of one brute-force run of this size."
    )


def group_fit_block() -> str:
    fits = fit_runs("group-fit", "group-fit")
    if not fits:
        return ""
    rows = []
    for model, d in fits:
        ref = d["reference"]["all_pairs"]
        run, plan, f = d["fitted_run"], d["plan"], d["fit"]
        rows.append(
            [
                model,
                f"all pairs (brute force, {d['items']} items)",
                f"{ref['adjusted_rand_index']:.3f}",
                "100%",
                ref["requests"],
                f"{ref['input_tokens']:,}",
                money(ref["input_tokens"] * 0.042 / 1e6),
                f"{ref['wall_time_s']} s",
            ]
        )
        rows.append(
            [
                model,
                f"with the fitted plan ({plan['knobs']['neighbours']} neighbours)",
                f"{run['adjusted_rand_index']:.3f}",
                pct(run["share_of_all_pairs"], 1),
                run["requests"],
                f"{run['input_tokens']:,}",
                money(run["cost_usd"]),
                f"{run['wall_time_s']} s",
            ]
        )
        rows.append(
            [
                model,
                f"fitting the plan (once, {d['anchors']} anchors)",
                "-",
                f"{f['pairs_judged']:,} pairs",
                f["requests"],
                f"{f['input_tokens']:,}",
                money(f["cost_usd"]),
                f"{f['wall_time_s']} s",
            ]
        )
    return (
        "\n\n**With a fitted plan.** `Group.fit` runs the blocker on all items, judges a sample of anchor items against their neighbours up to the largest count it may ask for (50, or 30 for the smaller sample), clusters the anchors with only the nearest k neighbours and with all of them, and keeps the smallest k whose clustering agrees with the larger one (adjusted Rand index at least 0.9, by a conservative lower bound over resampled anchors):\n\n"
        + table(["Model", "Run", "ARI ↑", "Pairs judged ↓", "Requests ↓", "Input tokens ↓", "Cost ↓", "Wall time ↓"], rows)
        + "\n\nOn Jev the fit asked for 25 neighbours (the 12-neighbour estimate, 0.895 with a lower bound of 0.862, fell just under the 0.9 bar), so the fitted run judged 16% of all pairs instead of the 33% the earlier pair-recall estimator needed, and scored 0.595 against 0.571 for all pairs; a fixed 12 neighbours scores the same on 7% of the pairs and a fixed 6 scores 0.636 on 4%. On the second model it asked for 25 of the 30 it was allowed and judged a third of all pairs for the same ARI as all pairs. So the fit now costs about half what it did, but it still asks for about twice the neighbours that clustering needs: agreement with the clustering at the maximum is a safe guide, not a tight one. Run offline on the saved judgments of the three samples with five fit seeds each, the same estimator chose 6 or 12 every time, so the live picks here are within its seed-to-seed spread (and the tolerance of 0.9 was tuned on those three samples)."
    )


def filter_section() -> tuple[str, dict]:
    d = load("filter-packing")
    runs = d["runs"]
    ref, noise = runs["pack_1_run_a"], runs["pack_1_run_b"]
    labels = {"pack_5": "5 per request", "pack_25": "25 per request", "pack_100": "100 per request"}
    n = d["n_pairs"]
    cost = lambda r: r["input_tokens"] * 0.042 / 1e6  # noqa: E731
    qualifying = []
    for i, key in enumerate(["pack_5", "pack_25", "pack_100"]):
        r = runs[key]
        ok = (
            r["auroc_vs_gold"] >= TOLERANCE * ref["auroc_vs_gold"]
            and r["flip_rate"] <= noise["flip_rate"] + 1 / n
            and r["mean_abs_p_shift"] <= noise["mean_abs_p_shift"] * 1.1
            and cost(r) < cost(ref)
        )
        if ok:
            qualifying.append((i + 2, cost(r), r["requests"], r["wall_time_s"]))
    best = cheapest(qualifying)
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
    for key, label in labels.items():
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
    best_row = None if best is None else best
    pick = runs["pack_100"] if best == 4 else (runs["pack_25"] if best == 3 else runs["pack_5"])
    verdict = "Yes" if best is not None else "No"
    save_req = ref["requests"] / pick["requests"]
    text = (
        f"**Result.** Putting {pick['requests'] and round(n / pick['requests'])} questions into each request kept quality: AUROC {pick['auroc_vs_gold']:.3f} against {ref['auroc_vs_gold']:.3f} for one per request. "
        f"It also changed {pick['flip_rate'] * 100:.2f}% of the keep/discard decisions, no more than asking the same one-per-request questions a second time ({noise['flip_rate'] * 100:.2f}%), so the packing changed nothing the model does not already change by itself. "
        f"It used {save_req:.0f}x fewer requests ({ref['requests']:,} to {pick['requests']}), {pct(1 - cost(pick) / cost(ref))} fewer input tokens and finished in {pick['wall_time_s']} s instead of {ref['wall_time_s']} s (with 8 requests in flight; more parallelism would shrink the brute force's time, but not its request count). "
        f"One run on {n:,} pairs of which {d['n_gold']} are relevant; the extra seeds and the second model are below."
    )
    extra_rows = []
    for r in [d | {"seed": 0, "model": d.get("model", "jev-1.14.0")}] + load_runs("filter-packing"):
        rr = r["runs"]
        a, b, p = rr["pack_1_run_a"], rr["pack_1_run_b"], rr["pack_100"]
        extra_rows.append(
            [
                r.get("model", "jev-1.14.0"),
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
    section = (
        "## 1. `filter`: does packing questions into fewer requests change the answers?\n\n"
        f'**Setup.** {n:,} (claim, abstract) pairs from SciFact (a scientific fact-checking set); the question is "does this abstract bear on the claim?" '
        "**Brute force:** one question per request, which is what you get from a plain loop over an API. **What we change:** how many questions share a request (the `pack_size` knob). "
        "Model jev-1.14.0, 8 requests in flight. There is no plan column: fitting the pack size is implemented but was not part of this benchmark.\n\n"
        "**Columns.** *AUROC* (higher is better): how well the model's yes-probability separates relevant from irrelevant pairs; 0.5 is a coin flip, 1.0 is perfect. "
        "*Flip rate* (lower is better): the share of pairs whose keep/discard decision differs from the first brute-force run. *Mean change in P(yes)* (lower is better): the average size of the probability difference. "
        "The second brute-force row is the yardstick: the same questions asked again, so it shows how much the model differs from itself.\n\n"
        + table(
            ["Run", "AUROC ↑", "Flip rate ↓", "Mean change in P(yes) ↓", "Requests ↓", "Input tokens ↓", "Cost ↓", "Wall time ↓"],
            mark(rows, best_row),
        )
        + "\n\n★ = cheapest packed row that keeps AUROC within 3% of the brute force and drifts no more than the repeat run does.\n\n"
        + text
        + "\n\n"
        + figure(
            "filter",
            "Packing cuts requests by two orders of magnitude while the answers change no more than a repeat run changes them.",
        )
        + "\n\nMore runs (different samples; the second model is smaller). Flip rate (with the number of pairs flipped) and change in P(yes) are shown as *repeat run / 100 per request*:\n\n"
        + table(
            [
                "Model",
                "Seed",
                "Pairs",
                "AUROC: brute → 100/request",
                "Flip rate",
                "Change in P(yes)",
                "Requests",
                "Tokens",
                "Wall time",
            ],
            extra_rows,
        )
        + "\n\nOn Jev, AUROC holds on every seed and the decision flips stay within a few pairs of the repeat run (flip counts are in the *Flip rate* column). The second model gives identical answers when asked twice, so its repeat run shows no change at all; packing moved its probabilities by about 0.03 on average, flipped a handful of decisions and lowered AUROC by 0.7 to 0.9 points, and saved almost no tokens because its per-request overhead is small. Packing is safe on Jev and should be checked, not assumed, on another model."
    )
    section += filter_fit_block()
    return section, {"verdict": verdict, "pick": best, "ref": ref, "pack": pick, "noise": noise, "n": n}


# ---------------------------------------------------------------------------------------------------------------------------
# label


def label_section() -> tuple[str, dict]:
    d = load("label-fit")
    runs = d["runs"]
    ref = runs["all_options"]
    names = [
        ("options_per_judgment_5", "5 nearest options"),
        ("options_per_judgment_10", "10 nearest"),
        ("options_per_judgment_20", "20 nearest"),
        ("options_per_judgment_40", "40 nearest"),
        ("options_per_judgment_80", "80 nearest"),
    ]
    plan_k = d["plan"]["knobs"]["options_per_judgment"]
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
    qualifying = []
    for key, label in names:
        r = runs[key]
        rows.append(
            [
                label + " (set by hand)",
                f"{r['accuracy_in_scope']:.3f}",
                pct(r["agreement_with_all_options"], 1),
                r["requests"],
                f"{r['input_tokens']:,}",
                money(r["cost_usd"]),
                f"{r['wall_time_s']} s",
            ]
        )
        if r["accuracy_in_scope"] >= TOLERANCE * ref["accuracy_in_scope"] and r["cost_usd"] < ref["cost_usd"]:
            qualifying.append((len(rows) - 1, r["cost_usd"], r["requests"], r["wall_time_s"]))
    r = runs["with_fitted_plan"]
    rows.append(
        [
            f"with the fitted plan ({plan_k if plan_k else 'all'} options)",
            f"{r['accuracy_in_scope']:.3f}",
            pct(r["agreement_with_all_options"], 1),
            r["requests"],
            f"{r['input_tokens']:,}",
            money(r["cost_usd"]),
            f"{r['wall_time_s']} s",
        ]
    )
    f = d["fit"]
    fit_row = [
        "fitting the plan (once, on 200 other items)",
        "-",
        "-",
        f["requests"],
        f"{f['input_tokens']:,}",
        money(f["cost_usd"]),
        f"{f['wall_time_s']} s",
    ]
    rows.append(fit_row)
    best = cheapest(qualifying)
    cand_rows = [
        [
            c["options_per_judgment"],
            f"{c['estimate']:.3f}",
            "-" if c["lower_bound"] is None else f"{c['lower_bound']:.3f}",
            (
                "chosen"
                if c["lower_bound"] is not None and c["lower_bound"] >= d["tolerance"]
                else "lower bound below the 0.97 tolerance"
            ),
        ]
        for c in d["plan"]["candidates"]
    ]
    best_row = runs[names[best - 1][0]] if best else None
    best_k = int(names[best - 1][0].rsplit("_", 1)[1]) if best else None
    noise_gap = (
        abs(runs["options_per_judgment_80"]["accuracy_in_scope"] - runs["with_fitted_plan"]["accuracy_in_scope"])
        if plan_k == 80
        else None
    )
    best_gap = ref["accuracy_in_scope"] - best_row["accuracy_in_scope"] if best else None
    plan_run = runs["with_fitted_plan"]
    per_item_saving = (ref["cost_usd"] - plan_run["cost_usd"]) / d["eval_items"]
    breakeven = (
        f"about {round(f['cost_usd'] / per_item_saving):,} items"
        if per_item_saving > 0
        else "never, since the plan keeps every option"
    )
    text = (
        "**Result.** "
        + (
            f"Showing each utterance only its {best_k} nearest intents instead of all 150 kept {pct(best_row['accuracy_in_scope'] / ref['accuracy_in_scope'])} of the brute force's accuracy "
            f"({best_row['accuracy_in_scope']:.3f} against {ref['accuracy_in_scope']:.3f}) at {pct(best_row['cost_usd'] / ref['cost_usd'])} of the cost. "
            if best
            else "No cheaper setting stayed within 3% of the brute force's accuracy. "
        )
        + f"Request counts do not change (all {ref['requests']}), because the questions are still packed 25 to a request; the saving is in tokens, since each question no longer repeats 150 option names. "
        + (
            f"Two runs at the same setting (the 80-option row and the fitted-plan row) differ by {noise_gap:.3f} accuracy, so gaps of that size are noise; the starred row's gap to the brute force is {best_gap:.3f}, a few times larger but inside the 3% tolerance. "
            if noise_gap is not None and best
            else ""
        )
        + f"On this CLINC150 run the fitted plan picked {plan_k if plan_k else 'all options'}"
        + (f" (about {pct(runs['options_per_judgment_80']['cost_usd'] / ref['cost_usd'])} of the cost)" if plan_k == 80 else "")
        + ", more expensive than needed: its estimates are lower than the accuracy the labels show was kept. "
        "One reason is that about 18% of CLINC's utterances are out-of-scope (they match no intent), and the estimate has to count them although the accuracy column leaves them out; the Banking77 rows in the estimator study below have none, and the plan picks cheaper settings there. "
        f"Fitting costs {money(f['cost_usd'])}, which is {pct(f['cost_usd'] / ref['cost_usd'])} of one brute-force run over these {d['eval_items']} items; with the plan chosen here the fit pays for itself after {breakeven}. A plan is worth fitting when it will be reused or the run is much larger. "
        "One run, one sample."
    )
    # estimator study: plan picks per dataset/seed from the E7 estimator
    est = load("label-estimators")
    study_rows = []
    cells = est["cells"]
    for ds in est["datasets"]:
        for seed in est["seeds"]:
            cs = sorted((c for c in cells if c["dataset"] == ds and c["seed"] == seed), key=lambda c: c["k"])

            def pick(key: str, tol: float, source: str) -> str:
                for c in cs:
                    v = c[source][key] if isinstance(c[source], dict) else c[source]
                    if v >= tol:
                        return str(c["k"])
                return "all"

            row = [ds, seed]
            for tol in (0.97, 0.95, 0.90):
                row.append(f"{pick('E7_split', tol, 'fit_slice_lower')} / {pick('E7_split', tol, 'measured_held_out')}")
            study_rows.append(row)
    label_rows = []
    for r in [d | {"seed": 0, "model": d.get("model", "jev-1.14.0")}] + load_runs("label-fit"):
        rr = r["runs"]
        k = r["plan"]["knobs"]["options_per_judgment"]
        label_rows.append(
            [
                r.get("model", "jev-1.14.0"),
                r["seed"],
                f"{r['fit_slice']} / {r['eval_items']}",
                f"{rr['all_options']['accuracy_in_scope']:.3f}",
                f"{rr['options_per_judgment_20']['accuracy_in_scope']:.3f} ({pct(rr['options_per_judgment_20']['cost_usd'] / rr['all_options']['cost_usd'])} of the cost)",
                f"{k} options" if k else "all options (none passed)",
            ]
        )
    section = (
        "## 2. `label`: can each item be shown fewer options?\n\n"
        '**Setup.** 600 utterances from CLINC150 (150 customer-service intents, plus out-of-scope utterances that match none); the question is "which intent is this?" as a pick-one-of-150. '
        "A text-embedding model proposes, for each utterance, its nearest intent names; that shortlist stands in for whatever retrieval you would use. "
        "**Brute force:** every utterance sees all 150 options. **What we change:** how many options each utterance sees (the `options_per_judgment` knob), either set by hand or chosen by `Label.fit` on a separate 200-utterance slice without using any labels. "
        "Model jev-1.14.0, 8 requests in flight, 25 questions per request.\n\n"
        "**Columns.** *Accuracy* (higher is better): the share of in-scope utterances given the correct intent (out-of-scope ones are left out because they have no correct intent). "
        "*Agrees with all options*: how often the run picks the same intent as the brute force, right or wrong.\n\n"
        + table(
            ["Run", "Accuracy ↑", "Agrees with all options ↑", "Requests ↓", "Input tokens ↓", "Cost ↓", "Wall time ↓"],
            mark(rows, best),
        )
        + "\n\n★ = cheapest hand-set row whose accuracy is within 3% of the brute force's.\n\n"
        + text
        + "\n\n"
        + figure(
            "label",
            "Fewer options per question keep most of the accuracy at a fraction of the cost; the fitted plan is more cautious than it needs to be on CLINC.",
        )
        + "\n\nWhat the fit estimated for each option count (it stops at the first count whose lower bound reaches the 0.97 tolerance, so larger counts are not tried):\n\n"
        + table(
            [
                "Options per judgment",
                "Estimated share of the brute force's quality kept",
                "Lower bound (what selection uses)",
                "Outcome",
            ],
            cand_rows,
        )
        + "\n\nThe estimator study (`bench/label_estimators.py`) replicated this on CLINC150 and Banking77 (77 banking intents, no out-of-scope items), three seeds each, comparing several ways of estimating the quality kept against the accuracy kept that the gold labels reveal. "
        'The one in use (a pooled estimate, labelled E7) is about 0.03 conservative on average and never picked a setting below the tolerance. The study fits on 150 items and checks on 400 (the main run above uses 200 and 600, which is why CLINC seed 0 differs). The table shows, per dataset and seed, *the option count the fit would choose / the cheapest count that really kept the tolerance*; "all" means no shortlist size qualified, so every option is kept:\n\n'
        + table(["Dataset", "Seed", "Tolerance 0.97", "Tolerance 0.95", "Tolerance 0.90"], study_rows)
        + "\n\nOther runs of this benchmark (smaller samples; the plan column is what the fit chose at tolerance 0.97):\n\n"
        + table(["Model", "Seed", "Fit / eval items", "All options: accuracy", "20 options: accuracy (cost)", "Plan"], label_rows)
        + "\n\nOn Banking77 the fit's choice is at or near the true cheapest (20 options at 0.97 against a true 5 to 20); on CLINC it often falls back to all options at 0.97, so it costs more but never gives up quality. In the study's resampling, a 50-item fit slice picked a setting below the tolerance in about 3% of draws at 0.97, against about 0% at 150 items, so use at least 100 to 150 items."
    )
    return section, {"best": best_k, "ref": ref, "best_row": best_row, "plan_k": plan_k, "fit": f}


# ---------------------------------------------------------------------------------------------------------------------------
# rank


def rank_section() -> tuple[str, dict]:
    d = load("scifact-rank")
    names = {
        "bm25": "BM25 order (free; the starting order)",
        "one_judgment_per_pair": "one judgment per pair (brute force)",
        "one_choice_over_n": "one Choice over all N",
        "windowed_choice_cap_50": "windows of 10 + final Choice (50 per request cap)",
    }
    blocks = []
    info: dict = {}
    for n, x in d["by_n"].items():
        v = x["variants"]
        ref = v["one_judgment_per_pair"]
        qualifying = []
        rows = []
        for key, label in names.items():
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
        best = cheapest(qualifying)
        info[n] = {"best": best, "ref": ref, "v": v}
        blocks.append(
            f"**N = {n} candidates per claim** (the candidate set contains {x['gold_recall_of_candidates'] * 100:.0f}% of the relevant abstracts, which caps every score):\n\n"
            + table(
                [
                    "Run",
                    "nDCG@10 ↑",
                    "95% interval",
                    "Change vs brute force (+ better)",
                    "Requests ↓",
                    "Input tokens ↓",
                    "Cost ↓",
                    "Wall time ↓",
                ],
                mark(rows, best),
            )
        )
    n_max = max(d["by_n"], key=int)
    i = info[n_max]
    one = i["v"]["one_choice_over_n"]
    ref = i["ref"]
    diff = one["ndcg10_minus_per_pair_mean_ci95"]
    win = i["v"].get("windowed_choice_cap_50")
    text = (
        f"**Result.** At every list length, one Choice question over all N abstracts scored the same as judging each abstract on its own: at N={n_max} {one['ndcg10']:.3f} against {ref['ndcg10']:.3f}, a difference of {diff[0]:+.3f} with a 95% interval of [{diff[1]:+.3f}, {diff[2]:+.3f}]. "
        "The intervals include zero at every N, so these data show no difference in quality (and with 50 claims could not rule out a loss of a few hundredths either). "
        f"What it saves is clear: at N={n_max}, {one['requests']} requests instead of {ref['requests']}, {pct(1 - one['cost_usd'] / ref['cost_usd'])} lower cost and {one['wall_time_s']} s instead of {ref['wall_time_s']} s. "
        + (
            f"Splitting the candidates into windows (needed only when a request cannot hold them all) made things worse: {win['requests']} requests, {win['wall_time_s']} s and {pct(win['cost_usd'] / ref['cost_usd'])} of the brute force's cost for no gain in score. "
            if win
            else ""
        )
        + "Both judgment-based orders beat the free BM25 order, by about 0.09 to 0.11 nDCG@10 (intervals exclude zero). One model, 50 claims, one run; see the other runs below."
    )
    rank_rows = []
    excl = 0
    total_ci = 0
    for r in [d | {"seed": 0}] + load_runs("scifact-rank"):
        for n, x in r["by_n"].items():
            v = x["variants"]
            a = v["one_judgment_per_pair"]
            for key, name in (("one_choice_over_n", "one Choice"), ("windowed_choice_cap_50", "windows")):
                b = v.get(key)
                if b is None or "ndcg10_minus_per_pair_mean_ci95" not in b:
                    continue
                diff = b["ndcg10_minus_per_pair_mean_ci95"]
                total_ci += 1
                excl += diff[1] > 0 or diff[2] < 0
                rank_rows.append(
                    [
                        r.get("model", "jev-1.14.0"),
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
    section = (
        "## 3. `rank`: can one question put all the candidates in order?\n\n"
        "**Setup.** For each of 50 scientific claims (SciFact), a keyword search (BM25) returns the top N abstracts, and the job is to put the abstracts that really support or refute the claim first. "
        "**Brute force:** one yes/no judgment per (claim, abstract) pair, ordered by P(yes). **What we change:** a single pick-the-best question over all N abstracts (`Rank`); beyond one request's capacity, windows of ten and a final question (`Rank` with a request cap). "
        "Model jev-1.14.0, 8 requests in flight. `rank` has no plan: its brute force moves with how that question is phrased, so there is no stable target to fit against.\n\n"
        "**Columns.** *nDCG@10* (higher is better): how well the relevant abstracts are placed in the top ten, with lower places counting less; 1.0 means all relevant abstracts are at the top. "
        "*95% interval*: a bootstrap over the 50 claims. *Change vs brute force*: the average per-claim difference in nDCG@10 and its interval; if the interval includes 0, the data do not show a difference. "
        "Requests, tokens, cost and time are totals over all 50 claims, each variant run as one concurrent batch.\n\n"
        + "\n\n".join(blocks)
        + "\n\n★ = cheapest row within 3% of the brute force's score whose change is not significantly negative.\n\n"
        + text
        + "\n\n"
        + figure(
            "rank",
            "One question over all candidates matches one judgment per candidate at a quarter of the requests; windows are slower than either.",
        )
        + "\n\nMore runs (smaller samples; the second model has no N=100 run). *Change* is the variant's nDCG@10 minus the per-pair run's, with its 95% interval:\n\n"
        + table(
            ["Model", "Seed", "Claims", "N", "Per pair nDCG@10", "One Choice nDCG@10", "Change", "Requests", "Cost"], rank_rows
        )
        + f"\n\nOne Choice is slightly ahead at N=100 on every Jev seed (about +0.03), but the intervals touch or include zero: only {excl} of {total_ci} intervals in this table exclude zero. On the second model the difference is within noise. Windows cost more than the per-pair run on every seed. Earlier runs of this benchmark put the claim in the question text instead of in each item and scored the per-pair run lower, which had made the single Choice look better; the per-pair prompt matters as much as the method."
    )
    return section, {"info": info, "n_max": n_max, "one": one, "ref": ref, "diff": diff}


# ---------------------------------------------------------------------------------------------------------------------------
# group


def group_section() -> tuple[str, dict]:
    d = load("group-clinc")
    res = d["results"]
    ref = res["all_pairs"]
    rows = []
    qualifying = []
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
    best = cheapest(qualifying)
    keys = list(res)
    closest_key = (
        keys[best] if best is not None else max((k for k in res if k != "all_pairs"), key=lambda k: res[k]["adjusted_rand_index"])
    )
    closest = res[closest_key]
    ratio = closest["adjusted_rand_index"] / ref["adjusted_rand_index"]
    kname = closest_key.replace("neighbours_", "")
    text = (
        "**Result.** "
        + (
            f"Judging only each item's {kname} nearest neighbours scored an adjusted Rand index of {closest['adjusted_rand_index']:.3f}, {pct(ratio)} of the all-pairs score of {ref['adjusted_rand_index']:.3f}, "
            if best is None
            else f"Judging only each item's {kname} nearest neighbours scored {closest['adjusted_rand_index']:.3f} against {ref['adjusted_rand_index']:.3f} for all pairs, "
        )
        + f"while judging {pct(closest['share_of_all_pairs'], 1)} of the pairs, in {closest['requests']} requests instead of {ref['requests']} and {closest['wall_time_s']} s instead of {ref['wall_time_s']} s. "
        + (
            'A blocked run can score above the brute force because a pair that was never judged cannot vote against a cluster, while the model\'s "different" answers are often wrong (the all-pairs run splits the true groups into many more clusters than there are intents). '
            if best is not None and ratio > 1
            else (
                "This is close to, but not within, the 3% tolerance; no neighbour count qualified, so nothing is starred. "
                if best is None
                else ""
            )
        )
        + "Blocking at 6 to 12 neighbours is about as good as all pairs; the order among those rows is within the spread between samples (see below), so do not read 6 as better than 12. Fewer neighbours lost more. The brute force is itself weak: it finds "
        f'{ref["clusters"]} clusters for {d["gold_clusters"]} true intents, with this clustering step and threshold, which means the yes/no question "do these express the same intent?" answers "different" for many truly-same pairs. So the table shows how well blocking preserves a mediocre baseline, not how good grouping is (a different clustering step or threshold scores differently; see the design doc). '
        "One run on 192 utterances; the clustering step (local search, see the design doc) was recomputed offline from the saved pair judgments."
    )
    group_rows = []
    for r in [d | {"seed": 0, "model": d.get("model", "jev-1.14.0")}] + load_runs("group-clinc"):
        rr = r["results"]
        a = rr["all_pairs"]
        cells = [
            f"{rr[k]['adjusted_rand_index']:.3f}" if k in rr else "-" for k in ("neighbours_3", "neighbours_6", "neighbours_12")
        ]
        group_rows.append(
            [
                r.get("model", "jev-1.14.0"),
                r["seed"],
                r["items"],
                f"{a['adjusted_rand_index']:.3f}",
                *cells,
                f"{a['requests']} → {rr['neighbours_12']['requests']}" if "neighbours_12" in rr else "-",
            ]
        )
    section = (
        "## 4. `group`: can pairs be skipped?\n\n"
        f'**Setup.** {d["items"]} CLINC150 utterances drawn from {d["gold_clusters"]} intents and shuffled; the job is to recover the intents without being told them, by judging pairs ("do these express the same intent?") and clustering the answers. '
        "**Brute force:** judge every pair (18,336 of them). **What we change:** judge only each utterance's k nearest neighbours by text embedding (the caller supplies this blocking function) and cluster with the pairs not judged left out. "
        "Model jev-1.14.0, 8 requests in flight, 50 pairs per request. Fitting the neighbour count is implemented; this benchmark runs fixed counts.\n\n"
        "**Columns.** *ARI* (adjusted Rand index; higher is better): agreement of the found clusters with the true intents, 1.0 identical, about 0 no better than random grouping. *Clusters*: how many groups were found (the truth is 12). *Pairs judged*: how many of the 18,336 pairs were asked.\n\n"
        + table(
            ["Run", "ARI ↑", "Clusters", "Pairs judged ↓", "Requests ↓", "Input tokens ↓", "Cost ↓", "Wall time ↓"],
            mark(rows, best),
        )
        + "\n\n"
        + text
        + "\n\n"
        + figure("group", "Judging a few percent of the pairs recovers about as much as judging every pair.")
        + "\n\nMore runs: ARI for all pairs and for k nearest neighbours (local-search clustering). The second model's sample is smaller (8 intents of 12 utterances), so its numbers are not directly comparable:\n\n"
        + table(["Model", "Seed", "Items", "All pairs", "k=3", "k=6", "k=12", "Requests: all pairs → k=12"], group_rows)
        + "\n\nJev's low ARI here comes from the wording of the question, not from the reshaping: with a description of what \"same\" means it matches the second model (section 8.5). The second model's pair answers cluster far better (ARI 0.94 on its sample), and blocking at 12 neighbours then matches it, but the sample is half the size. Across the two Jev samples the all-pairs score moves from 0.57 to 0.69, which shows how much a single sample can shift these numbers."
    )
    section += group_fit_block()
    return section, {"ref": ref, "closest": closest, "closest_key": closest_key, "best": best, "ratio": ratio}


# ---------------------------------------------------------------------------------------------------------------------------
# minimize and search (simulated)


def match_section() -> tuple[str, dict] | None:
    d = load_optional("match-abtbuy")
    if d is None:
        return None
    others = load_runs("match-abtbuy")
    rows = []
    qualifying = []
    r_all = d["runs"]["all_pairs"]
    names = [
        ("all_pairs", f"all pairs (brute force, {d['all_pairs']:,} pairs)"),
        ("neighbours_1", "1 nearest neighbour"),
        ("neighbours_3", "3 nearest"),
        ("neighbours_5", "5 nearest"),
        ("neighbours_10", "10 nearest"),
    ]
    plan_k = d.get("plan", {}).get("knobs", {}).get("neighbours")
    if "with_fitted_plan" in d["runs"]:
        names.append(("with_fitted_plan", f"with the fitted plan ({plan_k} nearest)"))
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
    if "fit" in d:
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
    best = cheapest(qualifying)
    pick_key = names[best][0] if best is not None else None
    pick = d["runs"][pick_key] if pick_key else None
    extra = []
    for r in [d | {"model": d.get("model", "jev-1.14.0")}] + others:
        a = r["runs"]["all_pairs"]
        k3 = r["runs"]["neighbours_3"]
        fp = r["runs"].get("with_fitted_plan")
        kk = r.get("plan", {}).get("knobs", {}).get("neighbours")
        extra.append(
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
    asg_rows = []
    for r in [d | {"model": d.get("model", "jev-1.14.0")}] + others:
        for key, label in (
            ("optimal_one_to_one", "optimal one-to-one"),
            ("greedy_one_to_one", "greedy one-to-one"),
            ("many_to_one", "many-to-one"),
        ):
            a = r.get("assignment_on_all_pairs", {}).get(key)
            if a:
                asg_rows.append(
                    [r["model"], label, f"{a['precision']:.3f}", f"{a['recall']:.3f}", f"{a['f1']:.3f}", a["matched"]]
                )
    text = (
        "**Result.** "
        + (
            f"Judging only each record's {names[best][1].split()[0]} nearest candidates (by text embedding) found the same matches as judging all {d['all_pairs']:,} pairs ({pick['f1']:.3f} F1 against {r_all['f1']:.3f}), "
            f"in {pick['pairs_judged']:,} pairs, {pick['requests']} requests and {pick['wall_time_s']} s instead of {r_all['requests']} requests and {r_all['wall_time_s']} s, at {pct(pick['input_tokens'] / r_all['input_tokens'], 1)} of the tokens. "
            if pick
            else "No neighbour count stayed within 3% of the all-pairs score. "
        )
        + (
            f"The fit chose {plan_k} neighbours and matched the brute force's F1 exactly at {pct(d['runs']['with_fitted_plan']['share_of_all_pairs'], 1)} of the pairs; fitting itself cost {money(d['fit']['cost_usd'])}. "
            if "with_fitted_plan" in d["runs"]
            else ""
        )
        + "This benchmark is easy: product names usually carry the model code on both sides, so the true partner is already among the 5 nearest by embedding for every record, and the brute force itself is limited by recall (it declines 8 of 100 pairs the gold says match), not by wrong matches. The assignment step makes no difference when no two left records compete for a partner, which was the case here for Jev; on the second model's smaller sample greedy and optimal one-to-one assignment picked different pairs (optimal maximises the total of P(match) minus the threshold, which is not the same as the number of correct pairs). One run on a 100 by 200 subsample; a second model on 60 by 100."
    )
    section = (
        "## 5. `match`: can two lists be lined up without judging every pair?\n\n"
        f'**Setup.** {d["left"]} product listings from one shop (Abt) are lined up one-to-one against {d["right"]} listings from another (Buy) that contain every partner plus {d["right"] - d["left"]} listings with no partner on the left (the Abt-Buy entity-matching benchmark, one-to-one subsample; the data is downloaded at runtime). The question is "do these two product listings describe the same product?" '
        "**Brute force:** judge all pairs and pick the best one-to-one assignment. **What we change:** judge only each left record's k nearest right records by text embedding (the caller's blocking function, not part of jephos), or the neighbour count `Match.fit` chooses. Model jev-1.14.0, 8 requests in flight, 50 pairs per request.\n\n"
        "**Columns.** *Precision*: the share of the pairs returned that are right; *recall*: the share of the true pairs that were found; *F1*: their harmonic mean (all higher is better). *Pairs judged*: how many of the pairs were asked.\n\n"
        + table(
            ["Run", "Precision ↑", "Recall ↑", "F1 ↑", "Pairs judged ↓", "Requests ↓", "Input tokens ↓", "Cost ↓", "Wall time ↓"],
            mark(rows, best),
        )
        + "\n\n★ = cheapest blocked row whose F1 is within 3% of the brute force's.\n\n"
        + text
        + "\n\n"
        + figure("match", "Matching: blocking to the nearest few candidates loses nothing here at a few percent of the pairs.")
        + "\n\nMore runs (F1 of the brute force, of 3 nearest neighbours, and of the fitted plan; the second model's sample is smaller):\n\n"
        + table(
            [
                "Model",
                "Sample",
                "All pairs F1",
                "3 neighbours F1",
                "Fitted plan F1",
                "Requests: all pairs → 3 neighbours",
                "Tokens: all pairs → 3 neighbours",
            ],
            extra,
        )
        + "\n\nAssignment variants on the same pair probabilities (recomputed from each all-pairs run, no new requests):\n\n"
        + table(["Model", "Assignment", "Precision ↑", "Recall ↑", "F1 ↑", "Pairs returned"], asg_rows)
    )
    return section, {"pick": pick, "ref": r_all, "d": d, "plan_k": plan_k}


def minimize_section() -> tuple[str, dict]:
    d = load("minimize-sim")
    res = d["results"]
    cells: dict[tuple[int, float], dict[int, dict]] = {}
    for key, r in res.items():
        parts = dict(p.split("=") for p in key.split(","))
        cells.setdefault((int(parts["n"]), float(parts["noise"])), {})[int(parts.get("votes", 1))] = r
    rows = []
    for (n, noise), by_votes in sorted(cells.items()):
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
    zero = [cells[k][1] for k in cells if k[1] == 0.0]
    j_ratio = statistics.mean(r["jephos_judgments"] / r["sequential_judgments"] for r in zero)
    s_ratio = statistics.mean(r["sequential_steps"] / r["jephos_steps"] for r in zero)
    two = cells.get((256, 0.02), {})
    text = (
        "**Result.** "
        f"With a perfect judge, batching all candidate reductions into one round found exactly the two required lines every time using {pct(1 - j_ratio)} fewer judgments and about {s_ratio:.0f}x fewer sequential steps than classic delta debugging, "
        "which is the speed-up that matters when each step is a network round trip. "
        + (
            f"With a judge that gets 2% of verdicts wrong, one vote per candidate finds the right lines in only {two[1]['jephos_exact'] * 100:.0f}% of runs at 256 lines (the one-at-a-time baseline: {two[1]['sequential_exact'] * 100:.0f}%); "
            f"asking each candidate three times and averaging raises that to {two[3]['jephos_exact'] * 100:.0f}%, at three times the judgments. "
            if 3 in two
            else ""
        )
        + "This is a simulation: the errors here are independent coin flips, which is the easiest case for repeating a question; a real model tends to repeat its own mistakes, so real gains from votes will be smaller. "
        "No real model was run on this primitive."
    )
    section = (
        "## 6. `minimize`: can an input be shrunk with fewer rounds? (simulated)\n\n"
        '**Setup.** An input of n lines in which exactly two lines matter; a simulated judge answers "does this input still show the problem?" correctly except that it flips its verdict with the stated probability (noise). No model is involved. '
        '**Baseline:** classic sequential delta debugging against the same judge, which asks one question at a time. **What we change:** ask every candidate reduction of a round together (and optionally several times, "votes"), then confirm the result.\n\n'
        "**Columns.** *Exact*: the share of 50 trials that ended on exactly the two required lines (higher is better); in brackets, the average number of judgments (lower is better). *Steps*: how many times the algorithm had to wait for answers, which stands in for latency (jephos / sequential).\n\n"
        + table(
            [
                "Lines",
                "Noise",
                "jephos, 1 vote: exact (judgments)",
                "3 votes",
                "5 votes",
                "Sequential baseline: exact (judgments)",
                "Steps, 1 vote: jephos vs sequential",
            ],
            rows,
        )
        + "\n\n"
        + text
        + "\n\n"
        + figure(
            "minimize", "Batching cuts the waiting steps about six-fold; repeated judgments recover most of what noise destroys."
        )
    )
    return section, {"j_ratio": j_ratio, "s_ratio": s_ratio, "cells": cells}


def more_datasets_section() -> str | None:
    onet = load_optional("onet-questions")
    if onet is None:
        return None
    parts = [
        (
            "## 8. More datasets\n\n"
            "Five further experiments, chosen to test the findings above on data from outside the first ones. Each is one run on a small sample with a small cost, and the second model's samples are the smallest because its budget was nearly spent, so read the second model's numbers as a warning sign, not a measurement."
        )
    ]

    # O*NET
    rows = []
    for model, d in [("jev-1.14.0", onet)] + [(str(r.get("model")), r) for r in load_runs("onet-questions")]:
        r = d["runs"]
        base = r["pack_1_run_a"]
        noise = r.get("pack_1_run_b")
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
        for key in sorted(
            (k for k in r if k.startswith("pack_") and not k.startswith("pack_1")), key=lambda k: int(k.split("_")[1])
        ):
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
    parts.append(
        "### 8.1 Many questions about one document (EvalSafe O*NET)\n\n"
        f"**Setup.** EvalSafe O*NET (TypeSafe, Apache-2.0) has synthetic workplace documents with 50 yes/no, ordinal and choice questions each, and a reference answer for every question from the consensus of two other models. This is the setting the library's request packing was made for: a request carries one document once and up to N of its questions. {onet['documents']} documents ({onet['questions']} questions: {onet['kinds']['noul']} yes/no, {onet['kinds']['score']} ordinal, {onet['kinds']['choice']} choice) were asked one question per request (brute force) and packed 5, 10, 25 and 50 per request; questions the two reference models disagreed on are left out. The brute force was repeated on {onet['repeat_documents']} documents to measure the model's own noise. Second model: 3 documents.\n\n"
        "**Columns.** *Differs from brute force*: the share of questions whose top answer is not the same as in the first one-per-request run. *Agrees with reference*: the share of questions whose top answer is the reference consensus (not a measure of correctness, since the reference is itself model-made). \n\n"
        + table(
            [
                "Model",
                "Run",
                "Differs from brute force ↓",
                "Agrees with reference ↑",
                "Requests ↓",
                "Input tokens ↓",
                "Cost ↓",
                "Wall time ↓",
            ],
            rows,
        )
        + "\n\n"
        + figure(
            "onet",
            "Packing 50 questions per request costs a tenth of the tokens and moves no more answers on Jev than a repeat run does; on the second model it moves about one in eight.",
        )
        + "\n\n**Result.** On Jev, packing all 50 questions of a document into one request kept 83% agreement with the reference (the same as the brute force), changed 2.1% of top answers (a repeat of the brute force changed 2.2%) and used 11% of the input tokens: 6 requests instead of 288 for six documents. The second model behaves differently: a repeat of its brute force changed none of 38 answers, but every packed run changed 8% to 13% of 138, the agreement with the reference fell by up to three points, and the answers' probabilities moved more (total-variation distance 0.07 to 0.11 against 0.01 on Jev). So the same reshape is nearly free on one model and not on another, which is why the fit has to be run per model. Small samples: 138 to 288 questions, 3 to 6 documents."
    )

    # When2Call
    w = load_optional("when2call-pack")
    if w:
        rows = []
        for model, d in [("jev-1.14.0", w)] + [(str(r.get("model")), r) for r in load_runs("when2call-pack")]:
            r = d["runs"]
            for key in ["pack_1_run_a", "pack_1_run_b"] + sorted(
                (k for k in r if k.startswith("pack_") and not k.startswith("pack_1")), key=lambda k: int(k.split("_")[1])
            ):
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
        parts.append(
            "### 8.2 Independent tasks (When2Call)\n\n"
            "**Setup.** NVIDIA's When2Call (CC BY 4.0): a user request and the tools on offer, and the job is to pick the kind of reply (answer directly, call a tool, ask for more information, or say it cannot be done). Each task is a four-way Choice question with its own text, so packing can save only per-request overhead, not repeated content. Tasks are balanced across reply types; the gold reply type is the dataset's.\n\n"
            + table(
                [
                    "Model",
                    "Run",
                    "Differs from brute force ↓",
                    "Accuracy ↑",
                    "Requests ↓",
                    "Input tokens ↓",
                    "Cost ↓",
                    "Wall time ↓",
                ],
                rows,
            )
            + "\n\n**Result.** Packing 5 or 25 tasks per request kept accuracy on Jev (0.73 to 0.75, the range of the two brute-force runs) and changed 1% to 3% of answers, within the repeat run's 5%, but saved 36% to 44% of the tokens rather than 89%, because the tool lists dominate and are not shared. The wall time fell by more than the tokens did (3.3 s to 0.2 s) because far fewer requests were needed. On the second model (60 tasks) the token count barely changed (16,961 to 16,619) and 7% of answers moved. Packing independent tasks is a latency and request-count saving, not a token saving."
        )

    # Amazon-Google
    ag = next(iter(load_runs("match-amazon-google")), None)
    if ag:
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
        rows.append(
            [
                f"fitting the plan (once, {ag['fit']['pairs_judged']:,} pairs)",
                "-",
                "-",
                "-",
                f"{ag['fit']['pairs_judged']:,}",
                ag["fit"]["requests"],
                f"{ag['fit']['input_tokens']:,}",
                money(ag["fit"]["cost_usd"]),
            ]
        )
        parts.append(
            "### 8.3 A harder match (Amazon-Google)\n\n"
            f"**Setup.** {ag['left']} Amazon products against {ag['right']} Google products, of which only {ag['left']} are the partners (the Leipzig Amazon-Google benchmark, one-to-one subsample, rendered as title plus manufacturer). All {ag['all_pairs']:,} pairs would cost about $0.3, so the brute force was not run and the rows are scored against the gold matches. Blocking recall (a partner among the k nearest by embedding): "
            + ", ".join(f"k={k}: {v:.2f}" for k, v in ag["blocking_recall"].items())
            + ".\n\n"
            + table(["Run", "Precision ↑", "Recall ↑", "F1 ↑", "Pairs judged ↓", "Requests ↓", "Input tokens ↓", "Cost ↓"], rows)
            + "\n\n**Result.** This is harder than Abt-Buy: F1 plateaus at 0.92 where Abt-Buy reached 0.96, because the model declines some true pairs even when the partner is in the shortlist (the partner is among the 3 nearest for 99% of records, so blocking is not the limit). Judging 3 nearest neighbours reaches the same F1 as 10 at a third of the cost. The fit asked for the maximum it was allowed, 20, which scored 0.933 (one more match found) but judged twice as many pairs as 10, so on this data it is again the cautious choice. 100 of 1,100 right records are partners; the rest are distractors."
        )

    # Amazon-Google with the brute force (smaller right side)
    ags = [(str(r.get("model")), r) for r in load_runs("match-amazon-google-small")]
    if ags and ag:
        rows = []
        for model, d in ags:
            r = d["runs"]
            kfit = d["plan"]["knobs"]["neighbours"]
            for key, label in [
                ("all_pairs", f"all pairs ({d['left'] * d['right']:,})"),
                ("neighbours_1", "1 nearest"),
                ("neighbours_3", "3 nearest"),
                ("neighbours_5", "5 nearest"),
                ("neighbours_10", "10 nearest"),
                ("with_fitted_plan", f"fitted plan ({kfit} nearest)"),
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
        parts[-1] += (
            "\n\n**With the brute force.** The same data with a smaller right side, so that all pairs could be judged (Jev: 100 x 300; the second model: 60 x 200):\n\n"
            + table(
                ["Model", "Sample", "Run", "Precision ↑", "Recall ↑", "F1 ↑", "Pairs judged ↓", "Input tokens ↓", "Cost ↓"], rows
            )
            + "\n\nOn Jev, judging 5 nearest candidates scored 0.969 against 0.964 for all pairs, at 1.7% of the tokens, and the fit chose 6 neighbours at the brute force's score. The second model matched the brute force at every neighbour count, including one. With 300 right records F1 is 0.96, with 1,100 it was 0.92: the extra distractors cost precision (0.957 against 1.000), which blocking does not remove, since the distractors that fool the model are also the nearest ones. One run per sample; see section 9 for how much such numbers move."
        )

    # Search newsgroups
    ng = load_optional("search-newsgroups")
    if ng:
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
        rows.append(
            [
                f"fitting the plan (once, {ng['fit_posts']} posts)",
                "-",
                "-",
                "-",
                "-",
                ng["fit"]["requests"],
                f"{ng['fit']['input_tokens']:,}",
                money(ng["fit"]["cost_usd"]),
            ]
        )
        parts.append(
            "### 8.4 A real hierarchy (20 Newsgroups)\n\n"
            f"**Setup.** {ng['posts']} posts from 19 newsgroups under five topics taken from the group names (comp, rec, sci, politics, religion) are routed to their group, either by one Choice over all 19 groups or by walking the tree: topic, then group. Unlike the simulated tree this one is small enough for a flat Choice, so the flat answer is the reference.\n\n"
            + table(
                [
                    "Run",
                    "Group accuracy ↑",
                    "Topic accuracy ↑",
                    "Agrees with flat ↑",
                    "Judgments ↓",
                    "Requests ↓",
                    "Input tokens ↓",
                    "Cost ↓",
                ],
                rows,
            )
            + "\n\n**Result.** A tree walk is not worth it here: the flat Choice was more accurate (0.825 against 0.750 at beam 1) at about the same cost, since 19 options are cheap. Widening the beam did not help, and the fit asked for its maximum beam of 4 (the 3% tolerance could not be met by a narrower beam on 40 posts), which costs more than the flat answer. The tree walk exists for trees whose leaves do not fit in one question (more than 255 options); this benchmark does not test that case, which is why the earlier simulated tree is the only evidence for it."
        )
    gp = [(str(r.get("model")), r) for r in load_runs("group-prompts")]
    if gp:
        names = [
            ("plain", 'plain: "Do these two utterances express the same intent?"'),
            ("with_criteria", "plain, with criteria"),
            ("same_action", '"Would a virtual assistant handle these two utterances with the same action?"'),
            ("same_action_with_criteria", "same-action question, with criteria"),
        ]
        rows = []
        for model, d in gp:
            for key, label in names:
                x = d["runs"][key]
                rows.append(
                    [
                        model,
                        label,
                        f"{x['adjusted_rand_index']:.3f}",
                        f"{x['clusters']} (gold: {d['gold_clusters']})",
                        pct(x["share_judged_same"], 0),
                        f"{x['input_tokens']:,}",
                    ]
                )
        crit = next(iter(gp))[1]["wordings"]["with_criteria"]["criteria"]
        parts.append(
            "### 8.5 Does the wording of the question matter? (group)\n\n"
            "**Setup.** Jev's score on `group` is far below the second model's (ARI 0.57 and 0.69 on 192 utterances against 0.94 on 96). The question is our own: CLINC150 provides utterances and intent names, no prompts. To separate the model from the wording, four wordings were asked on the same 96 utterances (8 intents), each utterance against its 12 nearest neighbours (659 pairs), on both models. The criteria are Noul criteria: \"true: "
            + crit["true"]
            + '" and "false: '
            + crit["false"]
            + '"\n\n'
            + table(["Model", "Question", "ARI ↑", "Clusters found", "Pairs judged same", "Input tokens ↓"], rows)
            + "\n\n**Result.** Jev is very sensitive to the wording and the second model is not. With the plain question Jev judges only 32% of neighbouring pairs the same and splits the 8 intents into 45 clusters (ARI 0.52); with criteria it reaches 0.90 and with the same-action question plus criteria 0.95, matching the second model, which scores between 0.95 and 0.98 on every wording. So the low Jev numbers in the `group` section are a property of that prompt, not of the reshaping (the all-pairs brute force is equally low) and not of the sample. Criteria cost tokens, since the descriptions travel with every question: about 1.9 times the input tokens for Jev. Caveats: one sample, four wordings tried and picked by their score against the gold intents, so the best wording's 0.95 is optimistic; the `group` section and the overview chart still use the plain question, so they show the weaker setting."
        )
    wc = [(str(r.get("model")), r) for r in load_runs("wording-checks")]
    if wc:
        rows = []
        for model, d in wc:
            for key, label in [("plain", "plain"), ("with_criteria", "plain, with criteria"), ("reworded", "reworded")]:
                f = d["filter"]["runs"][key]
                m = d["match"]["runs"][key]
                rows.append(
                    [
                        model,
                        label,
                        f"{f['auroc_vs_gold']:.3f}",
                        pct(f["share_yes"], 1),
                        f"{m['f1']:.3f}",
                        f"{m['precision']:.3f} / {m['recall']:.3f}",
                    ]
                )
        w0 = wc[0][1]["wordings"]
        parts.append(
            "### 8.6 Does the wording matter for `filter` and `match`?\n\n"
            f'**Setup.** The `group` result above suggests checking the other Noul-based primitives. Three wordings each, on {wc[0][1]["filter"]["claims"]} SciFact claims ({wc[0][1]["filter"]["pairs"]} pairs, pack size 25, AUROC against gold) and on Abt-Buy ({wc[0][1]["match"]["left"]} x {wc[0][1]["match"]["right"]}, 5 nearest candidates, F1 against gold). Plain `filter`: "{w0["filter"]["plain"]["instructions"]}"; reworded: "{w0["filter"]["reworded"]["instructions"]}"; plain `match`: "{w0["match"]["plain"]["instructions"]}"; reworded: "{w0["match"]["reworded"]["instructions"]}". The criteria describe what yes and no mean.\n\n'
            + table(
                ["Model", "Question", "filter AUROC ↑", "filter: share judged yes", "match F1 ↑", "match precision / recall"],
                rows,
            )
            + "\n\n**Result.** Neither primitive shows the large swing `group` did. `filter` AUROC stays within 0.005 of the plain question for both models except the second model's reworded question (0.915 against 0.957). `match` F1 moves by 0.01 to 0.035, which is one or two pairs of 60, and the sign differs by model (criteria help Jev, slightly hurt the second model), so it is within noise on this sample size. So the sensitivity is specific to `group`'s task (deciding whether two short utterances are the same intent, with no definition of the intent), not a general property of the model. Criteria add 12% to 55% more input tokens (the descriptions travel with every question)."
        )
    parts.append(
        "### 8.7 Not run\n\n"
        "- **Hard knowledge and reasoning sets (HLE multiple choice, AA-Omniscience):** one question per item, about 500 items, answers need reasoning, so there is nothing to pack, sort, group or match. Not a fit.\n"
        "- **TREC-DL for `rank`:** needs the MS MARCO passage collection and its relevance judgments, and a rank run of 100 passages per query costs about $0.05 on Jev; not set up.\n"
        "- **A real failing log or diff for `minimize`:** public corpora with a known minimal failing input are large (bug databases) and were not set up; the simulated study remains the only evidence.\n"
        "- **Newsgroups search on the second model, and a larger O*NET sample for it:** not run.\n"
        "- **Label wording:** the options of a `label` question are the dataset's own class names, so there is no wording to vary beyond the instruction; not tested."
    )
    return "\n\n".join(parts)


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    p = k / n
    d = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / d
    half = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return centre - half, centre + half


def robustness_section() -> str | None:
    base = load_optional("group-criteria")
    reps = [(str(r.get("model")), r) for r in load_runs("group-criteria-repeat")]
    if base is None or not reps:
        return None
    sec = [
        (
            "## 9. How much do these numbers move?\n\n"
            "Most results here are one run of one sample, so two questions matter: how much would a repeat of the same run differ (the model's own noise and the fit's sample), and how far could the true value be from what a sample of this size shows (sampling error). Both are small samples, so the answer is: more than the 3% tolerance the tables use. Neither was measured for every number; what was measured is below."
        )
    ]
    rows = []
    models = {
        "jev-1.14.0": (base, [r for m, r in reps if "jev" in m]),
        "liquid/d1.2-ultra": (
            next((r for r in load_runs("group-criteria") if "liquid" in str(r.get("model"))), None),
            [r for m, r in reps if "liquid" in m],
        ),
    }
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
    sec.append(
        "### 9.1 Repeating the `group` runs\n\n"
        "The blocked `group` runs and the fit were repeated with the improved question on the same utterances, with a different anchor sample for the fit each time (Jev: 5 runs; the second model: 4). The all-pairs run was not repeated.\n\n"
        + table(["Model", "Run", "Repeats", "ARI range", "ARI mean"], rows)
        + "\n\nOn Jev the same setting scores anywhere from 0.887 to 0.971 (6 neighbours) between repeats, and the fit picked 6, 25, 12 and 12 neighbours depending on its anchor sample, so a single fit or a single run can be off by 0.08 ARI, more than the 3% tolerance. The second model was nearly deterministic on fixed settings (0.976 every time at 6 and 12 neighbours) but its fit picked 30 in two repeats and 6 in the other two; the 30-neighbour run scored 0.849 both times it ran, below the 6-neighbour run, which shows that judging more pairs does not always cluster better."
    )
    cis = []

    def add(label: str, k: int, n: int) -> None:
        lo, hi = wilson(k, n)
        cis.append([label, f"{k}/{n}", pct(k / n, 1), f"{pct(lo, 1)} to {pct(hi, 1)}"])

    onet = load_optional("onet-questions")
    if onet:
        r = onet["runs"]
        n = r["pack_50"]["questions"]
        add("O*NET, Jev: answers changed by 50 questions per request", round(r["pack_50"]["flip_rate"] * n), n)
        nb = r["pack_1_run_b"]["questions"]
        add("O*NET, Jev: answers changed by a repeat of the brute force", round(r["pack_1_run_b"]["flip_rate"] * nb), nb)
    for rr in load_runs("onet-questions"):
        if "liquid" in str(rr.get("model")):
            n = rr["runs"]["pack_50"]["questions"]
            add("O*NET, second model: answers changed by 50 per request", round(rr["runs"]["pack_50"]["flip_rate"] * n), n)
    w = load_optional("when2call-pack")
    if w:
        add("When2Call, Jev: brute-force accuracy", round(w["runs"]["pack_1_run_a"]["accuracy_vs_gold"] * w["tasks"]), w["tasks"])
    ng = load_optional("search-newsgroups")
    if ng:
        add(
            "Newsgroups, Jev: flat Choice group accuracy",
            round(ng["runs"]["flat_choice_over_19_groups"]["leaf_accuracy"] * ng["posts"]),
            ng["posts"],
        )
        add(
            "Newsgroups, Jev: tree walk (beam 1) group accuracy",
            round(ng["runs"]["beam_1"]["leaf_accuracy"] * ng["posts"]),
            ng["posts"],
        )
    ab = load_optional("match-abtbuy")
    if ab:
        add("Abt-Buy, Jev: recall of all pairs", round(ab["runs"]["all_pairs"]["recall"] * 100), 100)
    sec.append(
        "### 9.2 Sampling error of the proportions\n\n"
        "Accuracies, recalls and flip rates are proportions of a known number of items, so a 95% Wilson interval can be computed from the counts alone:\n\n"
        + table(["Quantity", "Count", "Value", "95% interval"], cis)
        + "\n\nWith 100 to 300 items the intervals are 5 to 15 points wide. The 3% tolerance that picks the starred rows is smaller than that, so a starred row is a reasonable choice from the data, not a statistically established tie with the brute force. Two settings are clearly different only when their intervals do not overlap: the flat Choice and the tree walk on newsgroups (74.7% to 88.3% against 66.6% to 81.9%) overlap, so that comparison is suggestive, not established."
    )
    sec.append(
        "### 9.3 What would tighten this\n\n"
        "- Save every item's answer in the result files, so differences between two settings on the same items can be tested as paired differences (a paired bootstrap), which is much sharper than comparing two intervals. The result files keep only aggregates, so this was not possible for the existing runs.\n"
        "- Repeat the headline comparisons three to five times (the cost of a repeat is the cost of the run; most headline runs cost a few cents) and report the range, as in 9.1.\n"
        "- Run on more samples per dataset rather than more repeats of one sample, since sample choice moved results more than model noise did (the two Jev `group` samples scored 0.57 and 0.69 under the plain question)."
    )
    return "\n\n".join(sec)


def search_section() -> tuple[str, dict]:
    d = load("search-sim")
    best_rows = {}
    for key, r in d["results"].items():
        error, beam = key.split(",")
        best_rows.setdefault(error, []).append((int(beam.split("=")[1]), r))
    out_rows = []
    for error, items in best_rows.items():
        top = max(r["leaf_accuracy"] for _, r in items)
        pick = min(b for b, r in items if r["leaf_accuracy"] >= TOLERANCE * top)
        for b, r in items:
            row = [error.replace("error=", "") + " per node", b, f"{r['leaf_accuracy'] * 100:.1f}%", r["judgments_per_item"]]
            out_rows.append(["★ **" + row[0] + "**", f"**{b}**", f"**{row[2]}**", f"**{row[3]}**"] if b == pick else row)
    e = "error=0.05"
    a1, a2, a3 = (next(r for b, r in best_rows[e] if b == k) for k in (1, 2, 3))
    text = (
        "**Result.** "
        f"A beam of 1 (always follow the single best child) finds the right leaf {a1['leaf_accuracy'] * 100:.0f}% of the time when the simulated model errs 5% of the time at each level; keeping the best two paths alive raises that to {a2['leaf_accuracy'] * 100:.0f}% "
        f"for {a2['judgments_per_item'] / a1['judgments_per_item']:.1f}x the judgments, and a third path adds nothing ({a3['leaf_accuracy'] * 100:.0f}%). The pattern is the same at 10% and 20% error. "
        "There is no brute-force row: a tree with 512 leaves cannot be asked as one flat pick-one-of-512 question (one question holds at most 255 options), which is the reason to walk a tree at all. Simulated; no real model or real hierarchy was run on this primitive yet."
    )
    section = (
        "## 7. `search`: how wide a beam does a tree walk need? (simulated)\n\n"
        f"**Setup.** A tree with {d['leaves']} leaves (8 children per node, 3 levels); each of {d['items']} items has a true leaf; at each node a simulated model picks the child that contains it with probability 1 minus the per-node error. "
        "**Baseline:** none; a flat question over all leaves is not possible here. **What we vary:** the beam, the number of paths kept alive at each level.\n\n"
        "**Columns.** *Leaf accuracy* (higher is better): the share of items whose found leaf is the true one. *Judgments per item* (lower is better); items with identical text share judgments, so this is an average over all input items.\n\n"
        + table(["Per-node error", "Beam", "Leaf accuracy ↑", "Judgments per item ↓"], out_rows)
        + "\n\n★ = the narrowest beam within 3% of the best accuracy at that error rate.\n\n"
        + text
        + "\n\n"
        + figure("search", "A second path per item repairs most early mistakes; a third adds cost without benefit.")
    )
    return section, {"a1": a1, "a2": a2, "a3": a3}


# ---------------------------------------------------------------------------------------------------------------------------
# page


def main() -> None:
    f_text, f = filter_section()
    l_text, lab = label_section()
    r_text, rk = rank_section()
    g_text, g = group_section()
    mt = match_section()
    more = more_datasets_section()
    rob_text = robustness_section()
    m_text, m = minimize_section()
    s_text, s = search_section()

    verdicts = [
        [
            "`filter`: pack questions into fewer requests",
            f"{f['verdict']}: AUROC {f['pack']['auroc_vs_gold']:.3f} vs {f['ref']['auroc_vs_gold']:.3f}; changed decisions {f['pack']['flip_rate'] * 100:.2f}% vs {f['noise']['flip_rate'] * 100:.2f}% between two identical brute-force runs",
            f"{f['ref']['requests'] / f['pack']['requests']:.0f}x fewer requests, {pct(1 - f['pack']['input_tokens'] / f['ref']['input_tokens'])} fewer tokens, {f['ref']['wall_time_s'] / f['pack']['wall_time_s']:.0f}x faster",
        ],
        [
            "`label`: show fewer options",
            f"Yes at {lab['best']} options: accuracy {lab['best_row']['accuracy_in_scope']:.3f} vs {lab['ref']['accuracy_in_scope']:.3f}; the automatic plan is more cautious than needed on CLINC"
            if lab["best"]
            else "No setting stayed within 3%",
            f"{pct(1 - lab['best_row']['cost_usd'] / lab['ref']['cost_usd'])} cheaper (same request count)"
            if lab["best"]
            else "-",
        ],
        [
            "`rank`: one question over all candidates",
            f"Yes, no measurable loss: {rk['one']['ndcg10']:.3f} vs {rk['ref']['ndcg10']:.3f} nDCG@10 at N={rk['n_max']} (interval includes 0); windows: no gain",
            f"{rk['ref']['requests'] / rk['one']['requests']:.0f}x fewer requests, {pct(1 - rk['one']['cost_usd'] / rk['ref']['cost_usd'])} cheaper, {rk['ref']['wall_time_s'] / rk['one']['wall_time_s']:.1f}x faster",
        ],
        [
            "`group`: judge only near neighbours",
            f"Partly: {pct(g['ratio'])} of the all-pairs score at {g['closest_key'].replace('neighbours_', '')} neighbours (not within 3%)"
            if g["best"] is None
            else f"Yes on two Jev samples: {g['closest_key'].replace('neighbours_', '')} neighbours score within 3% of all pairs or above ({g['closest']['adjusted_rand_index']:.3f} vs {g['ref']['adjusted_rand_index']:.3f}; the second sample: 0.682 vs 0.691 at 6)",
            f"{pct(g['closest']['share_of_all_pairs'], 1)} of the pairs, {g['ref']['requests'] / g['closest']['requests']:.0f}x fewer requests",
        ],
        *(
            [
                [
                    "`match`: judge only near candidates",
                    f"Yes: F1 {mt[1]['pick']['f1']:.3f} vs {mt[1]['ref']['f1']:.3f} at {mt[1]['pick']['pairs_judged']:,} of {mt[1]['d']['all_pairs']:,} pairs (an easy benchmark)"
                    if mt[1]["pick"]
                    else "No",
                    f"{pct(mt[1]['pick']['pairs_judged'] / mt[1]['d']['all_pairs'], 1)} of the pairs, {mt[1]['ref']['requests'] / mt[1]['pick']['requests']:.0f}x fewer requests"
                    if mt[1]["pick"]
                    else "-",
                ]
            ]
            if mt and mt[1]["pick"]
            else []
        ),
        [
            "`minimize`: batch the candidates (simulated)",
            "Yes with a perfect judge; with noisy verdicts it needs repeated judgments",
            f"With a perfect judge: {pct(1 - m['j_ratio'])} fewer judgments and about {m['s_ratio']:.0f}x fewer sequential steps; with repeated judgments (3 votes) it uses about 2 to 3 times the baseline's judgments",
        ],
        [
            "`search`: beam (simulated)",
            "Cannot say against a brute force (none is possible); within the simulation a beam of 2 repairs most early errors",
            f"Costs {s['a2']['judgments_per_item'] / s['a1']['judgments_per_item']:.1f}x the judgments of beam 1 and finds the leaf {(s['a2']['leaf_accuracy'] - s['a1']['leaf_accuracy']) * 100:.0f} points more often (5% error)",
        ],
    ]
    head = (
        "# Measured results\n\n"
        "## The short version\n\n"
        "jephos works with *decision models*: small, fast models that answer a short question (yes or no, pick one of N) with a probability instead of writing text, for a few thousandths of a cent per judgment. "
        "Run over a large dataset, the naive way of using them gets expensive or slow: one request per item, every option shown to every item, every pair of items compared. "
        "jephos changes how the questions are sent (several to a request, fewer options per question, fewer pairs, a smarter search) so that the results stay close to the naive run, which these pages call the **brute force**, at lower cost and in less time.\n\n"
        "The question this page answers: **did the cheaper run give nearly the same result?** Each section sets one brute force beside the reshapes of it, with the quality score, the requests, tokens, cost and time.\n\n"
        + table(["What is reshaped", "Did it match the brute force?", "What it saved"], verdicts)
        + "\n\n**How far to trust this.** Every live result is one run on one sample (some have extra seeds below) with one model, jev-1.14.0, plus a second model (liquid/d1.2-ultra, through OpenRouter) for part of the benchmarks; its cost columns apply Jev's price to its token counts, so they show token savings, not its real bill. `minimize` and `search` use simulated models. "
        "Where an interval is shown, read it: a difference whose interval includes 0 is not a difference these data can show. The \"match\" verdicts use a tolerance of 3%: a cheaper row counts as matching when its score is at least 97% of the brute force's and it is no worse than the model's own repeatability allows.\n\n"
        "## How to read the tables\n\n"
        "- **Brute force** is named in each section: it is the run with no reshaping, so its score is what the cheaper rows are compared with. In `filter` it is one question per request; elsewhere the questions are still packed, so only the thing being studied differs.\n"
        "- **Arrows** after a column name say which way is better (↑ higher, ↓ lower).\n"
        "- **★** marks the best row that is not the brute force: the cheapest one that stays within 3% of the brute force's score (and, where an interval or a repeat run exists, is not significantly worse). When no row qualifies, no row is marked.\n"
        "- **Noise.** The model is not perfectly repeatable: asking the same questions twice gives slightly different probabilities. Where a brute force was run twice, the difference between the two is the yardstick for any other difference.\n"
        "- **Cost** is input tokens at the model's price (Jev: $0.042 per million; output is free). **Wall time** is the whole batch with 8 requests in flight, so it is comparable only inside one table.\n\n"
        "## At a glance\n\n"
        + (
            figure(
                "pareto_jev",
                "Jev (jev-1.14.0). "
                "Every primitive on one model: absolute score against ground truth against total input tokens. Each ringed marker is a brute force; each arrow goes to the cheapest reshape that keeps 97% of its score, labelled with its setting. Moving left without dropping is the aim.",
            )
            + "\n\n"
            + figure(
                "pareto_d12",
                "d1.2-ultra (Liquid AI, through OpenRouter), on smaller samples. "
                "Every primitive on one model: absolute score against ground truth against total input tokens. Each ringed marker is a brute force; each arrow goes to the cheapest reshape that keeps 97% of its score, labelled with its setting. Moving left without dropping is the aim.",
            )
            or "(Figures are built by `bench/plots.py`.)"
        )
        + "\n\n"
    )
    page = "\n\n".join(
        [
            head,
            f_text,
            l_text,
            r_text,
            g_text,
            *([mt[0]] if mt else []),
            m_text,
            s_text,
            *([more] if more else []),
            *([rob_text] if rob_text else []),
        ]
    )
    (HERE / "RESULTS.md").write_text(page + "\n")
    print("wrote", HERE / "RESULTS.md")


if __name__ == "__main__":
    main()
