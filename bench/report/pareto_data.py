"""The per-model benchmark groups behind the Pareto figures and the comparison-model table.

Each group is one primitive on one model: its brute force, reshapes, fitted plan, and the cheapest reshape within 3%.
"""

from __future__ import annotations

import contextlib
import json
import re
from collections.abc import Iterator

from paths import BENCH

RESULTS = BENCH / "results"  # never the smoke-run override: the report shows committed and full runs only
TOLERANCE = 0.97  # a reshape "keeps" quality when its score is at least this share of the brute force's


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def runs(bench: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((RESULTS / "runs").glob(f"{bench}.*.json"))]


JEV = "jev-1.14.0"
SECOND = "d1.2-ultra"
THIRD = "pplx-decider-v1.2"
FOURTH = "subq-snap-1.3"
# comparison model -> substring of the model field in its result files
MODEL_KEY = {SECOND: "liquid", THIRD: "perplexity", FOURTH: "subq"}
# the model (and sample) behind each figure's title note
MODEL_NOTE = {
    JEV: "jev-1.14.0",
    SECOND: "d1.2-ultra (Liquid AI, via OpenRouter), on smaller samples",
    THIRD: "pplx-decider-v1.2 (Perplexity, via OpenRouter), on smaller samples",
    FOURTH: "subq-snap-1.3 (SubQ, direct API), on smaller samples",
}
FIGURE_NAME = {JEV: "pareto_jev", SECOND: "pareto_d12", THIRD: "pareto_pplx", FOURTH: "pareto_subq"}
# the full model id, as result files record it and RESULTS.md headings show it
MODEL_ID = {JEV: "jev-1.14.0", SECOND: "liquid/d1.2-ultra", THIRD: "perplexity/pplx-decider-v1.2", FOURTH: "subq-snap-1.3"}
# SciFact rank: the number of candidates per query behind each model's brute force
RANK_N = {JEV: "100", SECOND: "50", THIRD: "50", FOURTH: "50"}


# series id -> (primitive, dataset, metric); a primitive with two datasets keeps one colour
SERIES = {
    "filter": ("filter", "SciFact", "AUROC"),
    "filter 2": ("filter", "O*NET", "agreement"),
    "label": ("label", "CLINC150", "accuracy"),
    "label 2": ("label", "When2Call", "accuracy"),
    "rank": ("rank", "SciFact", "nDCG@10"),
    "group": ("group", "CLINC150", "ARI"),
    "match": ("match", "Abt-Buy", "F1"),
    "match 2": ("match", "Amazon-Google", "F1"),
    "search": ("search", "20 Newsgroups", "accuracy"),
}


# the third model's small Amazon-Google run was written without "small" in its file name
ALIAS = {
    ("match-amazon-google-small", THIRD): "match-amazon-google",
    ("match-amazon-google-small", FOURTH): "match-amazon-google",
}


def slug(model_id: str) -> str:
    """The model part of a run file name."""
    return re.sub(r"[^a-z0-9.]+", "-", model_id.lower()).strip("-")


def found_models() -> list[str]:
    """Model ids in results/runs that neither Jev nor a known comparison model matches, in name order."""
    ids = {str(json.loads(p.read_text()).get("model")) for p in (RESULTS / "runs").glob("*.json")} - {"None"}
    known = [JEV, *MODEL_KEY.values()]
    return sorted(m for m in ids if not any(key in m for key in known))


@contextlib.contextmanager
def extra_models() -> Iterator[list[str]]:
    """Treat every model found in results/runs as a comparison model while inside, so run_groups covers it too."""
    added = found_models()
    for m in added:
        MODEL_KEY[m] = m
        rank = next((r for r in runs("scifact-rank") if r.get("model") == m), None)
        RANK_N[m] = max(rank["by_n"], key=int) if rank else "50"
    try:
        yield added
    finally:
        for m in added:
            MODEL_KEY.pop(m, None)
            RANK_N.pop(m, None)


def model_runs(bench: str, model: str) -> list[dict]:
    """The run files of a comparison model for one benchmark."""
    return [r for r in runs(bench) if MODEL_KEY[model] in str(r.get("model"))]


def is_other_model(run: dict) -> bool:
    return any(key in str(run.get("model")) for key in MODEL_KEY.values())


def model_run(bench: str, model: str, last: bool = False) -> dict | None:
    """A comparison model's run of a benchmark: the first file by name, or the last when `last`."""
    found = model_runs(ALIAS.get((bench, model), bench), model)
    return (found[-1] if last else found[0]) if found else None


def per_model(bench: str, jev: dict | None = None, last: bool = False) -> list[tuple[str, dict]]:
    """(model, result) for Jev's primary result and each comparison model that has a run of the benchmark."""
    pairs = [(JEV, jev)] if jev is not None else []
    pairs += [(m, r) for m in MODEL_KEY if (r := model_run(bench, m, last)) is not None]
    return pairs


def fit_result(name: str, model: str) -> dict | None:
    """The fit benchmark result for a model: the primary file for Jev, the matching run file for a comparison model."""
    if model == JEV:
        path = RESULTS / f"{name}.json"
        return json.loads(path.read_text()) if path.exists() else None
    return model_run(name, model)


def filter_packing_runs() -> list[tuple[str, dict, dict | None]]:
    """(model, packing result, fit result) per model. The packing result is the one the model's filter fit ran on, so the
    fitted plan and the brute force it is set against share a sample; a model without a fit falls back to its last packing run."""
    out = []
    for model, last_run in per_model("filter-packing", load("filter-packing"), last=True):
        fit = fit_result("filter-fit", model)
        name = (fit or {}).get("vs_hand_set", {}).get("compared_with")
        if name:
            path = RESULTS / name if (RESULTS / name).exists() else RESULTS / "runs" / name
            last_run = json.loads(path.read_text())
        out.append((model, last_run, fit))
    return out


def run_groups() -> list[dict]:
    """One group per (primitive, model): brute force, reshapes, fitted plan if any, and the cheapest reshape within 3%.

    A packed filter row is eligible only if it flips no more decisions than a repeat run does."""
    groups: list[dict] = []

    def add(prim: str, model: str, rows: list[dict]) -> None:
        bf = next(r for r in rows if r["kind"] == "brute")
        ok = [
            r
            for r in rows
            if r["kind"] == "reshape"
            and r["score"] >= TOLERANCE * bf["score"]
            and r["tokens"] < bf["tokens"]
            and r.get("steady", True)
        ]
        best = min(ok, key=lambda r: r["tokens"]) if ok else None
        for r in rows:
            r["pick"] = r is best
        groups.append({"prim": prim, "model": model, "rows": rows})

    for model, d, fit in filter_packing_runs():
        r = d["runs"]
        rows = [
            {
                "name": "1 per request",
                "kind": "brute",
                "tokens": r["pack_1_run_a"]["input_tokens"],
                "score": r["pack_1_run_a"]["auroc_vs_gold"],
            }
        ]
        rows += [
            {
                "name": f"{n} per request",
                "kind": "reshape",
                "tokens": r[f"pack_{n}"]["input_tokens"],
                "score": r[f"pack_{n}"]["auroc_vs_gold"],
                "steady": r[f"pack_{n}"]["flip_rate"] <= r["pack_1_run_b"]["flip_rate"] + 1 / d["n_pairs"]
                and r[f"pack_{n}"]["mean_abs_p_shift"] <= r["pack_1_run_b"]["mean_abs_p_shift"] * 1.1,
            }
            for n in (5, 25, 100)
        ]
        if fit:
            fr = fit["runs"]["with_fitted_plan"]
            rows.append(
                {
                    "name": f"fitted plan ({fit['plan']['knobs']['pack_size']} per request)",
                    "kind": "fitted",
                    "setting": f"{fit['plan']['knobs']['pack_size']} per request",
                    "tokens": fr["input_tokens"],
                    "score": fr["auroc_vs_gold"],
                }
            )
        add("filter", model, rows)
    for model, d in per_model("label-fit", load("label-fit")):
        r = d["runs"]
        rows = [
            {
                "name": "all options",
                "kind": "brute",
                "tokens": r["all_options"]["input_tokens"],
                "score": r["all_options"]["accuracy_in_scope"],
            }
        ]
        rows += [
            {
                "name": f"{k} options",
                "kind": "reshape",
                "tokens": r[f"options_per_judgment_{k}"]["input_tokens"],
                "score": r[f"options_per_judgment_{k}"]["accuracy_in_scope"],
            }
            for k in (5, 10, 20, 40, 80)
        ]
        plan_k = d["plan"]["knobs"]["options_per_judgment"]
        if "with_fitted_plan" in r:
            rows.append(
                {
                    "name": f"fitted plan ({plan_k or 'all'} options)",
                    "kind": "fitted",
                    "setting": f"{plan_k} options" if plan_k else "all options",
                    "tokens": r["with_fitted_plan"]["input_tokens"],
                    "score": r["with_fitted_plan"]["accuracy_in_scope"],
                }
            )
        add("label", model, rows)
    for model, d in per_model("scifact-rank", load("scifact-rank")):
        n = RANK_N[model]
        if n not in d["by_n"]:
            continue
        v = d["by_n"][n]["variants"]
        rows = [
            {
                "name": f"per pair (N={n})",
                "kind": "brute",
                "tokens": v["one_judgment_per_pair"]["input_tokens"],
                "score": v["one_judgment_per_pair"]["ndcg10"],
            }
        ]
        rows.append(
            {
                "name": "one Choice",
                "kind": "reshape",
                "tokens": v["one_choice_over_n"]["input_tokens"],
                "score": v["one_choice_over_n"]["ndcg10"],
            }
        )
        if "windowed_choice_cap_50" in v:
            rows.append(
                {
                    "name": "windows",
                    "kind": "reshape",
                    "tokens": v["windowed_choice_cap_50"]["input_tokens"],
                    "score": v["windowed_choice_cap_50"]["ndcg10"],
                }
            )
        add("rank", model, rows)
    for model, d in per_model("group-criteria", load("group-criteria")):
        res = d["runs"]
        rows = [
            {
                "name": "all pairs",
                "kind": "brute",
                "tokens": res["all_pairs"]["input_tokens"],
                "score": res["all_pairs"]["adjusted_rand_index"],
            }
        ]
        rows += [
            {
                "name": f"{k} neighbours",
                "kind": "reshape",
                "tokens": res[f"neighbours_{k}"]["input_tokens"],
                "score": res[f"neighbours_{k}"]["adjusted_rand_index"],
            }
            for k in (3, 6, 12)
        ]
        if "with_fitted_plan" in res:
            rows.append(
                {
                    "name": f"fitted plan ({res['with_fitted_plan']['neighbours']} neighbours)",
                    "kind": "fitted",
                    "tokens": res["with_fitted_plan"]["input_tokens"],
                    "score": res["with_fitted_plan"]["adjusted_rand_index"],
                }
            )
        add("group", model, rows)
    for model, d in per_model("match-abtbuy", load("match-abtbuy")):
        r = d["runs"]
        rows = [{"name": "all pairs", "kind": "brute", "tokens": r["all_pairs"]["input_tokens"], "score": r["all_pairs"]["f1"]}]
        rows += [
            {
                "name": f"{k} nearest",
                "kind": "reshape",
                "tokens": r[f"neighbours_{k}"]["input_tokens"],
                "score": r[f"neighbours_{k}"]["f1"],
            }
            for k in (1, 3, 5, 10)
        ]
        if "with_fitted_plan" in r:
            rows.append(
                {
                    "name": "fitted plan",
                    "kind": "fitted",
                    "tokens": r["with_fitted_plan"]["input_tokens"],
                    "score": r["with_fitted_plan"]["f1"],
                }
            )
        add("match", model, rows)
    for model, d in per_model("onet-questions", load("onet-questions")):
        r = d["runs"]
        rows = [
            {
                "name": "1 per request",
                "kind": "brute",
                "tokens": r["pack_1_run_a"]["input_tokens"],
                "score": r["pack_1_run_a"]["agreement_with_reference"],
            }
        ]
        rows += [
            {
                "name": f"{n} per request",
                "kind": "reshape",
                "tokens": r[f"pack_{n}"]["input_tokens"],
                "score": r[f"pack_{n}"]["agreement_with_reference"],
            }
            for n in (5, 10, 25, 50)
        ]
        add("filter 2", model, rows)
    for model, d in per_model("when2call-pack", load("when2call-pack")):
        r = d["runs"]
        rows = [
            {
                "name": "1 per request",
                "kind": "brute",
                "tokens": r["pack_1_run_a"]["input_tokens"],
                "score": r["pack_1_run_a"]["accuracy_vs_gold"],
            }
        ]
        rows += [
            {
                "name": f"{n} per request",
                "kind": "reshape",
                "tokens": r[f"pack_{n}"]["input_tokens"],
                "score": r[f"pack_{n}"]["accuracy_vs_gold"],
            }
            for n in (5, 25)
        ]
        add("label 2", model, rows)
    ng = load("search-newsgroups")
    r = ng["runs"]
    flat = r["flat_choice_over_19_groups"]
    rows = [{"name": "flat Choice", "kind": "brute", "tokens": flat["input_tokens"], "score": flat["leaf_accuracy"]}]
    rows += [
        {
            "name": f"beam {b}",
            "kind": "reshape",
            "tokens": r[f"beam_{b}"]["input_tokens"],
            "score": r[f"beam_{b}"]["leaf_accuracy"],
        }
        for b in (1, 2, 3)
    ]
    rows.append(
        {
            "name": "fitted plan",
            "kind": "fitted",
            "tokens": r["with_fitted_plan"]["input_tokens"],
            "score": r["with_fitted_plan"]["leaf_accuracy"],
        }
    )
    add("search", JEV, rows)
    jev_small = next((x for x in runs("match-amazon-google-small") if "jev" in str(x.get("model"))), None)
    for model, d in per_model("match-amazon-google-small", jev_small):
        r = d["runs"]
        rows = [{"name": "all pairs", "kind": "brute", "tokens": r["all_pairs"]["input_tokens"], "score": r["all_pairs"]["f1"]}]
        rows += [
            {
                "name": f"{k} nearest",
                "kind": "reshape",
                "tokens": r[f"neighbours_{k}"]["input_tokens"],
                "score": r[f"neighbours_{k}"]["f1"],
            }
            for k in (1, 3, 5, 10)
        ]
        if "with_fitted_plan" in r:
            rows.append(
                {
                    "name": "fitted plan",
                    "kind": "fitted",
                    "tokens": r["with_fitted_plan"]["input_tokens"],
                    "score": r["with_fitted_plan"]["f1"],
                }
            )
        add("match 2", model, rows)
    return groups
