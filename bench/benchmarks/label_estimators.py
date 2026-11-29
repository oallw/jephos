"""Which label-free estimate of "accuracy kept" should `Label.fit` trust? A study on CLINC150 and Banking77.

For each dataset and seed, 550 test utterances (400 held-out, 150 for the fit slice) are asked the full-option question (the
reference) and, with a text-embedding shortlist over the intent names, each option count k on the ladder. `capture` stores the
raw per-item answers (reference probabilities, each reshape's pick and probabilities, gold) under bench/.cache; `analyze` is
free and compares candidate estimators against the measured accuracy kept (accuracy of the reshape against gold over the
reference's, in-scope items) and writes bench/results/label-estimators.json.

    uv run --group bench python bench/run.py run label-estimators -- [--dry-run] [--max-usd 0.40]
    uv run --group bench python bench/run.py run label-estimators-analyze

`capture` needs TYPESAFE_API_KEY. Answers already journaled under bench/.cache (by question digest) are reused.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import math
import statistics
from collections.abc import Callable

import anyio
import numpy as np
from banking77 import QUESTION as BANKING_QUESTION
from banking77 import REVISION as BANKING_REVISION
from banking77 import load_test
from clinc150_choice import CONFIG, DATASET, QUESTION, REVISION, load_splits
from common import CACHE, JEV_PRICE_PER_MTOK, read_journal, resumable_run
from label_fit import ranked_options
from paths import RESULTS

from jephos.primitives.label import build_asks
from jephos.schema import ChoiceA, ChoiceQ, digest, to_wire

SEEDS = (0, 1, 2)
HELD_OUT = 400
FIT = 150
PACK_SIZE = 25
RAW = CACHE / "label-estimators-raw.json.gz"
TOLERANCES = (0.97, 0.95, 0.90)
FIT_SIZES = (50, 100, 150)
SUBSAMPLES = 200
BOOTSTRAPS = 1000
RULES = {"lower_95": 0.05, "lower_80": 0.20, "point": None}  # selection value: a bootstrap quantile, or the point estimate


def clinc_rows(seed: int) -> tuple[list[tuple[str, str]], list[str]]:
    test, _, intents = load_splits(seed)
    seen: set[str] = set()
    return [(t, g) for t, g in test if not (t in seen or seen.add(t))], intents


DATASETS: dict[str, dict] = {
    "clinc150": {
        "source": f"{DATASET}/{CONFIG}@{REVISION}",
        "question": QUESTION,
        "ladder": (5, 10, 20, 40, 80),
        "rows": clinc_rows,
        # earlier benchmarks journaled the same questions (same payload, same sorted options)
        "old_journals": {None: "clinc150-base.jsonl", **{k: f"clinc150-embedshortlist{k}.jsonl" for k in (5, 10, 20, 40)}},
    },
    "banking77": {
        "source": f"PolyAI/banking77@{BANKING_REVISION}",
        "question": BANKING_QUESTION,
        "ladder": (5, 10, 20, 40),
        "rows": load_test,
        "old_journals": {},
    },
}


def journal_name(dataset: str, k: int | None) -> str:
    return f"label-estimators-{dataset}-{'all' if k is None else f'k{k}'}.jsonl"


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def plan_asks(dataset: str) -> tuple[dict, dict]:
    """Per seed the 550 items with their ranked options, and per k (None = every option) the asks over all seeds' items."""
    spec = DATASETS[dataset]
    per_seed, texts = {}, {}
    intents: list[str] = []
    for seed in SEEDS:
        rows, intents = spec["rows"](seed)
        per_seed[seed] = rows[: HELD_OUT + FIT]
        texts.update(dict.fromkeys(t for t, _ in per_seed[seed]))
    ranked = ranked_options(list(texts), intents)
    question = ChoiceQ(instructions=spec["question"], criteria={name: None for name in intents})
    keys = [text_key(t) for t in texts]
    rendered = dict(zip(keys, texts, strict=True))
    asks = {None: build_asks(keys, rendered, question)}
    for k in spec["ladder"]:
        asks[k] = build_asks(keys, rendered, question, {text_key(t): ranked[t][:k] for t in texts})
    return {"per_seed": per_seed, "ranked": ranked, "intents": intents}, asks


def tokens_per_char() -> float:
    """Input tokens per character of a question's wire JSON, from the CLINC150 reference journal."""
    tokens, chars = {}, 0
    for line in (CACHE / "clinc150-base.jsonl").read_text().splitlines()[:500]:
        record = json.loads(line)
        tokens[record["request_id"]] = record["input_tokens"]
    test, _, intents = load_splits(0)
    question = ChoiceQ(instructions=QUESTION, criteria={name: None for name in intents})
    sample = build_asks([text_key(t) for t, _ in test[:200]], {text_key(t): t for t, _ in test[:200]}, question)
    chars = statistics.mean(len(json.dumps(to_wire(a.question))) for a in sample)
    per_item = sum(tokens.values()) / 500
    return per_item / chars


def capture(args: argparse.Namespace) -> None:
    ratio = tokens_per_char()
    work = {}
    total_estimate = 0.0
    for dataset, spec in DATASETS.items():
        meta, asks = plan_asks(dataset)
        known: dict[str, object] = {}
        for k in [None, *spec["ladder"]]:
            for path in (spec["old_journals"].get(k), journal_name(dataset, k)):
                if path and (CACHE / path).exists():
                    for line in (CACHE / path).read_text().splitlines():
                        record = json.loads(line)
                        if record.get("model") not in (None, "jev-1.14.0"):
                            raise SystemExit(f"{path} holds answers from {record.get('model')}")
                    known.update(read_journal(CACHE / path)[0])
        todo = {k: [a for a in a_k if digest(a.question) not in known] for k, a_k in asks.items()}
        for k, missing in todo.items():
            tokens = sum(len(json.dumps(to_wire(a.question))) for a in missing) * ratio
            usd = tokens * JEV_PRICE_PER_MTOK / 1e6
            total_estimate += usd
            print(
                f"{dataset} k={k or 'all'}: {len(asks[k])} asks, {len(missing)} to send, ~{tokens / 1e3:.0f}k tokens, ~${usd:.4f}"
            )
        work[dataset] = (meta, asks, todo, known)
    print(f"estimated live spend: ${total_estimate:.4f} (cap ${args.max_usd:.2f})")
    if total_estimate > args.max_usd:
        raise SystemExit("the estimate exceeds the cap; not sending anything")
    if args.dry_run:
        return

    async def send() -> float:
        spent = 0.0
        for dataset, (_, _, todo, _) in work.items():
            for k, missing in todo.items():
                if not missing:
                    continue
                path = CACHE / journal_name(dataset, k)
                _, before = read_journal(path)
                cap = before + max(0.0, args.max_usd - spent)
                report = await resumable_run(
                    missing, journal=path, name=f"label-estimators-{dataset}", pack_size=PACK_SIZE, max_usd=cap
                )
                spent += report.spent_usd - before
                status = report.stopped or "done"
                print(f"{dataset} k={k or 'all'}: asked {report.asked}, spent ${report.spent_usd - before:.4f}, {status}")
                if report.stopped:
                    raise SystemExit(report.stopped)
        return spent

    spent = anyio.run(send)
    print(f"live spend this run: ${spent:.4f}")

    raw: dict = {}
    for dataset, (meta, asks, _, known) in work.items():
        spec = DATASETS[dataset]
        for k in [None, *spec["ladder"]]:
            known.update(read_journal(CACHE / journal_name(dataset, k))[0])
        answer = {k: {a.key: known[digest(a.question)] for a in a_k if digest(a.question) in known} for k, a_k in asks.items()}
        raw[dataset] = {"source": spec["source"], "ladder": list(spec["ladder"]), "intents": meta["intents"], "seeds": {}}
        for seed, rows in meta["per_seed"].items():
            items = []
            for i, (text, gold) in enumerate(rows):
                key = text_key(text)
                ref = answer[None][key]
                assert isinstance(ref, ChoiceA)
                items.append(
                    {
                        "text": text,
                        "gold": gold,
                        "split": "held_out" if i < HELD_OUT else "fit",
                        "shortlist": meta["ranked"][text][: max(spec["ladder"])],
                        "reference": {"choice": ref.choice, "probabilities": dict(ref.probabilities)},
                        "reshapes": {
                            str(k): {"choice": answer[k][key].choice, "probabilities": dict(answer[k][key].probabilities)}
                            for k in spec["ladder"]
                        },
                    }
                )
            raw[dataset]["seeds"][str(seed)] = items
    with gzip.open(RAW, "wt") as f:
        json.dump(raw, f)
    print(f"wrote {RAW}")


# -- estimators --------------------------------------------------------------------------------------------------------
# Each estimator is a function of per-item column means, so a paired bootstrap only has to resample rows.

COLUMNS = (
    "p_pick",
    "p_best",
    "agree",
    "q_best",
    "p_pick_in_s",
    "p_s",
    "pi_pick",
    "pi_ref",
    "rel",
    "p_best_s",
    "split_pick",
    "split_ref",
)


def item_columns(item: dict, k: str) -> list[float]:
    p = item["reference"]["probabilities"]
    reshape = item["reshapes"][k]
    q = reshape["probabilities"]
    pick, ref_pick = reshape["choice"], item["reference"]["choice"]
    shortlist = set(item["shortlist"][: int(k)])
    p_best = max(p.values())
    p_s = sum(p.get(o, 0.0) for o in shortlist)
    p_pick = p.get(pick, 0.0)
    q_best = max(q.values())
    pi = lambda o: (p.get(o, 0.0) + q.get(o, 0.0)) / 2  # noqa: E731
    # the reshape's judgment is admissible only between options it was shown: pooled when it saw the reference's pick
    split = pi if ref_pick in shortlist else (lambda o: p.get(o, 0.0))
    return [
        p_pick,
        p_best,
        1.0 if pick == ref_pick else 0.0,
        q_best,
        min(1.0, p_pick / p_s) if p_s > 0 else 0.0,
        p_s,
        pi(pick),
        pi(ref_pick),
        p_pick / p_best if p_best > 0 else 0.0,
        max((p.get(o, 0.0) for o in shortlist), default=0.0),
        split(pick),
        split(ref_pick),
    ]


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.zeros_like(a), where=b > 0)


C = {name: i for i, name in enumerate(COLUMNS)}
ESTIMATORS: dict[str, tuple[str, Callable[[np.ndarray], np.ndarray]]] = {
    "E0": ("mean p_ref(pick) / mean max p_ref (current)", lambda m: _ratio(m[..., C["p_pick"]], m[..., C["p_best"]])),
    "E1": ("agreement with the reference's pick", lambda m: m[..., C["agree"]]),
    "E2": ("mean max q_reshape / mean max p_ref", lambda m: _ratio(m[..., C["q_best"]], m[..., C["p_best"]])),
    "E3_geo": (
        "geometric mean of E0 and E2",
        lambda m: np.sqrt(_ratio(m[..., C["p_pick"]], m[..., C["p_best"]]) * _ratio(m[..., C["q_best"]], m[..., C["p_best"]])),
    ),
    "E3_min": (
        "min(E2, 1): own confidence capped",
        lambda m: np.minimum(_ratio(m[..., C["q_best"]], m[..., C["p_best"]]), 1.0),
    ),
    "E3_max01": (
        "max(E0, E1)",
        lambda m: np.maximum(_ratio(m[..., C["p_pick"]], m[..., C["p_best"]]), m[..., C["agree"]]),
    ),
    "E4": ("mean of per-item p_ref(pick) / max p_ref", lambda m: m[..., C["rel"]]),
    "E5_renorm": (
        "mean p_ref(pick)/p_ref(shortlist) / mean max p_ref",
        lambda m: _ratio(m[..., C["p_pick_in_s"]], m[..., C["p_best"]]),
    ),
    "E5_within": (
        "mean p_ref(pick) / mean max over the shortlist of p_ref",
        lambda m: _ratio(m[..., C["p_pick"]], m[..., C["p_best_s"]]),
    ),
    "E6_pooled": (
        "pooled posterior (p_ref + q_reshape)/2: mean pi(pick) / mean pi(reference pick)",
        lambda m: _ratio(m[..., C["pi_pick"]], m[..., C["pi_ref"]]),
    ),
    "E7_split": (
        "pooled posterior where the reshape was shown the reference's pick, the reference's alone where it was not",
        lambda m: _ratio(m[..., C["split_pick"]], m[..., C["split_ref"]]),
    ),
}


def measured_kept(items: list[dict], k: str) -> float:
    scope = [it for it in items if it["gold"] != "oos"]
    ref = sum(it["reference"]["choice"] == it["gold"] for it in scope)
    return sum(it["reshapes"][k]["choice"] == it["gold"] for it in scope) / ref


def accuracy(items: list[dict], k: str | None) -> float:
    scope = [it for it in items if it["gold"] != "oos"]
    pick = (lambda it: it["reference"]["choice"]) if k is None else (lambda it: it["reshapes"][k]["choice"])
    return sum(pick(it) == it["gold"] for it in scope) / len(scope)


def ratio_se(items: list[dict], k: str) -> float:
    """Delta-method standard error of the measured ratio (paired per item)."""
    scope = [it for it in items if it["gold"] != "oos"]
    a = np.array([it["reshapes"][k]["choice"] == it["gold"] for it in scope], float)
    b = np.array([it["reference"]["choice"] == it["gold"] for it in scope], float)
    r = a.mean() / b.mean()
    d = a - r * b
    return float(d.std(ddof=1) / math.sqrt(len(d)) / b.mean())


def lower_bounds(matrix: np.ndarray, rng: np.random.Generator, n_boot: int = BOOTSTRAPS) -> dict[str, float]:
    """One-sided 95% paired-bootstrap lower bound of every estimator."""
    n = matrix.shape[0]
    counts = rng.multinomial(n, np.full(n, 1 / n), size=n_boot)
    means = counts @ matrix / n
    return {name: float(np.quantile(f(means), 0.05, method="lower")) for name, (_, f) in ESTIMATORS.items()}


def decision(values: dict[int, float], tolerance: float) -> int | None:
    """The smallest k whose value reaches the tolerance; None means keep every option."""
    return next((k for k in sorted(values) if values[k] >= tolerance), None)


def analyze(args: argparse.Namespace) -> None:
    with gzip.open(RAW, "rt") as f:
        raw = json.load(f)
    rng = np.random.default_rng(0)
    cells = []
    for dataset, d in raw.items():
        for seed, items in d["seeds"].items():
            held = [it for it in items if it["split"] == "held_out"]
            fit = [it for it in items if it["split"] == "fit"]
            for k in map(str, d["ladder"]):
                fit_m = np.array([item_columns(it, k) for it in fit])
                held_m = np.array([item_columns(it, k) for it in held])
                lb = lower_bounds(fit_m, rng)
                cells.append(
                    {
                        "dataset": dataset,
                        "seed": int(seed),
                        "k": int(k),
                        "measured_held_out": measured_kept(held, k),
                        "measured_held_out_se": ratio_se(held, k),
                        "measured_all_550": measured_kept(items, k),
                        "accuracy_held_out": accuracy(held, k),
                        "reference_accuracy_held_out": accuracy(held, None),
                        "fit_slice": {n: float(f(fit_m.mean(0))) for n, (_, f) in ESTIMATORS.items()},
                        "fit_slice_lower": lb,
                        "held_out": {n: float(f(held_m.mean(0))) for n, (_, f) in ESTIMATORS.items()},
                    }
                )

    def rank_corr(xs: list[float], ys: list[float]) -> float:
        rx, ry = np.argsort(np.argsort(xs)), np.argsort(np.argsort(ys))
        return float(np.corrcoef(rx, ry)[0, 1]) if len(set(xs)) > 1 and len(set(ys)) > 1 else float("nan")

    groups = sorted({(c["dataset"], c["seed"]) for c in cells})
    summary = {}
    for name in ESTIMATORS:
        row: dict = {"description": ESTIMATORS[name][0]}
        for setting, source in (("fit_slice_vs_held_out", "fit_slice"), ("same_items", "held_out")):
            errors = [c[source][name] - c["measured_held_out"] for c in cells]
            row[setting] = {
                "bias": round(statistics.mean(errors), 4),
                "mean_abs_error": round(statistics.mean(abs(e) for e in errors), 4),
                "worst_overestimate": round(max(errors), 4),
                "worst_overestimate_in_se": round(
                    max((c[source][name] - c["measured_held_out"]) / c["measured_held_out_se"] for c in cells), 2
                ),
            }
        row["rank_correlation_across_k"] = round(
            statistics.mean(
                rank_corr(
                    [c["fit_slice"][name] for c in cells if (c["dataset"], c["seed"]) == g],
                    [c["measured_held_out"] for c in cells if (c["dataset"], c["seed"]) == g],
                )
                for g in groups
            ),
            3,
        )
        for rule, source in (("point", "fit_slice"), ("lower_bound", "fit_slice_lower")):
            stats = {}
            for t in TOLERANCES:
                same = danger = waste = 0
                for g in groups:
                    group = [c for c in cells if (c["dataset"], c["seed"]) == g]
                    truth = decision({c["k"]: c["measured_held_out"] for c in group}, t)
                    chosen = decision({c["k"]: c[source][name] for c in group}, t)
                    same += chosen == truth
                    measured_at = {c["k"]: c["measured_held_out"] for c in group}
                    danger += chosen is not None and measured_at[chosen] < t
                    waste += chosen != truth and not (chosen is not None and measured_at[chosen] < t)
                stats[str(t)] = {"same_as_measured": same, "below_tolerance": danger, "costlier_than_needed": waste}
            row[f"decisions_{rule}"] = stats
        summary[name] = row

    out = {
        "model": "jev-1.14.0",
        "datasets": {name: d["source"] for name, d in raw.items()},
        "seeds": list(SEEDS),
        "held_out": HELD_OUT,
        "fit_slice": FIT,
        "coverage_subsamples_per_size_and_seed": args.subsamples,
        "bootstraps": BOOTSTRAPS,
        "pack_size": PACK_SIZE,
        "estimators": {n: ESTIMATORS[n][0] for n in ESTIMATORS},
        "measured": "accuracy of the reshape against gold over accuracy of the full-option reference, in-scope held-out items",
        "cells": [round_floats(c) for c in cells],
        "summary": summary,
    }
    print_tables(out)
    if args.subsamples:
        out["coverage"] = coverage_study(raw, args.estimators, np.random.default_rng(1), args.subsamples)
        print(json.dumps(out["coverage"], indent=1))
    (RESULTS / "label-estimators.json").write_text(json.dumps(out, indent=2) + "\n")


def coverage_study(raw: dict, names: list[str], rng: np.random.Generator, subsamples: int = SUBSAMPLES) -> dict:
    """Subsample fit slices of 50/100/150 from each seed's 550 items: how often the lower bound sits at or under the truth
    (measured accuracy kept over the 550), and how often selecting on it picks a count that is really below the tolerance."""
    out: dict = {}
    for name in names:
        f = ESTIMATORS[name][1]
        per_size: dict = {}
        for size in FIT_SIZES:
            covered = {rule: 0 for rule in RULES}
            same = {rule: {str(t): 0 for t in TOLERANCES} for rule in RULES}
            danger = {rule: {str(t): 0 for t in TOLERANCES} for rule in RULES}
            point_err: list[float] = []
            total = draws = 0
            for d in raw.values():
                for items in d["seeds"].values():
                    ks = list(map(str, d["ladder"]))
                    mats = {k: np.array([item_columns(it, k) for it in items]) for k in ks}
                    truth = {k: measured_kept(items, k) for k in ks}
                    truth_decision = {t: decision({int(k): v for k, v in truth.items()}, t) for t in TOLERANCES}
                    for _ in range(subsamples):
                        idx = rng.choice(len(items), size=size, replace=False)
                        counts = rng.multinomial(size, np.full(size, 1 / size), size=BOOTSTRAPS)
                        values: dict[str, dict[int, float]] = {rule: {} for rule in RULES}
                        for k in ks:
                            m = mats[k][idx]
                            boot = f(counts @ m / size)
                            point = float(f(m.mean(0)))
                            point_err.append(point - truth[k])
                            for rule, q in RULES.items():
                                v = point if q is None else float(np.quantile(boot, q, method="lower"))
                                values[rule][int(k)] = v
                                covered[rule] += v <= truth[k]
                            total += 1
                        draws += 1
                        for rule in RULES:
                            for t in TOLERANCES:
                                chosen = decision(values[rule], t)
                                same[rule][str(t)] += chosen == truth_decision[t]
                                danger[rule][str(t)] += chosen is not None and truth[str(chosen)] < t
            per_size[str(size)] = {
                "point_bias": round(statistics.mean(point_err), 4),
                "point_sd": round(statistics.pstdev(point_err), 4),
                **{
                    rule: {
                        "at_or_below_truth": round(covered[rule] / total, 3),
                        "same_decision_as_truth": {t: round(v / draws, 3) for t, v in same[rule].items()},
                        "picks_below_tolerance": {t: round(v / draws, 3) for t, v in danger[rule].items()},
                    }
                    for rule in RULES
                },
            }
        out[name] = per_size
    return out


def round_floats(x: object) -> object:
    if isinstance(x, float):
        return round(x, 4)
    if isinstance(x, dict):
        return {k: round_floats(v) for k, v in x.items()}
    return x


def print_tables(out: dict) -> None:
    print(
        "estimator   bias(fit->held)  worst over  over/SE  bias(same)  worst over(same)  rank-corr  "
        "decisions same/below/costlier at 0.97 0.95 0.90 (lower bound)"
    )
    for name, row in out["summary"].items():
        a, b = row["fit_slice_vs_held_out"], row["same_items"]
        dec = "  ".join(
            f"{v['same_as_measured']}/{v['below_tolerance']}/{v['costlier_than_needed']}"
            for v in row["decisions_lower_bound"].values()
        )
        print(
            f"{name:10s}  {a['bias']:+.4f}         {a['worst_overestimate']:+.4f}     {a['worst_overestimate_in_se']:+.2f}   "
            f"{b['bias']:+.4f}      {b['worst_overestimate']:+.4f}            {row['rank_correlation_across_k']:.3f}      {dec}"
        )
    for c in out["cells"]:
        est = " ".join(
            f"{n}={c['fit_slice'][n]:.3f}/{c['fit_slice_lower'][n]:.3f}/{c['held_out'][n]:.3f}" for n in ("E0", "E7_split")
        )
        measured = f"{c['measured_held_out']:.3f}±{c['measured_held_out_se']:.3f}"
        print(f"{c['dataset']:9s} s{c['seed']} k={c['k']:<3d} measured={measured} {est}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    cap = sub.add_parser("capture")
    cap.add_argument("--dry-run", action="store_true")
    cap.add_argument("--max-usd", type=float, default=0.40)
    ana = sub.add_parser("analyze")
    ana.add_argument("--estimators", nargs="+", default=["E0", "E7_split"], help="estimators in the coverage study")
    ana.add_argument("--subsamples", type=int, default=SUBSAMPLES, help="fit slices drawn per size and seed; 0 skips")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    capture(args) if args.command == "capture" else analyze(args)


if __name__ == "__main__":
    main()
