"""Filter fit noise floor: which pack size `Filter.fit` picks on resampled slices of the saved packing runs, per model and rule.

Each resample draws `--claims` claims (10 pairs each) from one model's pooled filter-packing samples and replays the saved
answers through the library's own `Filter.fit_steps`: the reference round gets the first one-per-request run, the repeat round
the second, and each packed round the run saved at that pack size. The answers came from packs composed over the whole sample,
not over the slice, so a resample sees each pair's packed answer, not the answer it would get beside the slice's other pairs.

The same slices are also scored, with the library's `pack_evidence` and `noise_ceiling`, under the rules compared for the
fit's flip limit:

- `wilson`: flips at most a 95% Wilson upper bound on the repeat half's flip rate, plus one item;
- `zero_floor_1`: as `wilson`, but when the repeat half flips nothing, at most one item;
- `zero_floor_0`: as `wilson`, but when the repeat half flips nothing, no flip at all;
- `full_repeat`: as `wilson`, but when the repeat half flips nothing, the other half is asked again too and the bound is taken
  over the whole slice (half a slice more judgments);
- `shift`: as `wilson`, and on the repeat half the packed run may not move P(yes) further from the reference than the repeat
  did (the paired bootstrap lower bound of the mean difference is not above zero). This is the library's rule;
- `shift_zero_floor_1`: `shift` and `zero_floor_1` together.

Every rule also needs the decision-credit lower bound to reach the tolerance. When no pack size passes, the plan either keeps
the filter's pack size (25 by default) or asks one per request; both are reported. A chosen setting is scored on the claims
left out of the slice: its flip rate against the first one-per-request run there, beside the second run's (the repeat noise a
packed run is judged against).

    uv run --group bench python bench/run.py run fit-noise-floor -- [--resamples 300] [--claims 10] [--tolerance 0.97]

Offline: reads the per-item sidecars (`*.items.json.gz`) in results/runs, writes results/fit-noise-floor.json.
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
from collections.abc import Callable

from runs import RESULTS, items_path, read_items

from jephos.algorithm import Round, RoundResult, Usage, drive_with
from jephos.plan import DEFAULT_TOLERANCE
from jephos.primitives.filter import Filter, noise_ceiling, pack_evidence
from jephos.schema import NoulA, NoulQ

RUNS = RESULTS / "runs"
REFERENCE, REPEAT = "pack_1_run_a", "pack_1_run_b"
PACKS = (5, 25, 100)
CURRENT_PACK = 25  # Filter's default pack_size: what a plan keeps when nothing passes and the fallback is "keep current"
QUESTION = NoulQ(instructions="Does this abstract provide evidence that bears on the claim?")
SAMPLES = {
    "jev-1.14.0": ("seed0-per-item", "seed11", "seed12", "seed13"),
    "liquid-d1.2-ultra": ("seed0", "seed11", "seed12"),
    "perplexity-pplx-decider-v1.2": ("seed0", "seed11", "seed12"),
}
RULES = ("wilson", "zero_floor_1", "zero_floor_0", "full_repeat", "shift", "shift_zero_floor_1")
LIBRARY_RULE = "shift"

Pair = dict[str, float]  # run name -> P(yes)


def load(model: str) -> dict[str, list[tuple[str, Pair]]]:
    """Pairs by claim (`<sample>:<claim>`), each `(pair id, P(yes) by run)`."""
    claims: dict[str, list[tuple[str, Pair]]] = {}
    for sample in SAMPLES[model]:
        result = RUNS / f"filter-packing.{model}.{sample}.json"
        if not items_path(result).exists():
            raise SystemExit(f"missing per-item results: {items_path(result)}")
        data = read_items(result)
        names = (REFERENCE, REPEAT, *(f"pack_{p}" for p in PACKS))
        for i, claim in enumerate(data["claim"]):
            pair = {name: data["p_yes"][name][i] for name in names}
            claims.setdefault(f"{sample}:{claim}", []).append((f"{sample}:{i}", pair))
    return claims


def replay(pairs: dict[str, Pair], tolerance: float, seed: int) -> tuple[int, dict[str, dict[str, float]]]:
    """Run the library's fit on `pairs`, answering from the saved runs. Returns the chosen pack size and what each round
    was answered with (`reference`, `repeat`, `pack_<p>`), by pair id."""
    seen: dict[str, dict[str, float]] = {}

    def send(round_: Round) -> RoundResult:
        if round_.pack_size == 1:
            name = "reference" if "reference" not in seen else "repeat"
            column = REFERENCE if name == "reference" else REPEAT
        else:
            name = column = f"pack_{round_.pack_size}"
        seen[name] = {}
        answers = {}
        for ask in round_.asks:
            pair_id = ask.question.instructions["item"]
            p = pairs[pair_id][column]
            seen[name][pair_id] = p
            answers[ask.key] = NoulA(noul=p)
        return RoundResult(answers=answers, failed=(), usage=Usage(judgments=len(round_.asks)), model="offline")

    fitted = drive_with(Filter(QUESTION, pack_size=CURRENT_PACK).fit_steps(list(pairs), tolerance=tolerance, seed=seed), send)
    return int(fitted.plan.knobs["pack_size"]), seen


def flips(p: dict[str, float], q: dict[str, float], units: list[str]) -> int:
    return sum((p[k] >= 0.5) != (q[k] >= 0.5) for k in units)


def choose(
    seen: dict[str, dict[str, float]], pairs: dict[str, Pair], tolerance: float, rng: random.Random
) -> dict[str, int | None]:
    """The largest passing pack size under each rule (None: none passed), from the library's estimators."""
    ref, rep = seen["reference"], seen["repeat"]
    units, half = list(ref), list(rep)
    n, m = len(units), len(half)
    half_flips = flips(ref, rep, half)
    wilson = noise_ceiling(half_flips / m, m) + 1 / n
    full_flips = sum((pairs[k][REFERENCE] >= 0.5) != (pairs[k][REPEAT] >= 0.5) for k in units)
    limits: dict[str, Callable[[], float]] = {
        "wilson": lambda: wilson,
        "zero_floor_1": lambda: 1 / n if half_flips == 0 else wilson,
        "zero_floor_0": lambda: 0.0 if half_flips == 0 else wilson,
        "full_repeat": lambda: noise_ceiling(full_flips / n, n) + 1 / n if half_flips == 0 else wilson,
        "shift": lambda: wilson,
        "shift_zero_floor_1": lambda: 1 / n if half_flips == 0 else wilson,
    }
    passing: dict[str, list[int]] = {rule: [] for rule in RULES}
    for p in sorted(int(k.split("_")[1]) for k in seen if k.startswith("pack_")):
        e = pack_evidence(ref, seen[f"pack_{p}"], units, threshold=0.5, rng=rng, repeat=rep, repeat_units=half)
        for rule in RULES:
            moved = rule.startswith("shift") and e.excess_shift_lower > 1e-9
            if e.quality_lower >= tolerance and e.flip_rate <= limits[rule]() + 1e-9 and not moved:
                passing[rule].append(p)
    return {rule: max(sizes, default=None) for rule, sizes in passing.items()}


def held_out_flip_rate(held: list[Pair], pack: int) -> float:
    """Flip rate of running at `pack` against the first one-per-request run, on the claims outside the slice; at 1, the
    second one-per-request run's."""
    column = REPEAT if pack == 1 else f"pack_{pack}"
    return statistics.mean((pair[REFERENCE] >= 0.5) != (pair[column] >= 0.5) for pair in held)


def analyse(model: str, resamples: int, n_claims: int, tolerance: float) -> dict:
    claims = load(model)
    names = sorted(claims)
    if n_claims >= len(names):
        raise SystemExit(f"{model}: --claims {n_claims} leaves no claim out of {len(names)}")
    rows = []
    agree = 0
    for r in range(resamples):
        picked = set(random.Random(r).sample(names, n_claims))
        pairs = {pair_id: pair for c in sorted(picked) for pair_id, pair in claims[c]}
        held = [pair for c in names if c not in picked for _, pair in claims[c]]
        library, seen = replay(pairs, tolerance, seed=r)
        chosen = choose(seen, pairs, tolerance, random.Random(1_000_000 + r))
        agree += (chosen[LIBRARY_RULE] or 1) == library
        rows.append(
            {
                "library": library,
                "chosen": chosen,
                "half_flips": flips(seen["reference"], seen["repeat"], list(seen["repeat"])),
                "held_out": {p: held_out_flip_rate(held, p) for p in (1, *PACKS)},
            }
        )
    return summarise(model, rows, agree, n_claims, resamples)


def summarise(model: str, rows: list[dict], agree: int, n_claims: int, resamples: int) -> dict:
    def table(pick: Callable[[dict], int]) -> dict:
        sizes = [pick(row) for row in rows]
        rates = [row["held_out"][s] for row, s in zip(rows, sizes, strict=True)]
        repeat = [row["held_out"][1] for row in rows]
        return {
            "share": {str(s): round(sizes.count(s) / len(sizes), 3) for s in (1, *PACKS)},
            "held_out_flip_rate": round(statistics.mean(rates), 4),
            "held_out_flip_rate_minus_repeat": round(statistics.mean(rates) - statistics.mean(repeat), 4),
        }

    out: dict = {
        "samples": list(SAMPLES[model]),
        "resamples": resamples,
        "claims_per_slice": n_claims,
        "repeat_half_shows_no_flip": round(sum(row["half_flips"] == 0 for row in rows) / len(rows), 3),
        "held_out_repeat_flip_rate": round(statistics.mean(row["held_out"][1] for row in rows), 4),
        "library": table(lambda row: row["library"]),
        "library_matches_its_rule_rescored": round(agree / len(rows), 3),
        "rules": {},
    }
    for rule in RULES:
        out["rules"][rule] = {
            "none_passes_share": round(sum(row["chosen"][rule] is None for row in rows) / len(rows), 3),
            "fallback_one_per_request": table(lambda row, rule=rule: row["chosen"][rule] or 1),
            "fallback_keep_current": table(lambda row, rule=rule: row["chosen"][rule] or CURRENT_PACK),
        }
    return out


def show(model: str, result: dict) -> None:
    print(
        f"\n{model}: repeat half flips nothing in {result['repeat_half_shows_no_flip']:.0%} of slices; held-out repeat flip "
        f"rate {result['held_out_repeat_flip_rate']:.2%}"
    )
    print(f"  {'rule':<20} {'fallback':<9} {'1':>6} {'5':>6} {'25':>6} {'100':>6} {'flips':>7} {'- repeat':>9}")
    lines = [("library", "1", result["library"])]
    for rule, r in result["rules"].items():
        lines += [(rule, "1", r["fallback_one_per_request"]), (rule, "current", r["fallback_keep_current"])]
    for rule, fallback, t in lines:
        s = t["share"]
        print(
            f"  {rule:<20} {fallback:<9} {s['1']:>6.1%} {s['5']:>6.1%} {s['25']:>6.1%} {s['100']:>6.1%} "
            f"{t['held_out_flip_rate']:>7.2%} {t['held_out_flip_rate_minus_repeat']:>+9.2%}"
        )
    print(f"  library pick matches the `{LIBRARY_RULE}` rule rescored: {result['library_matches_its_rule_rescored']:.1%}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--resamples", type=int, default=300, help="slices drawn per model")
    parser.add_argument("--claims", type=int, default=10, help="claims per slice (10 pairs each)")
    parser.add_argument("--tolerance", type=float, default=DEFAULT_TOLERANCE)
    parser.add_argument("--models", nargs="+", default=list(SAMPLES), choices=list(SAMPLES))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    out = {
        "tolerance": args.tolerance,
        "current_pack_size": CURRENT_PACK,
        "models": {m: analyse(m, args.resamples, args.claims, args.tolerance) for m in args.models},
    }
    for model, result in out["models"].items():
        show(model, result)
    path = RESULTS / "fit-noise-floor.json"
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
