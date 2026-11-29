"""Paired analysis of filter packing from the per-item results of filter_packing.py.

Pools the runs of one model (several samples of claims) and compares each pack size with the one-question-per-request reference
on the same pairs, resampling whole claims. Three questions, each against the model's own repeat-run noise:

- AUROC against gold: packed minus reference, next to the second reference run minus the first.
- Decision flips and mean |change in P(yes)|: packed against the reference, minus the same for the second reference run.
- Pack position: the reversed run puts each pair at the mirror slot of the forward run, so P(yes) in the forward run minus the
  reversed run, for pairs in the second half of the pack minus the first half, is zero unless a later slot shifts the answer.
  The same statistic on the two reference runs (given the same slots) is the null.

    uv run --group bench python bench/run.py run packing-paired -- [--glob 'filter-packing.jev-1.14.0.seed*.json' ...]
        [--packs 5 25 100]

Offline: reads the per-item sidecars (`*.items.json.gz`) in results/runs, writes results/packing-paired.<model>.json.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from paired import Interval, paired_bootstrap
from runs import RESULTS, items_path, read_items
from sklearn.metrics import roc_auc_score

RUNS = RESULTS / "runs"
REFERENCE, REPEAT = "pack_1_run_a", "pack_1_run_b"


def load(globs: list[str]) -> dict:
    """Concatenate the per-item sidecars of every matching file; `slot[k]` is each pair's index within its file."""
    files = sorted({f for glob in globs for f in RUNS.glob(glob) if not f.name.endswith(".items.json.gz")})
    files = [f for f in files if items_path(f).exists()]
    if not files:
        raise SystemExit(f"no per-item results match {' '.join(globs)}")
    p: dict[str, list[float]] = {}
    gold: list[bool] = []
    claims: list[str] = []
    slot_index: list[int] = []
    sidecars = [read_items(path) for path in files]
    # Only runs every file has can be pooled pair by pair (a smoke or reference-tier run may lack the reversed ones).
    shared = [name for name in sidecars[0]["p_yes"] if all(name in d["p_yes"] for d in sidecars)]
    dropped = sorted({name for d in sidecars for name in d["p_yes"]} - set(shared))
    if dropped:
        print(f"not in every file, so left out: {', '.join(dropped)}")
    for n, data in enumerate(sidecars):
        for name in shared:
            p.setdefault(name, []).extend(data["p_yes"][name])
        gold.extend(data["gold"])
        claims.extend(f"{n}:{c}" for c in data["claim"])
        slot_index.extend(range(len(data["gold"])))
    return {
        "files": [f.name for f in files],
        "p": {k: np.array(v) for k, v in p.items()},
        "gold": np.array(gold),
        "claims": claims,
        "index": np.array(slot_index),
    }


def weights(idx: list[int] | range, n: int) -> np.ndarray:
    return np.bincount(np.asarray(idx), minlength=n).astype(float)


def auroc(gold: np.ndarray, p: np.ndarray, w: np.ndarray) -> float:
    return float(roc_auc_score(gold, p, sample_weight=w))


def show(interval: Interval, digits: int = 4) -> dict:
    return {
        "estimate": round(interval.estimate, digits),
        "low": round(interval.low, digits),
        "high": round(interval.high, digits),
        "excludes_zero": interval.excludes_zero,
    }


def analyse(data: dict, packs: list[int], resamples: int) -> dict:
    p, gold, claims, index = data["p"], data["gold"], data["claims"], data["index"]
    n = len(gold)
    ref, rep = p[REFERENCE], p[REPEAT]
    out: dict = {"files": data["files"], "n_pairs": n, "n_claims": len(set(claims)), "n_gold": int(gold.sum())}
    boot = lambda stat: paired_bootstrap(stat, n, clusters=claims, resamples=resamples)  # noqa: E731

    out["repeat_auroc_diff"] = show(boot(lambda i: auroc(gold, rep, weights(i, n)) - auroc(gold, ref, weights(i, n))))
    for k in packs:
        for name in (f"pack_{k}", f"pack_{k}_reversed"):
            if name not in p:
                continue
            q = p[name]
            flips_q = (q >= 0.5) != (ref >= 0.5)
            flips_rep = (rep >= 0.5) != (ref >= 0.5)
            shift_q, shift_rep = np.abs(q - ref), np.abs(rep - ref)
            row = {
                "auroc_minus_reference": show(
                    boot(lambda i, q=q: auroc(gold, q, weights(i, n)) - auroc(gold, ref, weights(i, n)))
                ),
                "flip_rate_minus_repeat": show(
                    boot(lambda i, a=flips_q, b=flips_rep: float(np.mean(a[list(i)]) - np.mean(b[list(i)])))
                ),
                "mean_abs_shift_minus_repeat": show(
                    boot(lambda i, a=shift_q, b=shift_rep: float(np.mean(a[list(i)]) - np.mean(b[list(i)])))
                ),
                "flip_rate": round(float(flips_q.mean()), 4),
                "repeat_flip_rate": round(float(flips_rep.mean()), 4),
            }
            out[name] = row
        rev = f"pack_{k}_reversed"
        if f"pack_{k}" in p and rev in p:
            slot = index % k
            late = slot >= k // 2
            d_pack = p[f"pack_{k}"] - p[rev]
            d_null = ref - rep

            def position(i: list[int], d: np.ndarray, late: np.ndarray = late) -> float:
                idx = np.asarray(i)
                late_i, early_i = idx[late[idx]], idx[~late[idx]]
                return float(d[late_i].mean() - d[early_i].mean())

            # Drift from the unpacked reference by the pair's own slot, in each run: an edge effect (first and last quarter of
            # the pack differ from the middle) shows here even when the model repeats itself exactly.
            edge_effect = {}
            for label, run, run_slot in (("forward", p[f"pack_{k}"], slot), ("reversed", p[rev], k - 1 - slot)):
                drift = np.abs(run - ref)
                quarter = run_slot * 4 // k
                edge = (quarter == 0) | (quarter == 3)

                def edge_minus_middle(i: list[int], drift: np.ndarray = drift, edge: np.ndarray = edge) -> float:
                    idx = np.asarray(i)
                    return float(drift[idx[edge[idx]]].mean() - drift[idx[~edge[idx]]].mean())

                edge_effect[label] = {
                    "mean_abs_drift_by_slot_quarter": [round(float(drift[quarter == b].mean()), 4) for b in range(4)],
                    "edge_quarters_minus_middle_quarters": show(boot(edge_minus_middle)),
                }
            out[f"position_pack_{k}"] = {
                "forward_minus_reversed, late half minus early half": show(boot(lambda i, d=d_pack: position(i, d))),
                "null: first minus second reference run, same split": show(boot(lambda i, d=d_null: position(i, d))),
                "mean_abs_shift_by_slot_quarter": [
                    round(float(np.abs(d_pack[(slot * 4 // k) == b]).mean()), 4) for b in range(4)
                ],
                "drift_from_reference_by_own_slot": edge_effect,
            }
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--glob", nargs="+", default=["filter-packing.jev-1.14.0.seed*.json"], help="one or more patterns under results/runs"
    )
    parser.add_argument("--packs", type=int, nargs="+", default=[5, 25, 100])
    parser.add_argument("--resamples", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=None)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    result = analyse(load(args.glob), args.packs, args.resamples)
    slug = args.glob[0].removeprefix("filter-packing.").split(".seed")[0].replace("*", "")
    path = args.out or RESULTS / f"packing-paired.{slug}.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(f"{result['n_pairs']} pairs, {result['n_claims']} claims, files: {', '.join(result['files'])}")
    for key, row in result.items():
        if isinstance(row, dict) and key.startswith("pack_"):
            a, f, s = row["auroc_minus_reference"], row["flip_rate_minus_repeat"], row["mean_abs_shift_minus_repeat"]
            print(
                f"{key:18} AUROC {a['estimate']:+.4f} [{a['low']:+.4f},{a['high']:+.4f}]  flips-vs-repeat {f['estimate']:+.4f}"
                f" [{f['low']:+.4f},{f['high']:+.4f}]  |dP|-vs-repeat {s['estimate']:+.4f} [{s['low']:+.4f},{s['high']:+.4f}]"
            )
        elif isinstance(row, dict) and key.startswith("position_"):
            m, nl = (
                row["forward_minus_reversed, late half minus early half"],
                row["null: first minus second reference run, same split"],
            )
            print(
                f"{key:18} late-early {m['estimate']:+.4f} [{m['low']:+.4f},{m['high']:+.4f}]  "
                f"null {nl['estimate']:+.4f} [{nl['low']:+.4f},{nl['high']:+.4f}]  "
                f"by slot quarter {row['mean_abs_shift_by_slot_quarter']}"
            )
            for label, e in row["drift_from_reference_by_own_slot"].items():
                em = e["edge_quarters_minus_middle_quarters"]
                print(
                    f"{'':18} {label} drift from reference by slot quarter {e['mean_abs_drift_by_slot_quarter']}  "
                    f"edge-middle {em['estimate']:+.4f} [{em['low']:+.4f},{em['high']:+.4f}]"
                )
    print("repeat AUROC diff", out_str(result["repeat_auroc_diff"]))


def out_str(i: dict) -> str:
    return f"{i['estimate']:+.4f} [{i['low']:+.4f},{i['high']:+.4f}]"


if __name__ == "__main__":
    main()
