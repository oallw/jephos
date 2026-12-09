"""Group composition offline: does a pair keep its answer when it is judged next to different pairs?

The saved CLINC150 runs judged the same pairs twice under different request compositions: once inside the all-pairs run and
once inside each neighbour run. Reports per sample the share of shared pairs whose same/different decision changed, pooled over
the neighbour runs,. A model that answers a pair identically whatever
else shares the request shows about 1 to 4%; a larger share means a fit that judged its pairs under one composition says little
about a run that judges them under another.

    uv run --group bench python bench/run.py run group-composition-offline

Needs no key and no embeddings.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from group_clinc import PAIRS
from runs import RESULTS

SAME_ABOVE = 0.5
MODELS = {
    "jev-1.14.0": (0, 1),
    "liquid-d1.2-ultra": (0,),
    "subq-snap-1.3": (0, 1, 2, 3, 4),
}


def path_for(model: str, seed: int) -> Path:
    return PAIRS.with_name(f"group-clinc-pairs.{model}.seed{seed}.json")


def flips(saved: dict) -> dict:
    reference = {(i, j): p > SAME_ABOVE for i, j, p in saved["runs"]["all_pairs"]["pairs"]}
    shared = changed = 0
    for name, run in saved["runs"].items():
        if name == "all_pairs":
            continue
        for i, j, p in run["pairs"]:
            shared += 1
            changed += (p > SAME_ABOVE) != reference[(i, j)]
    return {"pairs": shared, "flipped": changed, "flip_rate": changed / shared}


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser()


def main() -> None:
    build_parser().parse_args()
    rows = {}
    for model, seeds in MODELS.items():
        for seed in seeds:
            row = flips(json.loads(path_for(model, seed).read_text()))
            rows[f"{model} seed{seed}"] = row
            print(f"{model:20s} seed {seed}: {row['flipped']:4d} of {row['pairs']} shared pairs flipped ({row['flip_rate']:.1%})")
    (RESULTS / "group-composition-offline.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
