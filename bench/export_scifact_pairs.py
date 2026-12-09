"""Export the SciFact (claim, abstract) pairs of the filter-packing benchmark as one pair per line, for the `jephos filter` CLI.

    PYTHONPATH=bench/lib:bench/benchmarks uv run --group bench python bench/export_scifact_pairs.py \
        [--claims 120] [--seed 0] [--out pairs_scifact_1200.txt]

Writes the pairs (a line holds the claim and its abstract) and, next to them, `<out>.gold`: one 1 or 0 per line, 1 where SciFact
marks the abstract as evidence for the claim. 120 claims at 10 BM25 candidates each give 1,200 pairs. Needs no key.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from scifact_rank import load


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser()
    parser.add_argument("--claims", type=int, default=120)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=Path("pairs_scifact_1200.txt"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    docs, queries = load(args.claims, 10, args.seed)
    lines, gold = [], []
    for q in queries:
        for d in q["bm25"]:
            lines.append(" ".join(f"Claim: {q['claim']} Abstract: {docs[d]}".split()))
            gold.append("1" if d in q["gold"] else "0")
    args.out.write_text("\n".join(lines) + "\n")
    args.out.with_name(args.out.name + ".gold").write_text("\n".join(gold) + "\n")
    print(f"wrote {len(lines)} pairs ({gold.count('1')} relevant) to {args.out}")


if __name__ == "__main__":
    main()
