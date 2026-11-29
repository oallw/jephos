"""How judgments and requests grow with the number of items, brute force against the reshape, counted without any model.

Each primitive's algorithm is asked for its first round on synthetic items and the questions and the requests `pack` would send
are counted, so the numbers come from the library and not from a formula. The formula (the README's complexity table) is printed
beside each count and must agree. Sizes beyond what is cheap to build are the formula alone.

    uv run --group bench python bench/run.py run scaling

No API key and no requests. Writes results/scaling.json.
"""

from __future__ import annotations

import argparse
import json
import math

from paths import RESULTS

from jephos import Filter, Group, Match
from jephos.algorithm import pack
from jephos.schema import NoulQ

QUESTION = NoulQ(instructions="Are these the same?")
PACK, GROUP_PACK, NEIGHBOURS = 25, 50, 6


def first_round(steps):  # noqa: ANN001, ANN201 - the generator's first yielded round
    round_ = next(steps)
    steps.close()
    return round_


def counted(round_) -> dict:  # noqa: ANN001
    return {"judgments": len(round_.asks), "requests": len(pack(round_))}


def ring(n: int, k: int) -> list[list[int]]:
    """k distinct neighbours per position, a stand-in for a blocker with no overlap between positions."""
    return [[(i + d) % n for d in range(1, k + 1)] for i in range(n)]


def measured(n: int) -> dict:
    items = [f"item {i}" for i in range(n)]
    out: dict = {"n": n}
    out["filter_brute"] = counted(first_round(Filter(QUESTION, pack_size=1).run_steps(items)))
    out["filter_packed"] = counted(first_round(Filter(QUESTION, pack_size=PACK).run_steps(items)))
    if n <= 600:
        out["group_all_pairs"] = counted(first_round(Group(QUESTION, pack_size=GROUP_PACK).run_steps(items)))
        out["match_all_pairs"] = counted(first_round(Match(QUESTION, pack_size=GROUP_PACK).run_steps(items, items)))
    out["group_blocked"] = counted(first_round(Group(QUESTION, pack_size=GROUP_PACK).run_steps(items, ring(n, NEIGHBOURS))))
    out["match_blocked"] = counted(
        first_round(Match(QUESTION, pack_size=GROUP_PACK).run_steps(items, items, ring(n, NEIGHBOURS)))
    )
    return out


def formula(n: int) -> dict:
    return {
        "filter_brute": {"judgments": n, "requests": n},
        "filter_packed": {"judgments": n, "requests": math.ceil(n / PACK)},
        "group_all_pairs": {"judgments": n * (n - 1) // 2, "requests": math.ceil(n * (n - 1) / 2 / GROUP_PACK)},
        "match_all_pairs": {"judgments": n * n, "requests": math.ceil(n * n / GROUP_PACK)},
        "group_blocked": {"judgments": n * NEIGHBOURS, "requests": math.ceil(n * NEIGHBOURS / GROUP_PACK)},
        "match_blocked": {"judgments": n * NEIGHBOURS, "requests": math.ceil(n * NEIGHBOURS / GROUP_PACK)},
    }


def build_parser() -> argparse.ArgumentParser:
    return argparse.ArgumentParser(description=__doc__.splitlines()[0])


def main() -> None:
    build_parser().parse_args()
    rows = []
    for n in (100, 200, 400, 600, 2_000, 10_000, 100_000):
        expected = formula(n)
        got = measured(n)
        for name, counts in got.items():
            if name != "n":
                assert counts == expected[name], f"n={n} {name}: counted {counts}, formula {expected[name]}"
        rows.append({"n": n, "counted": got, "formula": expected})
    path = RESULTS / "scaling.json"
    path.write_text(json.dumps({"pack": PACK, "pair_pack": GROUP_PACK, "neighbours": NEIGHBOURS, "rows": rows}, indent=2) + "\n")
    header = (
        f"{'n':>8} {'filter requests: 1 vs ' + str(PACK):>26} "
        f"{'group pairs: all vs k=' + str(NEIGHBOURS):>28} {'match pairs: all vs k=' + str(NEIGHBOURS):>28}"
    )
    print(header)
    for row in rows:
        f = row["formula"]
        print(
            f"{row['n']:>8} {f['filter_brute']['requests']:>11,} vs {f['filter_packed']['requests']:<8,}"
            f" {f['group_all_pairs']['judgments']:>14,} vs {f['group_blocked']['judgments']:<10,}"
            f" {f['match_all_pairs']['judgments']:>14,} vs {f['match_blocked']['judgments']:<10,}"
        )
    print("counted from the library at every n where the build is cheap (all pairs up to 600); asserted equal to the formula")


if __name__ == "__main__":
    main()
