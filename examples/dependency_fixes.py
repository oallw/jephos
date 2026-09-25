"""Filter auto-applicable fixes from a major-version dependency bump.

The "major-version dependency bump" use case: the compiler (or, here,
pandas's own 2.x migration guide) enumerates every call site a
breaking change touches, and proposes a mechanical fix per site. Some
fixes are pure renames with identical behavior on every input — safe to
apply automatically. Others change behavior, have no exact equivalent, or
depend on how the surrounding code actually uses the value — those need a
human. This mirrors ruff's own `--output-format=json` unsafe-fixes split:
a tool that refuses to auto-apply a fix it cannot prove is safe.

`filter()` keeps the sites whose proposed fix is safe to auto-apply and
discards (for review) the rest, using a single `Noul` probe per site — no
outcome set, no rubric, just "is this fix safe?". See
examples/dependency_fixes_naive.py for the same task without jephos.

Run:
    uv run python examples/dependency_fixes.py

replays the committed fixture (examples/dependency_fixes_fixture.jsonl),
no API key needed. With TYPESAFE_API_KEY set, it calls the live API
instead — with pack_size=5 (see main(), below), 15 sites take 3 requests.
Add request/response debug logging with:
    JEPHOS_LOG_LEVEL=DEBUG uv run python examples/dependency_fixes.py

Expected output:
    15 fix(es), 3 request(s), 0 cache hit(s), 0.73s, 3655+267 tokens (in+out)

    5 fix(es) safe to auto-apply:
      etl/frames.py:14            for k, v in df.iteritems(): -> for k, v in df.items():  (noul=0.81)
      reports/build.py:23         formatted = df.applymap(fmt) -> formatted = df.map(fmt)  (noul=0.51)
      reports/build.py:61         created = pd.datetime.now() -> created = datetime.now()  (noul=0.59)
      ingest/loaders.py:47        flat = pd.io.json.json_normalize(payload) -> flat = pd.json_normalize(payload)  (noul=0.71)
      warehouse/index.py:71       transposed = df.swapaxes(0, 1) -> transposed = df.transpose()  (noul=0.70)

    10 fix(es) sent to review:
      etl/frames.py:41            df = df.append(new_rows) -> df = pd.concat([df, new_rows])  (noul=0.12)
      etl/frames.py:88            counts = pd.value_counts(arr) -> counts = pd.Series(arr).value_counts()  (noul=0.34)
      etl/na_handling.py:18       pd.set_option('use_inf_as_na', True) -> df = df.replace([np.inf, -np.inf], np.nan)  (noul=0.09)
      etl/stats.py:66             deviation = df.mad() -> deviation = (df - df.mean()).abs().mean()  (noul=0.07)
      reports/summary.py:19       df['flag'][df['score'] > 0] = 1 -> df.loc[df['score'] > 0, 'flag'] = 1  (noul=0.16)
      reports/summary.py:55       df.groupby('team').apply(agg) -> df.groupby('team', group_keys=True).apply(agg)  (noul=0.08)
      ingest/loaders.py:9         raw = pd.read_csv(path, squeeze=True) -> raw = pd.read_csv(path).squeeze('columns')  (noul=0.33)
      warehouse/index.py:5        idx = pd.Int64Index(ids) -> idx = pd.Index(ids, dtype='int64')  (noul=0.39)
      warehouse/categories.py:12  renamed = cat.replace({'a': 'b'}) -> renamed = cat.replace({'a': 'b'})  (noul=0.08)
      warehouse/lookup.py:30      values = table.lookup(rows, cols) -> values = table.values[row_idx, col_idx]  (noul=0.04)
"""

from __future__ import annotations

import logging
import os
from pathlib import Path

from jephos import Probe, ReplayBackend, filter, noul

FIXTURE_PATH = Path(__file__).parent / "dependency_fixes_fixture.jsonl"

# One proposed fix per call site, after bumping pandas from the 1.x series to 2.x. Shared
# with dependency_fixes_naive.py, which imports rather than duplicates
# them. Each item is the whole judgment payload (render() defaults to
# str(), the identity for a str item): path:line, the before/after, and
# a comment giving the context a reviewer (human or Jev) actually needs.
FIXES = [
    (
        "etl/frames.py:14\n"
        "- for k, v in df.iteritems():\n"
        "+ for k, v in df.items():"
        "  # iteritems() was already just an alias for items(); removed in the 2.x line, per the pandas changelog"
    ),
    (
        "etl/frames.py:41\n"
        "- df = df.append(new_rows)\n"
        "+ df = pd.concat([df, new_rows])"
        "  # append() silently reset dtypes on an empty df; concat() does not - only matters if df can be empty here"
    ),
    (
        "etl/frames.py:88\n"
        "- counts = pd.value_counts(arr)\n"
        "+ counts = pd.Series(arr).value_counts()"
        "  # top-level pd.value_counts was a thin wrapper; identical output for any array-like"
    ),
    (
        "etl/na_handling.py:18\n"
        "- pd.set_option('use_inf_as_na', True)\n"
        "  ...\n"
        "+ df = df.replace([np.inf, -np.inf], np.nan)"
        "  # the removed option was global and affected every downstream NA check in this module; "
        "this fix only covers the one call site shown"
    ),
    (
        "etl/stats.py:66\n"
        "- deviation = df.mad()\n"
        "+ deviation = (df - df.mean()).abs().mean()"
        "  # mad() was removed with no replacement; this recomputes it manually, and mean absolute "
        "deviation is order-of-operations sensitive to df's exact dtypes"
    ),
    (
        "reports/build.py:23\n"
        "- formatted = df.applymap(fmt)\n"
        "+ formatted = df.map(fmt)"
        "  # applymap was renamed to map (which for a Series already meant something else, but this call is on a DataFrame)"
    ),
    (
        "reports/build.py:61\n"
        "- created = pd.datetime.now()\n"
        "+ created = datetime.now()  # from datetime import datetime"
        "  # pd.datetime was always just a deprecated re-export of the stdlib class"
    ),
    (
        "reports/summary.py:19\n"
        "- df['flag'][df['score'] > 0] = 1\n"
        "+ df.loc[df['score'] > 0, 'flag'] = 1"
        "  # the original was chained assignment, which already risked silently not writing back under "
        "copy-on-write; whether this call site relied on that elsewhere in the module is unclear from this snippet"
    ),
    (
        "reports/summary.py:55\n"
        "- df.groupby('team').apply(agg)\n"
        "+ df.groupby('team', group_keys=True).apply(agg)"
        "  # 2.x changed the default for whether the grouping columns are included in the result; "
        "group_keys=True restores the old behavior, but whether the old behavior was actually wanted here isn't in this snippet"
    ),
    (
        "ingest/loaders.py:9\n"
        "- raw = pd.read_csv(path, squeeze=True)\n"
        "+ raw = pd.read_csv(path).squeeze('columns')"
        "  # squeeze= was removed from read_csv; the changelog gives this exact call-site replacement"
    ),
    (
        "ingest/loaders.py:47\n"
        "- flat = pd.io.json.json_normalize(payload)\n"
        "+ flat = pd.json_normalize(payload)"
        "  # namespace move only, same function"
    ),
    (
        "warehouse/index.py:5\n"
        "- idx = pd.Int64Index(ids)\n"
        "+ idx = pd.Index(ids, dtype='int64')"
        "  # Int64Index/Float64Index/UInt64Index were merged into the generic Index class; this is the "
        "changelog's own stated equivalent"
    ),
    (
        "warehouse/index.py:71\n"
        "- transposed = df.swapaxes(0, 1)\n"
        "+ transposed = df.transpose()"
        "  # swapaxes(0, 1) on a two-axis DataFrame is exactly transpose(); would not generalize to a different axis pair"
    ),
    (
        "warehouse/categories.py:12\n"
        "- renamed = cat.replace({'a': 'b'})\n"
        "+ renamed = cat.replace({'a': 'b'})  # categories dtype now keeps 'a' as an unused category afterward"
        "  # same call, but 2.x stopped pruning unused categories automatically; downstream code that "
        "assumed unused categories were gone (e.g. len(cat.cat.categories)) may now behave differently"
    ),
    (
        "warehouse/lookup.py:30\n"
        "- values = table.lookup(rows, cols)\n"
        "+ values = table.values[row_idx, col_idx]"
        "  # lookup() was removed with no direct replacement; row_idx/col_idx have to be positions, not the "
        "labels rows/cols were, so this fix depends on how rows/cols are produced earlier in the function"
    ),
]

QUESTION = (
    "This is a proposed fix applying pandas 2.x's migration guide to one call site found "
    "during a major-version dependency bump. Is this fix a safe, mechanical, one-to-one "
    "replacement that can be applied automatically without further review?"
)
# Shared with dependency_fixes_naive.py, which imports rather than duplicates them — a
# criteria drift between the two would silently compare two different probes.
TRUE_CRITERIA = (
    "The replacement is a pure syntactic rename with identical behavior on every input; "
    "nothing about output or edge-case handling changes."
)
FALSE_CRITERIA = (
    "The replacement changes behavior in some cases, has no exact equivalent, or depends "
    "on how the surrounding code actually uses the value."
)

PATH_WIDTH = max(len(fix.split("\n", 1)[0]) for fix in FIXES)  # widest "path:line", so columns line up


def summary(fix: str, noul_value: float) -> str:
    lines = fix.split("\n")
    path = lines[0]
    before = next(line[2:] for line in lines if line.startswith("- "))
    after = next(line[2:].split("  #", 1)[0].strip() for line in lines if line.startswith("+ "))
    return f"  {path:<{PATH_WIDTH}}  {before} -> {after}  (noul={noul_value:.2f})"


def main() -> None:
    logging.basicConfig(level=os.environ.get("JEPHOS_LOG_LEVEL", "WARNING"))

    probe = Probe(
        name="dependency_fix_is_safe",
        version=1,
        question=noul(QUESTION, true=TRUE_CRITERIA, false=FALSE_CRITERIA),
    )

    api_key = os.environ.get("TYPESAFE_API_KEY")
    if api_key:
        from jephos import TypeSafeBackend

        backend = TypeSafeBackend()  # defaults to jev-latest; pin a version for real use
    else:
        backend = ReplayBackend(FIXTURE_PATH)

    # small pack_size so packing actually splits work across requests
    result = filter(FIXES, probe=probe, backend=backend, pack_size=5)
    run = result.run

    print(
        f"{len(FIXES)} fix(es), {run.requests} request(s), {run.cache_hits} cache hit(s), "
        f"{run.wall_time:.2f}s, {run.input_tokens}+{run.output_tokens} tokens (in+out)\n"
    )
    if run.failed:
        print(f"{len(run.failed)} judgment(s) failed and were excluded\n")

    print(f"{len(result.kept)} fix(es) safe to auto-apply:")
    for fix in result.kept:
        print(summary(fix, result.noul[fix]))

    if result.discarded:
        print(f"\n{len(result.discarded)} fix(es) sent to review:")
        for fix in result.discarded:
            print(summary(fix, result.noul[fix]))


if __name__ == "__main__":
    main()
