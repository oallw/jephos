"""The same dependency-fix triage as dependency_fixes.py, without jephos: one request per fix.

What jephos's filter() gets for free that this loop does not:
- packing: 15 requests here vs. 3 in dependency_fixes.py at pack_size=5
  (question-carried payload; see orchestration.runner)
- caching: a repeated fix in the input pays for a second request here
- split-on-failure: one bad request here loses that fix's judgment outright,
  with nothing else attempted; filter() isolates a failing item instead of
  losing a whole batch to it

Run (live API key required; there is no offline fixture for this script):
    TYPESAFE_API_KEY=... uv run python examples/dependency_fixes_naive.py

Expected output (noul values drift slightly run to run, and against
dependency_fixes.py's packed run — a normal amount of judgment noise;
which fixes are kept versus sent to review does not):
    15 requests, 3.63s, 6763+300 tokens (in+out)

    5 fix(es) safe to auto-apply:
      etl/frames.py:14            for k, v in df.iteritems(): -> for k, v in df.items():  (noul=0.82)
      reports/build.py:23         formatted = df.applymap(fmt) -> formatted = df.map(fmt)  (noul=0.50)
      reports/build.py:61         created = pd.datetime.now() -> created = datetime.now()  (noul=0.60)
      ingest/loaders.py:47        flat = pd.io.json.json_normalize(payload) -> flat = pd.json_normalize(payload)  (noul=0.73)
      warehouse/index.py:71       transposed = df.swapaxes(0, 1) -> transposed = df.transpose()  (noul=0.72)

    10 fix(es) sent to review:
      etl/frames.py:41            df = df.append(new_rows) -> df = pd.concat([df, new_rows])  (noul=0.12)
      etl/frames.py:88            counts = pd.value_counts(arr) -> counts = pd.Series(arr).value_counts()  (noul=0.34)
      etl/na_handling.py:18       pd.set_option('use_inf_as_na', True) -> df = df.replace([np.inf, -np.inf], np.nan)  (noul=0.10)
      etl/stats.py:66             deviation = df.mad() -> deviation = (df - df.mean()).abs().mean()  (noul=0.07)
      reports/summary.py:19       df['flag'][df['score'] > 0] = 1 -> df.loc[df['score'] > 0, 'flag'] = 1  (noul=0.16)
      reports/summary.py:55       df.groupby('team').apply(agg) -> df.groupby('team', group_keys=True).apply(agg)  (noul=0.08)
      ingest/loaders.py:9         raw = pd.read_csv(path, squeeze=True) -> raw = pd.read_csv(path).squeeze('columns')  (noul=0.32)
      warehouse/index.py:5        idx = pd.Int64Index(ids) -> idx = pd.Index(ids, dtype='int64')  (noul=0.38)
      warehouse/categories.py:12  renamed = cat.replace({'a': 'b'}) -> renamed = cat.replace({'a': 'b'})  (noul=0.07)
      warehouse/lookup.py:30      values = table.lookup(rows, cols) -> values = table.values[row_idx, col_idx]  (noul=0.05)
"""

from __future__ import annotations

import time

from typesafe_sdk import Noul, NoulCriteria, TypeSafeClient

from examples.dependency_fixes import FALSE_CRITERIA, FIXES, QUESTION, TRUE_CRITERIA, summary

CRITERIA = NoulCriteria(true=TRUE_CRITERIA, false=FALSE_CRITERIA)


def main() -> None:
    kept = []
    discarded = []
    input_tokens = output_tokens = 0
    start = time.monotonic()
    with TypeSafeClient(model="jev-1.13.0") as client:
        for fix in FIXES:
            response = client.system_one(
                state="", questions={"fix": Noul(instructions={"question": QUESTION, "item": fix}, criteria=CRITERIA)}
            )
            answer = response.nouls["fix"]
            (kept if answer.noul >= 0.5 else discarded).append((fix, answer.noul))
            input_tokens += response.usage.input_tokens or 0
            output_tokens += response.usage.output_tokens or 0
    elapsed = time.monotonic() - start

    print(f"{len(FIXES)} requests, {elapsed:.2f}s, {input_tokens}+{output_tokens} tokens (in+out)\n")

    print(f"{len(kept)} fix(es) safe to auto-apply:")
    for fix, noul_value in kept:
        print(summary(fix, noul_value))

    if discarded:
        print(f"\n{len(discarded)} fix(es) sent to review:")
        for fix, noul_value in discarded:
            print(summary(fix, noul_value))


if __name__ == "__main__":
    main()
