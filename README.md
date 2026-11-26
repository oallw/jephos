# jephos

**Patterns for building with System-One Decision Models**, like [TypeSafe's Jev](https://docs.typesafe.ai).

_Early work in progress_

The name: _jev_ + _psēphos_ (_ψῆφος_ – a pebble used to cast a vote in Ancient Greece)

Jev answers one small judgment in ~100ms for about $0.00004. Most real problems need thousands of them, and the interesting part is what you do with the answers: packing judgments into few requests, scheduling and dispatching those requests efficiently, and turning noisy per-item answers into a structure you can act on.

Decision models make a judgment per item cheap enough to run over datasets that are too large to send to an LLM item by item. At some size even that gets too slow or expensive: all-pairs comparison grows quadratically, a 150-way choice repeats its options on every item, one request per item wastes round trips. Then the problem has to be reshaped, by packing many judgments into one request, showing a judgment fewer candidates, comparing in windows, or blocking before matching. jephos implements opinionated versions of those reshapings, each one measured against the brute-force run it replaces (see [`bench/`](bench)).

jephos names those patterns and implements them:

| Primitive                                   | What it does                                                                                     | Status |
|---------------------------------------------|--------------------------------------------------------------------------------------------------|--------|
| [`filter`](jephos/primitives/filter.py)     | keep the items that match | implemented |
| [`label`](jephos/primitives/label.py)       | route each item to an outcome — Score levels *are* the outcomes, so there's no threshold to tune | implemented |
| [`rank`](jephos/primitives/rank.py)         | put candidates in order by one Choice over all of them; it promises the best few positions, not a total order | implemented |
| [`group`](jephos/primitives/group.py)       | partition items into classes you didn't know in advance, judging pairs (all of them, or the ones your blocker offers) | implemented |
| [`search`](jephos/primitives/search.py)     | walk a tree to the right leaf for each item, one Choice per level, with a beam | implemented |
| [`minimize`](jephos/primitives/minimize.py) | shrink a misbehaving input to the part that actually decides it | implemented |
| [`match`](jephos/primitives/match.py)       | line up two sets against each other, judging pairs across them (all of them, or the ones your cross-set blocker offers), with optimal one-to-one assignment | implemented |

Around the primitives:

| Capability | Status |
|------------|--------|
| Command line for every primitive (`filter`, `label`, `rank`, `group`, `match`, `search`, `minimize`) | implemented |
| Fitting a plan on a slice of your data: `label` (options per judgment), `filter` (pack size), `group` and `match` (neighbours), `search` (beam) | implemented |
| Resuming an interrupted run from its journal; `pack`/`unpack` helpers for your own request layer | implemented |
| Warm-up streaming (fit on the first items of a stream, then continue) for `filter` and `label` | implemented |
| Repeated judgments in `minimize`; clustering choices in `group` | implemented |
| Benchmarks on a second model (liquid/d1.2-ultra) | implemented for `filter`, `label`, `rank`, `group`, `match` |
| `match`: primitive, command line and benchmark (Abt-Buy) | implemented |

[Status](docs/STATUS.md) lists what is done and what remains, with the measured results behind each claim in [`bench/RESULTS.md`](bench/RESULTS.md).

See the [usage guide](docs/USAGE.md) for how to use them and the [measured results](bench/RESULTS.md) for what they buy.

Each one handles the parts that are tedious to get right every time: request packing, concurrency-aware scheduling, split-on-failure so one bad item doesn't lose a whole batch, and reporting where the structure it built is untrustworthy.

## Python

Each primitive is a class (`Filter`, `Label`, `Rank`) with `run`, `run_async` and a sans-IO `run_steps`; `filter`, `label` and `rank` are one-line wrappers over them. Results line up with the input by position, so duplicate or unhashable items work:

```python
from jephos import TypeSafeBackend, filter, noul

tickets = [
    "customer says billing is broken",
    "customer says app crashes on login",
    "customer wants a refund for a duplicate charge",
]
result = filter(tickets, noul("does this need billing team attention?"), backend=TypeSafeBackend())

result.kept_items  # ['customer says billing is broken', 'customer wants a refund for a duplicate charge']
result.p_yes       # [0.73, 0.15, 0.88], one per input position
result.run         # usage of the call: requests, judgments, tokens, wall time
result.failed      # () -- positions whose judgment failed after split-on-failure
```

`Filter(...).stream(items, backend)` and `Label(...).stream(...)` yield each item's result as its judgment completes. [`examples/`](examples) has runnable scripts for each primitive, with replay fixtures so they work without a key. The [usage guide](docs/USAGE.md) covers all six primitives (`group`, `search` and `minimize` as well), keeping a big run cheap, and plugging in your own request layer.

## Command line

```
pip install "jephos[cli]"
export TYPESAFE_API_KEY=...
```

The default service is TypeSafe, pinned to an exact Jev version. `--vendor openrouter --model <maker>/<model>` (key in `OPENROUTER_API_KEY`) reaches the other decision models OpenRouter serves, for example `--model perplexity/pplx-decider-v1.2`; `--base-url` and `--api-key-env` point at any other service that accepts the same request body, and `--max-usd 0.05` stops the run before it would spend more than that.

`filter` takes a question, the way `grep` takes a pattern:

```bash
$ cat > tickets.txt <<EOF
customer says billing is broken
customer says app crashes on login
customer wants a refund for a duplicate charge
EOF

$ jephos filter "does this need billing team attention?" tickets.txt
{"item": "customer says billing is broken", "kept": true, "noul": 0.73}
{"item": "customer says app crashes on login", "kept": false, "noul": 0.17}
{"item": "customer wants a refund for a duplicate charge", "kept": true, "noul": 0.88}
1 request(s), 3 judgment(s), 359 in / 55 out tokens, 0.17s
```

`cat tickets.txt | jephos filter "..."` reads the same way from stdin. Stdout carries results only — the trailing `N request(s), ...` line goes to stderr, so it's always safe to pipe stdout straight into `jq` or another tool without redirecting anything away.

`filter --grep` drops the JSON and the summary, printing only the kept items' own text — proper `grep` compatibility, for piping straight into whatever a real grep result would feed:

```bash
$ jephos filter "does this need billing team attention?" tickets.txt --threshold 0.85 --grep
customer wants a refund for a duplicate charge
```

`label` takes a question plus its named outcomes:

```bash
$ jephos label "which team should handle this?" \
    --outcome billing="payment, invoice, or refund questions" \
    --outcome technical="bugs, errors, or something not working as expected" \
    tickets.txt
{"confidence": 0.3, "item": "customer says billing is broken", "outcome": "technical"}
{"confidence": 1.0, "item": "customer says app crashes on login", "outcome": "technical"}
{"confidence": 1.0, "item": "customer wants a refund for a duplicate charge", "outcome": "billing"}
1 request(s), 3 judgment(s), 503 in / 90 out tokens, 0.16s
```

`rank` takes a question and puts the candidates in order by how well each answers it — useful where several candidates are plausible and none is obviously *the* answer, like triaging which of a few root causes actually explains a failure:

```bash
$ cat > causes.txt <<EOF
the cache is stale
a dependency was bumped
the test is flaky
EOF

$ jephos rank "the build log shows a different package version being resolved than what's pinned in the lockfile -- which of these is the most likely cause?" causes.txt
{"item": "a dependency was bumped", "probability": 0.65}
{"item": "the cache is stale", "probability": 0.35}
{"item": "the test is flaky", "probability": 0.0}
{"gate": {}, "separation": 1.8571428571428574}
1 request(s), 1 judgment(s), 353 in / 43 out tokens, 0.21s
```

The last line carries `separation` (top probability over second — how decisive the pick is; `null` when the runner-up has probability 0) and `gate`, which stays empty unless `--gate` names one or more absolute yes/no questions to check alongside the ranking (`--gate "does any of these actually explain the failure?"`), all in the same request.

`--true`/`--false` add criteria to `filter`'s question inline; `--outcome`'s descriptions do the same job for `label`, and are optional — `--outcome billing` with no `=DESCRIPTION` works when the name speaks for itself. `--probe some.json` swaps the inline question for one worth naming, versioning, and reviewing on its own — see [`examples/dependency_fixes_probe.json`](examples/dependency_fixes_probe.json) for what one looks like. `rank` prints only the best `--top` candidates (10 by default), since the order beyond the head is not reliable. `jephos filter --help`, `jephos label --help`, and `jephos rank --help` list every flag.

### Checking a reshape against brute force

`--pack-size 1` sends one judgment per request, which is the brute-force baseline for `filter` and `label`: the same questions, with none of the packing. [`examples/tickets_100.txt`](examples/tickets_100.txt) has 100 distinct support tickets, so the two runs can be set side by side (the summary line goes to stderr, so `--format text` with stdout discarded shows only it):

```bash
$ jephos filter "does this need billing team attention?" examples/tickets_100.txt --pack-size 1 --format text > /dev/null
100 request(s), 100 judgment(s), 29566 in / 2100 out tokens, 2.19s

$ jephos filter "does this need billing team attention?" examples/tickets_100.txt --format text > /dev/null
4 request(s), 100 judgment(s), 4702 in / 1776 out tokens, 0.24s
```

Same 100 judgments, a twenty-fifth of the requests, a sixth of the input tokens, a tenth of the time. Whether the packed run decided the same way is a diff of the kept items (`--grep` prints only those):

```bash
$ jephos filter "does this need billing team attention?" examples/tickets_100.txt --pack-size 1 --grep | sort > brute.txt
$ jephos filter "does this need billing team attention?" examples/tickets_100.txt --grep | sort > packed.txt
$ diff brute.txt packed.txt && echo identical
identical
```

Both runs kept the same 47 tickets. On larger inputs a few borderline items can flip; the benchmark in [`bench/RESULTS.md`](bench/RESULTS.md) measures how many, against the flips between two identical brute-force runs. The CLI has no brute-force mode for `rank`, `group`, `search` or `minimize`, and no command for the last three.
