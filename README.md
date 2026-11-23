# jephos

**Patterns for building with System-One Decision Models**, like [TypeSafe's Jev](https://docs.typesafe.ai).

_Early work in progress_

The name: _jev_ + _psēphos_ (_ψῆφος_ – a pebble used to cast a vote in Ancient Greece)

Jev answers one small judgment in ~100ms for about $0.00004. Most real problems need thousands of them, and the interesting part is what you do with the answers: packing judgments into few requests, scheduling and dispatching those requests efficiently, and turning noisy per-item answers into a structure you can act on.

Decision models make a judgment per item cheap enough to run over datasets that are too large to send to an LLM item by item. At some size even that gets too slow or expensive: all-pairs comparison grows quadratically, a 150-way choice repeats its options on every item, one request per item wastes round trips. Then the problem has to be reshaped, by packing many judgments into one request, showing a judgment fewer candidates, comparing in windows, or blocking before matching. jephos implements opinionated versions of those reshapings, each one measured against the brute-force run it replaces (see [`bench/`](bench)).

jephos names those patterns and implements them:

|                                             |                                                                                                  |
|---------------------------------------------|--------------------------------------------------------------------------------------------------|
| [`filter`](jephos/primitives/filter.py)     | keep the items that match |
| [`label`](jephos/primitives/label.py)       | route each item to an outcome — Score levels *are* the outcomes, so there's no threshold to tune |
| [`rank`](jephos/primitives/rank.py)         | put candidates in order by one Choice over all of them; it promises the best few positions, not a total order |
| [`group`](jephos/primitives/group.py)       | partition items into classes you didn't know in advance, judging pairs (all of them, or the ones your blocker offers) |
| [`search`](jephos/primitives/search.py)     | walk a tree to the right leaf for each item, one Choice per level, with a beam |
| [`minimize`](jephos/primitives/minimize.py) | shrink a misbehaving input to the part that actually decides it |
| `match`                                     | *(planned)* line up two sets against each other |

Fitting a plan on a slice of the data (to pick, for example, how many options each judgment shows) is implemented for `label`; for `filter`, `group` and `search` the interface exists and is not implemented yet. See the [usage guide](docs/USAGE.md) and the [measured results](bench/RESULTS.md).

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
