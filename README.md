# jephos

**Patterns for building with System-One Decision Models**, like [TypeSafe's Jev](https://docs.typesafe.ai).

_Early work in progress_

The name: _jev_ + _psēphos_ (_ψῆφος_ – a pebble used to cast a vote in Ancient Greece)

jephos optimizes problems for decision models:

```sh
PROMPT="Does this abstract provide relevant evidence to support the claim?"

# Brute force:
jephos filter "$PROMPT" pairs_scifact_1200.txt --pack-size 1
# 1,200 requests · $0.027 · 27.4 s · AUROC 0.941

# With jephos:
jephos filter "$PROMPT" pairs_scifact_1200.txt
#    48 requests · $0.014 ·  1.5 s · AUROC 0.942

# Fit first, to check packing is safe for the model
# (the fit costs extra requests, so it pays off on bigger datasets):
jephos filter "$PROMPT" pairs_scifact_1200.txt --warmup 30
#    93 requests · $0.016 ·  7.4 s · AUROC 0.941
jephos filter "$PROMPT" pairs_scifact_1200.txt --warmup 100
#   186 requests · $0.020 · 18.9 s · AUROC 0.942
```

Reproduce: see [bench/README.md](bench/README.md#the-root-readme-example)


## What jephos does

Decision models make a judgment per item cheap enough to run over datasets that are too large to send to an LLM item by item. For example, Jev answers one small judgment in ~100ms for well under a hundredth of a cent.

At scale, real problems need thousands of decisions, and even the cheap inference gets too slow or expensive: all-pairs comparison grows quadratically, a 150-way choice repeats its options on every item, one request per item wastes round trips. Then the **problem has to be reshaped**, by packing many judgments into one request, showing a judgment fewer candidates, or blocking before matching. For example, [TypeSafe: Parallel questions](https://docs.typesafe.ai/cookbooks/parallel_questions) demonstrates batching all questions about a document into one Jev call without changing the answers.

jephos **automates** this reshaping and its evaluation. 

It implements opinionated reshaping algorithms for these primitives:

- [filter](jephos/primitives/filter.py)
- [label](jephos/primitives/label.py)
- [rank](jephos/primitives/rank.py)
- [group](jephos/primitives/group.py)
- [search](jephos/primitives/search.py)
- [minimize](jephos/primitives/minimize.py)
- [match](jephos/primitives/match.py)

It can figure out the ideal knobs for an algorithm on a dataset itself, like batch size, options per judgement etc., by measuring a slice of the data against the brute-force result and picking the cheapest combination above a user-defined tolerance (default 97%).


## Does this actually work?

Yes, we measure it. Better for some algorithms than for others. Note that the x-axis is logarithmic. [Details](bench/RESULTS.md).

![Jev: score against total input tokens for each primitive, from the brute force to the cheapest reshape that keeps 97% of its score](bench/figures/pareto_jev.png)

The measurements are small (one to five samples of 60 to 1,200 items per row), the primitives are scored on different metrics, and `search` and `minimize` rest on simulations. [Details](bench/RESULTS.md).


## How jephos optimizes

| Reshape | What changes | Brute force | jephos | Primitives | Knob / fit |
|---|---|---|---|---|---|
| Pack | Many judgments per request | $n$ requests | $\lceil n/q \rceil$ requests | filter, label, group, match, search, minimize | pack size; `Filter.fit` |
| Show fewer options | Each item sees $s$ of the $m$ options | $O(n \cdot m)$ tokens | $O(n \cdot s)$ tokens | label | options per judgment; `Label.fit` |
| Block pairs | Judge only each item's $k$ nearest candidates | $O(n^2)$ judgments (match: $\lvert L \rvert \cdot \lvert R \rvert$) | $O(n \cdot k)$ judgments (match: $\lvert L \rvert \cdot k$) | group, match | neighbours; `Group.fit`, `Match.fit` |
| One Choice over candidates | One question over all candidates | $n$ judgments per query | $1$ judgment per query ($n \le 255$), tokens still $O(n)$ | rank | top, request cap |
| Beam tree walk | One Choice per level over the children | one Choice over all $L$ leaves (impossible above 255) | about $\text{beam} \cdot D$ judgments per item, $b$ options each | search (simulated, one small real tree) | beam; `Search.fit` |
| Batch the round | Ask every candidate reduction at once | one judgment per step, sequential | $O(\log n)$ rounds when few lines matter | minimize (simulated) | votes |

$n$ items, $q$ judgments per request, $m$ options in the full question and $s$ in a shortlist, $k$ nearest candidates per item, $\lvert L \rvert$ and $\lvert R \rvert$ the two sets in `match`, $L$ leaves, $D$ levels and $b$ children per node in a tree.

jephos also handles the boring parts: packing, concurrency-aware scheduling, split-on-failure, and flagging untrustworthy structure.


## Usage

See [docs/USAGE.md](docs/USAGE.md) for details.

Install:

jephos is not on PyPI yet; install it from the repository:

```sh
uv add "jephos[typesafe,cli] @ git+https://github.com/oallw/jephos"   # into a uv project
uv tool install "jephos[typesafe,cli] @ git+https://github.com/oallw/jephos"   # just the `jephos` command
# or from a clone: git clone https://github.com/oallw/jephos && cd jephos && uv sync --extra typesafe --extra cli
export TYPESAFE_API_KEY=...        # or OPENROUTER_API_KEY=...
```

### Python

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
result.p_yes  # [0.73, 0.15, 0.88], one per input position
result.run  # usage of the call: requests, judgments, tokens, wall time
result.failed  # () -- positions whose judgment failed after split-on-failure
```

`Filter(...).stream(items, backend)` and `Label(...).stream(...)` yield each item's result as its judgment completes. [`examples/`](examples) has runnable scripts for `filter` and `label`, with replay fixtures so they work without a key. The [usage guide](docs/USAGE.md) covers all primitives (`group`, `search` and `minimize` as well), keeping a big run cheap, and plugging in your own request layer.

### CLI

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

More CLI features:

```sh
# Set a spending limit
jephos filter --max-usd 0.05 ...

# Use other models and providers
OPENROUTER_API_KEY= ... jephos filter --vendor openrouter --model perplexity/pplx-decider-v1.2 ...
SUBQ_API_KEY= ... jephos filter --vendor subq ...
```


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

Both runs kept the same 47 tickets. On larger inputs a few borderline items can flip; the benchmark in [bench/RESULTS.md](bench/RESULTS.md) measures how many, against the flips between two identical brute-force runs. The CLI has no brute-force mode for `rank`, `group`, `search` or `minimize`.

### Bring your own request layer

Every primitive is a sans-IO algorithm, so sending requests is a swap of one object. Implement a `Backend` and keep jephos's packing, retries, split-on-failure and shared concurrency limit:

```python
from jephos import AskResult, Filter, noul
from jephos.schema import Limits


class MyBackend:
    limits = Limits(max_in_flight=4)  # also max_state_bytes, max_options

    async def ask(self, state, questions):  # one request: shared state + a pack of questions
        answers = await my_service.judge(state, questions)  # {"i0": Answer, "i1": Answer, ...}
        return AskResult(answers=answers, model="my-model-v1", request_id=None, input_tokens=None, output_tokens=None)


result = Filter(noul("does this need billing team attention?")).run(tickets, MyBackend())
```

Or drive the algorithm yourself, for a batch API or a queue, and send each round however you like:

```python
from jephos import Label, RoundResult, Usage, drive_with


def send(round_):  # round_.asks: independent questions, answer them in any order
    answers = my_service.judge(round_.asks)  # {ask key: Answer}
    return RoundResult(answers=answers, failed=(), usage=Usage(), model="mine")


result = drive_with(Label(team).run_steps(tickets), send)
```

`pack(round_)` and `unpack(request, ask_result)` give the exact requests jephos would have sent and turn a response back into answers. See [docs/USAGE.md](docs/USAGE.md#6-your-own-request-layer).


## Benchmarks

The measured results are in [bench/RESULTS.md](bench/RESULTS.md). For reproduction see [bench/README.md](bench/README.md). The known limits of the current measurements are listed in [docs/USAGE.md](docs/USAGE.md#9-measured-behavior).

## Roadmap

See [docs/ROADMAP.md](docs/ROADMAP.md).

## Notes

- Not affiliated with TypeSafe or any other vendor named here.
- The benchmarks test how well request shaping preserves each model's own answers on public datasets, not the quality of the models.
- Prices quoted are from late 2026.


## License

[MIT](LICENSE)

Dataset licenses are listed in [bench/RESULTS.md](bench/RESULTS.md#21-benchmarks-and-datasets).
