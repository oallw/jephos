# Using jephos

jephos turns many cheap judgments from a decision model (such as TypeSafe's Jev) into a structure you can act on: a filtered list, labels, a ranking, clusters, a path through a tree, a minimal input. This guide covers installation, each primitive, how to keep a run cheap at scale, and how to plug in your own request layer. Everything here is implemented; what is not is listed at the end.

## 1. Install and connect

```
pip install "jephos[typesafe]"     # or "jephos[cli]" for the command line
export TYPESAFE_API_KEY=...
```

A *backend* sends requests to a decision model. `TypeSafeBackend()` uses TypeSafe's SDK and is pinned to an exact Jev version. `DirectHttpBackend(vendor="openrouter", model="<maker>/<model>")` reaches other services that accept the same request body, with the key from `OPENROUTER_API_KEY`. `CostCappedBackend(backend, max_usd=0.05)` wraps any backend and stops before a request could cross the cap. For tests, `ReplayBackend("fixture.jsonl")` answers from a recorded journal with no network.

Questions are built with `noul` (yes/no, answered as P(yes)), `choice` (pick one of named options) and `score` (an ordered rubric of two to ten levels):

```python
from jephos import choice, noul, score

is_billing = noul("does this need billing team attention?")
team = choice("which team should handle this?", {"billing": "payments, invoices, refunds", "technical": "bugs and errors"})
urgency = score("how urgent is this?", ["can wait", "this week", "today"])
```

## 2. The six primitives

Each primitive is a class with `run` (and `run_async` for use inside an event loop) plus a one-line function over it. Results line up with the input by position, so duplicate or unhashable items work. Every result has `items`, `model`, `failed` (positions whose judgment failed), `plan` and `run` (requests, judgments, tokens, cost and wall time of that call).

**filter** keeps the items whose P(yes) clears a threshold. The threshold is yours; jephos does not fit it, since that needs labels.

```python
from jephos import filter

result = filter(tickets, is_billing, backend=backend, threshold=0.5)
result.kept_items        # the items kept
result.p_yes             # P(yes) per input position, None where the judgment failed
result.near_threshold    # positions within 0.1 of the threshold: where a small change of shape could flip the decision
```

**label** puts each item in one of a closed set of outcomes. With a `choice` question the options are the outcomes; with a `score` rubric the levels are, and the score is rounded to the nearest level.

```python
from jephos import label

result = label(tickets, team, backend=backend)
result.outcomes          # "billing" or "technical" per position
result.confidences       # the model's confidence per position
result.uncertain         # positions below 0.5 confidence: the items worth a human look
result.routed            # {"billing": [positions], "technical": [positions]}
```

**rank** orders candidates by how well each answers a question, with one Choice over the whole set. A Choice's probability concentrates on its best few options, so it promises only the best `top` positions (default 10) in `head` and the rest, in input order, in `tail`.

```python
from jephos import rank
from jephos.schema import choice

result = rank(causes, choice("which is the most likely cause of the failure?", {}),
              backend=backend, gate={"any_fits": noul("does any of these actually explain the failure?")})
result.head_items        # best first
result.separation        # top probability over second: how decisive the pick is (None when the runner-up has probability 0)
result.gate              # {"any_fits": 0.9}: whether acting on the ranking is warranted
```

Candidate sets larger than one request holds (255 options for Jev) are ranked in windows of ten, and a final Choice orders the winners.

**group** partitions items into classes you did not name. It judges pairs ("are these the same?") and clusters the answers. Judging every pair is quadratic; pass a `blocker` of your own (any function giving each item's nearest neighbours) and `neighbours=k` to judge only those pairs.

```python
from jephos import group

result = group(reports, noul("do these two reports describe the same problem?"), backend=backend)
result.cluster_items     # lists of items, largest cluster first
result.violations        # judged triples the answers contradict
result.unjudged_pairs    # pairs never judged (blocking, or failures)
```

**search** walks a tree to the right leaf for each item, one Choice per level, with all items descending together. `beam=2` keeps the two best paths alive so one wrong early pick does not lose the item.

```python
from jephos import search

result = search(issues, my_tree, choice("which child fits this issue?", {}), backend=backend, beam=2)
result.leaves            # the leaf node per position
result.paths             # root to leaf
```

`my_tree` is any object with `root()`, `children(node)`, `describe(node)` (the text a Choice option shows) and `is_leaf(node)`; nodes must be hashable.

**minimize** shrinks an input that misbehaves to the part that decides it, by delta debugging with a yes/no question as the oracle. Each round judges every candidate reduction at once.

```python
from jephos import minimize
from jephos.primitives.minimize import LineChunker

result = minimize(log_text, noul("does this log still show the failure?"), LineChunker(), backend=backend)
result.minimal           # the reduced text
result.confirmed         # True when a final round agreed that the result passes and no piece can be removed
```

## 3. Keeping a big run cheap

Defaults are chosen from the benchmarks in [`bench/`](../bench) and cost nothing extra. The knobs that matter at scale:

**Packing.** Every primitive packs many questions into one request (`pack_size`, default 25). On 1,200 abstract-claim pairs, packing 25 or 100 questions per request cut requests from 1,200 to 48 or 12, wall time from 27 s to 1.3 s or 0.7 s and input tokens by about half, and the answers differed from one-per-request by no more than two identical runs differ from each other. Failed packs are retried when the failure is transient and split when one item is bad, so one bad item does not lose a batch.

**Fewer options per judgment.** A Choice over many options repeats every option on every item. If you have a way to propose the likely options for an item (your own embedding or search; jephos ships none), pass it as `shortlist=your_function` to `Label`. On 150 intents, showing each item its 20 nearest options kept 98% of the accuracy at about 18% of the cost.

**Fit a plan on a slice.** `Label.fit` asks the full question on a sample (200 items is a reasonable start), then tries shorter option lists, and keeps the cheapest that stays within `tolerance` (default 0.97) of what the full question would have given, as measured by the model's own probabilities, so it needs no labels:

```python
from jephos import Label

labeler = Label(team_many_options, shortlist=my_nearest_options, shortlist_id="my-embedding-v1")
fitted = labeler.fit(tickets[:200], backend)
fitted.plan.knobs                  # {"options_per_judgment": 80}, or None when no shorter list qualified
fitted.plan.quality_kept           # the estimate
fitted.plan.candidates             # every option count considered, with its estimate and cost
fitted.plan.save("label-plan.json")
result = fitted.run(tickets, backend)   # later: Label(..., plan=Plan.load("label-plan.json"))
```

Two honest cautions from the first measurement. The estimate is conservative: on CLINC150 it chose 80 options where 20 would have kept 98% of the accuracy against gold labels, because it cannot credit a shortlist that removes distracting options and does better than the full question. And it is only as good as the slice, which should come from the same data you will run on. A plan refuses to load against a different question, shortlist fingerprint or model, and a run with a plan sends one question first to check the model before it sends the rest.

**Keeping the plan separate from the class.** A plan is a value, not part of the class: fit it once, save it, and hand it to a fresh class later, in another job or on another machine. Fitting is the only step that spends extra judgments on a reference slice; running with a loaded plan costs only the run.

```python
from jephos import Label, Plan, PlanMismatchError

# Job 1: fit on a slice and keep the plan.
labeler = Label(team_many_options, shortlist=my_nearest_options, shortlist_id="my-embedding-v1")
labeler.fit(tickets[:200], backend).plan.save("label-plan.json")

# Job 2, later: load the plan on its own, look at it, and give it to a new class.
plan = Plan.load("label-plan.json")
plan.knobs                  # {"options_per_judgment": 20}
plan.quality_kept           # 0.98: the estimate, and plan.quality_lower is the bound that selection used
plan.model                  # the model it was fitted on
labeler = Label(team_many_options, shortlist=my_nearest_options, shortlist_id="my-embedding-v1", plan=plan)

result = labeler.run(all_tickets, backend)     # sends the first question alone to check the model, then the rest
result.plan is plan                            # True: the result records the plan it ran under
async for item in labeler.stream(lines, backend): ...    # streams run under the same plan, checked on the first response
```

The class applies the plan's knobs (here `options_per_judgment`), so the same `Label` configuration with a different plan behaves differently and with no plan uses every option. A plan is refused, with `PlanMismatchError`, when the question, the shortlist fingerprint (`shortlist_id`), the model that answers or the primitive differs from what it was fitted on; refitting is the remedy. `labeler.with_plan(plan)` returns a copy of a class carrying another plan, and `Label(..., options_per_judgment=20)` sets the knob by hand without any plan. Every primitive's class accepts `plan=` and applies its own knob (`pack_size` for `Filter`, `neighbours` for `Group`, `beam` for `Search`); today `Label.fit` is the only fit that produces a plan.

`label(..., plan="auto")` fits on the first `fit_on` items and then runs everything. Without a plan the run uses all options and nothing is tuned.

## 4. Checking a reshape against brute force

Brute force here means the same questions with the reshape removed: for `filter` and `label` that is one judgment per request. From the CLI it is `--pack-size 1`. With `examples/tickets_100.txt` (100 distinct tickets):

```bash
$ jephos filter "does this need billing team attention?" examples/tickets_100.txt --pack-size 1 --format text > /dev/null
100 request(s), 100 judgment(s), 29566 in / 2100 out tokens, 2.19s
$ jephos filter "does this need billing team attention?" examples/tickets_100.txt --format text > /dev/null
4 request(s), 100 judgment(s), 4702 in / 1776 out tokens, 0.24s
```

The packed run used a twenty-fifth of the requests, a sixth of the input tokens and a tenth of the time. To see whether it decided the same way, diff what each kept; here both runs kept the same 47 tickets:

```bash
$ jephos filter "does this need billing team attention?" examples/tickets_100.txt --pack-size 1 --grep | sort > brute.txt
$ jephos filter "does this need billing team attention?" examples/tickets_100.txt --grep | sort > packed.txt
$ diff brute.txt packed.txt && echo identical
identical
```

In Python the same comparison is two runs of one class, and the second is the thing to trust only as far as it matches the first:

```python
from jephos import Filter

brute = Filter(is_billing, pack_size=1).run(tickets, backend)
packed = Filter(is_billing, pack_size=25).run(tickets, backend)
flips = sum((a >= 0.5) != (b >= 0.5) for a, b in zip(brute.p_yes, packed.p_yes))   # items whose decision changed
```

Run the brute force twice and compare the two runs with each other as well: the model is not perfectly repeatable, so two identical brute-force runs differ a little, and that difference is the noise floor a reshape should be judged against (the benchmark tables report it). For `rank` the brute force is one judgment per candidate with `Filter`, ordered by P(yes); for `group` it is `Group` with no blocker (every pair); for `label` with a shortlist it is the same `Label` without the shortlist (all options). The CLI covers only `filter`, `label` and `rank`.

## 5. Streaming

`Filter(...).stream(items, backend)` and `Label(...).stream(...)` are async generators that yield each item's result as its judgment completes, so a pipeline can start consuming before the input is exhausted. A failed item is yielded with `kept`/`outcome` set to `None` after the rest. Close the generator with `contextlib.aclosing` if you may stop early, so requests still in flight are cancelled. Items with the same key (by default, the same rendered text) share one judgment, and a stream with a plan checks it against the model that answers first, before yielding anything.

## 6. Your own request layer

jephos separates what it computes from how requests are sent.

- **Write a `Backend`.** One method, `async ask(state, questions)`, returning an `AskResult`. This is the simplest integration and keeps jephos's packing, retries and concurrency.
- **Write an `Executor`.** `async run(round)` and `limits`, if you want to control scheduling yourself.
- **Drive the algorithm yourself.** Every primitive has `run_steps`, a generator that yields rounds of independent questions and receives their answers. `drive_with(steps, send)` runs it with your own `send(round)`, for batch APIs, queues or another SDK. You pack the questions yourself; `Round.pack_size` says how many jephos would send per request, and asks sharing an `Ask.together` value must stay in one request.

```python
from jephos import Label, RoundResult, Usage, drive_with

def send(round_):
    answers = my_service.judge(round_.asks)          # {ask key: Answer}
    return RoundResult(answers=answers, failed=(), usage=Usage(), model="mine")

result = drive_with(Label(team).run_steps(tickets), send)
```

Passing one `BackendExecutor` to several calls makes them share one concurrency limiter, so primitives running at the same time do not each assume the whole rate limit:

```python
from jephos import BackendExecutor
executor = BackendExecutor(backend, journal_path="run.jsonl")   # records every judgment
```

## 7. Command line

`jephos filter`, `jephos label` and `jephos rank` read items from a file or stdin and print one JSON line per result; see the README for examples and `jephos <command> --help` for the flags, including `--max-usd`, `--vendor` and `--dry-run`.

## 8. What is not implemented yet

- Fitting a plan for `filter` (pack size), `group` (neighbours) and `search` (beam): the interfaces exist and raise `NotImplementedError`.
- Warm-up streaming (`stream(..., warmup=n)`, fit on the first items and then continue).
- Resuming an interrupted run from its journal; the journal is written but not read back.
- Pure `pack`/`unpack` helpers for callers who drive `run_steps` themselves and want jephos's packing.
- Repeated judgments of the same candidate in `minimize`, which the noise simulation suggests it needs, and a `JsonChunker`.
- `match` (lining up two sets), which has no implementation or benchmark yet.

## 9. Measured behavior

The benchmarks in [`bench/`](../bench) and their results in section 10.6 of the [design doc](00-DESIGN.md) are the evidence behind the defaults above. They are single-seed runs on one dataset each, and several are on simulated oracles (`minimize`, `search`); treat them as directional.
