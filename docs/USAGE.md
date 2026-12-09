# Using jephos

jephos turns many cheap judgments from a decision model (such as TypeSafe's Jev) into a structure you can act on: a filtered list, labels, a ranking, clusters, a path through a tree, a minimal input. This guide covers installation, each primitive, how to keep a run cheap at scale, and how to plug in your own request layer. Everything here is implemented; what is not is listed at the end.

## 1. Install and connect

```
# jephos is not on PyPI yet; install from the repository (add the `cli` extra for the command line)
uv add "jephos[typesafe] @ git+https://github.com/oallw/jephos"
export TYPESAFE_API_KEY=...
```

A *backend* sends requests to a decision model. `TypeSafeBackend()` uses TypeSafe's SDK and is pinned to an exact Jev version. `DirectHttpBackend(vendor="openrouter", model="<maker>/<model>")` reaches other services that accept the same request body, with the key from `OPENROUTER_API_KEY`; `vendor="subq"` reaches SubQ's decisions API (default model `subq-snap-1.3`, key from `SUBQ_API_KEY`). `CostCappedBackend(backend, max_usd=0.05)` wraps any backend and stops before a request could cross the cap. For tests, `ReplayBackend("fixture.jsonl")` answers from a recorded journal with no network.

Questions are built with `noul` (yes/no, answered as P(yes)), `choice` (pick one of named options) and `score` (an ordered rubric of two to ten levels):

```python
from jephos import choice, noul, score

is_billing = noul("does this need billing team attention?")
team = choice("which team should handle this?", {"billing": "payments, invoices, refunds", "technical": "bugs and errors"})
urgency = score("how urgent is this?", ["can wait", "this week", "today"])
```

## 2. The seven primitives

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

**group** partitions items into classes you did not name. It judges pairs ("are these the same?") and clusters the answers. Judging every pair is quadratic; pass a `blocker` of your own (any function giving each item's nearest neighbours) and `neighbours=k` to judge only those pairs. The answers are clustered with `clustering="local_search"` by default (a deterministic local search on the answered pairs, which copes with unjudged pairs), or `"average"` (average linkage) or `"pivot"` (a single pass in input order, the weakest).

```python
from jephos import group

result = group(reports, noul("do these two reports describe the same problem?"), backend=backend)
result.cluster_items     # lists of items, largest cluster first
result.violations        # judged triples the answers contradict
result.unjudged_pairs    # pairs never judged (blocking, or failures)
```

`violations` is counted exactly while that stays cheap (every pair of about 300 items, or a few thousand items blocked at 50 neighbours, within `EXACT_VIOLATION_WORK`, about 0.75 s). Above that it is estimated from a seeded sample of judged pairs: `result.violations_estimated` is then `True` and `result.violations_stderr` gives the standard error, and the CLI prints it as `violations=~N (estimate, ...)`. `Group(..., violations_work_budget=...)` moves the limit.

**search** walks a tree to the right leaf for each item, one Choice per level, with all items descending together. `beam=2` keeps the two best paths alive so one wrong early pick does not lose the item.

```python
from jephos import search

result = search(issues, my_tree, choice("which child fits this issue?", {}), backend=backend, beam=2)
result.leaves            # the leaf node per position
result.paths             # root to leaf
```

`my_tree` is any object with `root()`, `children(node)`, `describe(node)` (the text a Choice option shows) and `is_leaf(node)`; nodes must be hashable.

**minimize** shrinks an input that misbehaves to the part that decides it, by delta debugging with a yes/no question as the oracle. Each round judges every candidate reduction at once. If the oracle's verdicts are noisy, `votes=3` judges each candidate three times and averages (about three times the judgments; in simulation it restores exact results at 2% wrong verdicts and 5 votes at 5%).

```python
from jephos import minimize
from jephos.primitives.minimize import LineChunker

result = minimize(log_text, noul("does this log still show the failure?"), LineChunker(), backend=backend)
result.minimal           # the reduced text
result.confirmed         # True when a final round agreed that the result passes and no piece can be removed
```

**match** lines up two sets one-to-one: it judges pairs across them and returns the assignment that maximises the total P(match) above the threshold (`assignment="greedy"` and `one_to_one=False` are the alternatives). Left and right items that found no partner are reported. By default every left x right pair is judged; a `CrossBlocker` (your function from the two lists and a count k to each left item's k nearest right candidates) limits that, and `Match.fit` chooses k on a sample of left items.

```python
from jephos import match, noul

result = match(abt, buy, noul("do these two product listings describe the same product?"), backend=backend,
               blocker=nearest, blocker_id="my-embedder", neighbours=5)
result.pairs             # (left position, right position), sorted
result.left_unmatched    # left items that found no partner
```

## 3. Keeping a big run cheap

Defaults are chosen from the benchmarks in [`bench/`](../bench) and cost nothing extra. The knobs that matter at scale:

**Packing.** Every primitive packs many questions into one request (`pack_size`, default 25). On 1,200 abstract-claim pairs, packing 25 or 100 questions per request cut requests from 1,200 to 48 or 12, wall time from 27 s to 1.3 s or 0.7 s and input tokens by about half, and the answers differed from one-per-request by no more than two identical runs differ from each other. That was on Jev: on two other models, which give identical answers when asked twice, packing changed 1.5% to 6% of decisions, so fit the pack size per model (`Filter.fit` keeps one question per request when packing moves answers that a repeat leaves alone). Failed packs are retried when the failure is transient and split when one item is bad, so one bad item does not lose a batch.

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

The class applies the plan's knobs (here `options_per_judgment`), so the same `Label` configuration with a different plan behaves differently and with no plan uses every option. A plan is refused, with `PlanMismatchError`, when the question, the shortlist fingerprint (`shortlist_id`), the model that answers or the primitive differs from what it was fitted on; refitting is the remedy. `labeler.with_plan(plan)` returns a copy of a class carrying another plan, and `Label(..., options_per_judgment=20)` sets the knob by hand without any plan. `Label`, `Filter`, `Group`, `Match` and `Search` accept `plan=` and apply their own knob (`options_per_judgment`, `pack_size`, `neighbours`, `neighbours` and `beam`).

`label(..., plan="auto")` fits on the first `fit_on` items and then runs everything. Without a plan the run uses all options and nothing is tuned.

**Fitting the other primitives.** The same `fit` picks the cheapest setting that keeps the tolerance for the other fittable primitives, each against its own reference and with its own label-free estimate (the table below lists them):

```python
from jephos import Filter, Group, Match, Search

filt = Filter(is_billing).fit(tickets[:200], backend)           # pack size: the largest whose answers move no more than the model's own do when asked twice
grouper = Group(same_problem, blocker=my_blocker).fit(reports, backend)   # neighbours per item; takes ALL items, not a slice
searcher = Search(my_tree, which_child).fit(issues[:200], backend)        # beam: the narrowest that agrees with the widest beam
matcher = Match(same_product, blocker=my_cross_blocker).fit(left_items, right_items, backend)   # neighbours per left item
filt.plan.knobs, grouper.plan.knobs, searcher.plan.knobs         # {"pack_size": 100}, {"neighbours": 6}, {"beam": 2}
```

`plan="auto"` on the one-liners (`filter`, `group`, `search`) does the same on the first items (or all items for `group`) before running. `rank` and `minimize` are not fittable: `rank`'s per-pair reference moves with its own prompt phrasing, so it has no stable target, and `minimize` has no cheaper shape of itself to compare with.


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

Run the brute force twice and compare the two runs with each other as well: the model is not perfectly repeatable, so two identical brute-force runs differ a little, and that difference is the noise floor a reshape should be judged against (the benchmark tables report it). For `rank` the brute force is one judgment per candidate with `Filter`, ordered by P(yes); for `group` it is `Group` with no blocker (every pair); for `label` with a shortlist it is the same `Label` without the shortlist (all options). From the CLI, `--pack-size 1` is the brute force for `filter`, `label`, `group` and `match`.

## 5. Streaming

`Filter(...).stream(items, backend)` and `Label(...).stream(...)` return an async iterator that yields each item's result as its judgment completes, so a pipeline can start consuming before the input is exhausted. A failed item is yielded with `kept`/`outcome` set to `None` after the rest. Close it (or use `contextlib.aclosing`) if you may stop early, so requests still in flight are cancelled. Items with the same key (by default, the same rendered text) share one judgment, and a stream with a plan checks it against the model that answers first, before yielding anything. The returned stream also has `.plan` and `.usage()`.

**Warm-up.** `stream(items, backend, warmup=200)` reads the first 200 items, fits a plan on them, emits those 200 results (marked `shape="reference"`, and not asked again), and continues under the plan:

```python
stream = Filter(is_billing).stream(lines_from_somewhere(), backend, warmup=200, warmup_timeout=30)
async for r in stream:
    print(r.position, r.kept, r.shape)
stream.plan.knobs      # {"pack_size": 100}, once the warm-up fit finished
```

The warm-up is the first items, not a random draw, so on time-ordered input it can misrepresent what follows; it needs at least 20 items (fewer, or a timeout, means the stream runs on defaults with a warning), and `Label` needs a shortlist to fit. Results come out after the whole fit.

## 6. Your own request layer

jephos separates what it computes from how requests are sent.

- **Write a `Backend`.** One method, `async ask(state, questions)`, returning an `AskResult`, plus a `limits` property returning a `Limits` (`max_in_flight`, `max_state_bytes`, `max_options`). This is the simplest integration and keeps jephos's packing, retries and concurrency.
- **Write an `Executor`.** `async run(round)` and `limits`, if you want to control scheduling yourself.
- **Drive the algorithm yourself.** Every primitive has `run_steps`, a generator that yields rounds of independent questions and receives their answers. `drive_with(steps, send)` runs it with your own `send(round)`, for batch APIs, queues or another SDK. `pack(round)` gives the exact requests jephos would have sent (`Round.pack_size` questions each, asks sharing an `Ask.together` value kept in one request) and `unpack(request, ask_result)` turns a response back into answers by ask key; a question missing from a response counts as failed.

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
executor = BackendExecutor(backend, journal_path="run.jsonl")   # records every judgment; add resume=True to answer from it after an interruption
```

## 7. Command line

Every primitive has a command: `jephos filter`, `label`, `rank`, `group`, `match`, `search` and `minimize`. Run `jephos <command> --help` for all flags.

**Input and output**
- Items come from a file or stdin, one per line (one JSON value per line with `--json`).
- Output is one JSON line per result (`--format text` or `tsv` for other layouts). `minimize` prints the reduced text on stdout and a summary on stderr.

**Flags every command shares**
- `--max-usd` stops before spending more than the given amount.
- `--vendor` and `--model` choose the service and model.
- `--dry-run` prints the compiled questions and makes no requests.
- `--strict` exits nonzero if the run did not fully succeed.
- `--journal` appends every answer to a file, and `--resume` reuses the answers already in it instead of asking again.

**Per command**
- `filter`: `--warmup N` fits the pack size on the first N lines of a stream.
- `group`: judges every pair, so it refuses inputs above `--max-pairs` (default 5,000 pairs) until you raise the limit. Blocking needs your own function, so it is Python-only.
- `match`: takes two files (left and right) and judges every pair unless limited by `--max-pairs`, which is checked before `--dry-run`. It prints `left  ->  right  (p_match=...)` lines.
- `search`: takes its tree as a JSON file (`--tree`).
- `minimize`: takes one document.

Real runs on Jev (each under a cent; the two summary lines go to stderr):

```
$ jephos group "are these two messages asking for the same thing?" dup.txt --format text
7 item(s), 21 pair(s) to judge
Reset my password
I can't log in, need a password reset

How do I export my data?
Export all my account data please

Cancel my subscription
Please cancel the subscription on my account

What are your opening hours?

violations=0, unjudged_pairs=0
1 request(s), 21 judgment(s), 1288 in / 372 out tokens, 0.17s

$ jephos match "do these two listings describe the same product?" left.txt right.txt --format text
3 left and 4 right item(s), 12 pair(s) to judge
Apple iPod nano 8GB silver  ->  Apple 8GB iPod nano (Silver)  (p_match=0.96)
Sony Bravia 40 inch LCD TV KDL-40V4100  ->  Sony KDL40V4100 40" Bravia LCD HDTV  (p_match=0.97)
Canon PowerShot SD1100 digital camera  ->  (no match)
unjudged_pairs=0, unmatched_right=["Canon PowerShot SD1100 IS 8MP Digital Elph Camera", "Bose SoundDock Series II"]
1 request(s), 12 judgment(s), 1009 in / 210 out tokens, 0.18s

$ jephos search "which support category does this ticket belong to?" tickets.txt --tree tree.json --format text
I was charged twice for my order, please refund the duplicate  (leaf=billing/refund, path=['billing', 'refund'], confidences=[1.0, 0.99])
I forgot my password and can't sign in  (leaf=account/password reset, path=['account', 'password reset'], confidences=[1.0, 1.0])
2 request(s), 4 judgment(s), 846 in / 134 out tokens, 0.32s

$ jephos minimize "does this log still show the job failure?" log.txt
2026-11-26 10:00:04 ERROR job 17 failed: connection reset by peer
{"confirmed": true, "judgments": 7, "removed": 7, "rounds": 4}
4 request(s), 7 judgment(s), 1605 in / 135 out tokens, 0.69s
```

The `match` example shows a miss: the Canon camera listing was not paired with its plausible partner at the default threshold (0.5), which is why `unmatched_right` lists it. `--match-above` moves that threshold.

## 8. What is not implemented yet

- A `JsonChunker` for `minimize`.
- Refitting a stream after its warm-up, and a random (instead of first-items) warm-up sample.
- Rate-limit feedback: the executor retries on 429 responses but does not yet adapt its concurrency to them.
- `Label.fit` needs a shortlist you supply; jephos ships no retrieval or embedding model.

## 9. Measured behavior

The benchmarks in [`bench/`](../bench) and their results in [`bench/RESULTS.md`](../bench/RESULTS.md) are the evidence behind the defaults above. Most rows are one run per dataset (some have up to five samples), and several are on simulated oracles (`minimize`, `search`); treat them as directional. Known limits:

- The label fit is conservative on CLINC150: at the default tolerance it may pick a more expensive setting than needed, partly because out-of-scope utterances have no right answer to credit; it lands near the cheapest passing setting on Banking77.
- A fit needs a few hundred items from the data you will run on; a sample from another distribution gives a wrong plan, and a 50-item slice picked a setting below the tolerance in about 3% of resamples (label study).
- A `rank` request carries the Choice and its gate questions together, so a failed request loses both.
- `minimize` is fragile when the model's verdicts are noisy; repeated judgments (`votes`) fix this in simulation at two to three times the judgments, and no real model was run on it.
- Warm-up uses the first items of a stream, not a random sample, and emits them after the whole fit.
- Streams and `run` rounds do not share journal lines: a CLI journal cannot resume a one-liner's, and the reverse.
- Packing saves requests and per-request overhead, not question text: every question carries its own copy of the instructions. On Jev that cut input tokens by 48% (SciFact), on d1.2-ultra by 2%.
- `group` counts violations on every call, which grows roughly with the cube of the items when every pair is judged. `match` with optimal assignment slows when one group of edges spans both sets; `assignment="greedy"` does not.

## Appendix: what each fit estimates

| Primitive | Knob | Reference | Estimate |
|---|---|---|---|
| `label` | `options_per_judgment` (needs a shortlist), `pack_size` | all options | a pooled expected-accuracy ratio (`pooled_expected_accuracy_ratio`): both runs' probabilities are pooled into one posterior per item where the shortlist held the reference's pick, and the reference's alone where it did not; the ladder of option counts runs smallest first and stops at the first count whose lower bound reaches the tolerance. |
| `filter` | `pack_size` | `pack_size=1` | decision credit ratio (`decision_credit_ratio`): P(yes) credited when the packed run keeps an item and 1 − P(yes) when it discards it, over the same for the reference's own decisions; a candidate is also refused when it flips more decisions than the model's own repeat run allows (a Wilson upper bound on the repeat's flip rate, plus one item), or when, on the repeated half, it moves P(yes) further from the reference than the repeat did (paired bootstrap lower bound above zero). Drift the model has on its own does not block packing, and a model that repeats itself exactly may pack only if packing changes about two answers at most. When nothing passes, the plan asks one question per request. |
| `group` | `neighbours` (needs a blocker), `pack_size` | judging up to `anchors` sampled items (at most half of all items; default 60) against their neighbours up to rank `max_neighbours` | agreement between clusterings (`clustering_agreement_with_max_neighbours`): the adjusted Rand index, over the anchors, between the clustering from their pairs within rank k and the one from all their pairs within `max_neighbours`; the lower bound is the second lowest of 20 draws of 80% of the anchors. Runs the blocker on all items, not a slice. The reference is the clustering at `max_neighbours`, which is not the truth, pairs beyond it are never audited, and few anchors make the agreement optimistic. The default tolerance is 0.9, not 0.97, because the index is a harsher scale than the other estimates. |
| `match` | `neighbours` (needs a cross-set blocker), `pack_size` | judging sampled left items against their neighbours up to rank `max_neighbours` | the same recall of pairs judged a match (P(match) at or above `match_above`) within `max_neighbours`. |
| `search` | `beam` | the widest beam on a slice | agreement with the widest beam (`agreement_with_widest_beam`), not quality kept: a flat Choice over all leaves is not a usable reference |
| `rank` | none | none: the per-pair reference moves with its own prompt phrasing (by 0.03 to 0.05 nDCG), so it is not a stable target | not fittable |
| `minimize` | none | none | not fittable; noise tolerance is studied in simulation |

Each estimate rests on the reference run's own probabilities, so each is label-free and each can only be as good as that reference. The label estimator was chosen by comparing eleven candidates against the accuracy kept that gold labels reveal, on CLINC150 and Banking77 with three seeds each (`bench/benchmarks/label_estimators.py`, results in `bench/RESULTS.md`): the first one tried, expected accuracy under the reference's probabilities alone, was conservative (it undersold larger option counts by up to 0.04), and estimators that lean on the reshape's own probabilities overestimated small option counts badly, which is the dangerous direction. The pooled estimator is about 0.03 conservative on average and never chose a setting below the tolerance. It does not remove the shortfall on CLINC150, where about 18% of the utterances are out-of-scope and have no right answer for any label-free estimate to credit; on Banking77, which has none, the fit lands at or near the cheapest count that keeps the tolerance. A fit slice of 50 items chose a setting below the tolerance in about 3% of resamples at 0.97, 100 items in about 0.5% and 150 items in about 0% (point estimates, instead of the lower bound, miss more often). The tolerance is relative to the reference's own expected accuracy, which is stricter than accuracy against gold. When no option count passes, the plan keeps every option and says so.

