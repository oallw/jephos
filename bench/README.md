# Benchmarks

These measure jephos's strategies against the naive approach (the **brute force**) on the same model, using public labeled datasets as ground truth. They are not attempts to reproduce published accuracy: the question each one answers is whether the cheaper, reshaped run keeps the brute force's result, and what it saves. The findings are collected in [`RESULTS.md`](RESULTS.md); the raw summaries are in [`results/`](results).

Everything goes through one entry point, `bench/run.py`. With it you can:

- reproduce a committed headline result (`run.py run filter-packing --force`);
- run any benchmark with another model, provider, price, seed or sample size, and repeat it over several seeds (`--iterations N`);
- smoke-test a new model or provider on every benchmark for a few cents before a full run (`run.py all --smoke`);
- compare your model with ours (`run.py report`);
- run the offline analyses from the committed per-item files and journals at no cost;
- update the tables and figures of `RESULTS.md` from the results and check its text against them (`run.py report --write`, `run.py report --check`).

## Setup

```
uv sync --group bench
uv run --group bench python bench/run.py list
```

`list` prints every benchmark with its kind (live, offline, simulation), tiers, prerequisites, estimated cost, smoke size, whether it can be iterated, and the file it writes. No dataset is committed: each script downloads its data on first use (Hugging Face datasets at pinned revisions, the Leipzig entity-matching archives checked against a pinned SHA-256, 20 Newsgroups through scikit-learn) into the usual local caches.

The scripts are meant to be run through `run.py`, which puts `bench/lib`, `bench/benchmarks`, `bench/analysis` and `bench/report` on the import path. `python bench/benchmarks/x.py` on its own fails on the imports; `run.py` prints the full command it executes (with `PYTHONPATH`), so that command can be copied and run by hand.

## Keys and prices

Live benchmarks need `TYPESAFE_API_KEY` for Jev (the default) `SUBQ_API_KEY` with `--vendor subq` (model `subq-snap-1.3` unless `--model` is given), or `OPENROUTER_API_KEY` with `--vendor openrouter --model <id>`. Every script stops before it exceeds its `--max-usd`. The spend cap counts input tokens times `--price-per-mtok` (output tokens are free on Jev), with a default of Jev's $0.042 per million. For any other model, set its real input price: an OpenRouter price is on the model's page. A wrong price makes the cap and the reported cost wrong by the same factor. The service's own cost figure is used when the service reports one.

The benchmarks that shortlist or block by text embedding (`group`, `match`, `label` with a shortlist) download a small `fastembed` model on first use.

The CLINC150 choice, reshape and shortlist benchmarks and the `label-estimators` capture run on Jev only: they journal through a fixed Jev backend, and `run.py` refuses `--vendor`/`--model` for them (`all` skips them).

## Running

```
# one benchmark at the reference tier (the committed Jev headline), printing the plan first
uv run --group bench python bench/run.py run filter-packing --dry-run

# the same with another model at the comparison models' sample size, three iterations (seeds 1, 2, 3)
uv run --group bench python bench/run.py run filter-packing --tier small --iterations 3 \
    --vendor openrouter --model liquid/d1.2-ultra --price-per-mtok 0.042

# script arguments go after --
uv run --group bench python bench/run.py run scifact-rank -- --shuffles 3 --max-usd 0.10

# every live benchmark for one model, in prerequisite order, under one total cap
uv run --group bench python bench/run.py all --tier small --vendor openrouter --model X --price-per-mtok P --max-usd 1.00
```

`run` and `all` first print the plan: each step's command, its result file, and its estimated cost, with the total. Live runs then ask `Proceed? [y/N]`. `--yes` skips the question; without a terminal to ask on, a live run needs `--yes`. `--dry-run` prints the plan and stops. Without `--max-usd`, each script's own default cap applies to its run. With `--max-usd TOTAL`, the total is split across the live runs in proportion to their estimated cost (never more than a script's own default cap) and passed to each as its `--max-usd`, so the caps together never exceed the total. Some benchmarks cap each variant separately (for example `clinc150-reshape` per option count), and their share is divided accordingly.

Tiers:

- `reference` (the default): the arguments that produced the committed Jev headline result. These are mostly each script's defaults, and `tests/test_bench_suite.py` checks them against the metadata in the committed result files.
- `small`: the smaller samples the comparison models were run on (for example `filter-packing --seed 1 --claims 40`, `scifact-rank --seed 1 --queries 25 --ns 10 50`). A benchmark with no smaller recorded run uses `reference`.

Results go where the scripts already put them. The Jev reference run at seed 0 writes the headline file `results/<bench>.json`. Any other model, seed or size writes `results/runs/<bench>.<model>.seed<k>.json`. A live run whose result file already exists is skipped with a note, so committed results are never overwritten by accident; `--force` reruns it.

### Iterations

An iteration is one independent run on one data sample: one seed, one result file. `--iterations N` runs iteration i at seed base + i, where the base is the tier's seed or `--seed` after `--`. Each iteration writes its own file under the usual naming, and the plan multiplies the cost by N. A model's run-to-run noise within one sample (for example `filter-packing`'s second one-question-per-request run) is measured inside each iteration, as before. Benchmarks that write one fixed file (the CLINC150 Jev-only runs, the offline analyses and the simulations) have no independent iterations, and `--iterations` is refused for them. `run.py report` lists how many iterations each benchmark and model has. Where there are several, it gives the spread of the brute-force score and how many of them each reshape stays within 3% of.

### Smoke tests

`--smoke` runs each benchmark on a tiny sample set in the registry (a few claims, a dozen items, one document). `--limit N` sets the primary sample size directly. The registry maps N onto every dependent argument, for example N claims with a fit slice of N/2, and prunes pack sizes, neighbour counts and ladders to what makes sense at that size. A whole `run.py all --smoke` is estimated at about $0.05 on Jev pricing; the plan prints the estimate per benchmark and in total.

```
uv run --group bench python bench/run.py all --smoke --vendor openrouter --model X --price-per-mtok P --yes
```

Smoke and `--limit` runs write their results under `bench/.smoke/results` and their journals under `bench/.smoke/cache` (both git-ignored), and `limit` is added to each summary they write. They never touch `bench/results` or the shared journals, and `run.py report` never reads them. Offline analyses take `--limit` where they have a size argument (bootstrap resamples, shuffled orders, trials); `list` notes where it is ignored. The `label-estimators` capture has a fixed sample and no smoke mode.

## Prerequisites and journals

Raw judgments are journaled under `bench/.cache` (git-ignored), keyed by question digest, so a rerun costs nothing and an interrupted or capped run resumes where it stopped. Delete a journal to ask the model again. Some benchmarks build on what another one saved, and `run.py` refuses to start one whose inputs are missing, naming the benchmark to run first:

| Benchmark | Needs |
| --- | --- |
| `clinc150-reshape` | `clinc150-choice` (its brute-force journal `.cache/clinc150-base.jsonl`) |
| `clinc150-shortlist` | `clinc150-choice` (`results/clinc150-choice.json`, for the reference row) |
| `label-estimators` (capture) | `clinc150-choice` (`.cache/clinc150-base.jsonl`, to estimate tokens) |
| `filter-fit` | `filter-packing` at the same model, seed and size |
| `group-fit` | `group-clinc` at the same model, seed and size |
| `packing-paired` | `filter-packing` runs with per-item sidecars for the model |
| `paired-label` | journals of `clinc150-choice`, `clinc150-reshape`, `clinc150-shortlist` and `label-estimators` |
| `label-estimators-analyze` | `label-estimators` capture (`.cache/label-estimators-raw.json.gz`) |
| `group-clustering` | `group-clinc` reference (`.cache/group-clinc-pairs.json`) |
| `group-fit-offline` | `group-clinc` pairs for Jev seeds 0 and 1, liquid/d1.2-ultra seed 0 and subq-snap-1.3 seeds 0 to 4 |
| `group-composition-offline` | the same saved `group-clinc` pairs |

`all` orders its steps so that a prerequisite runs first. `paired-label` runs offline and needs CLINC150 and the embedding model already in the local caches.

Per-item answers (every pair's P(yes) in every `filter-packing` run) are kept next to the result as a compact gzip sidecar, `<result>.items.json.gz`, so the result files stay small. `packing-paired` reads the sidecars, so the paired analysis can be rerun from the committed files with no key and no cost:

```
uv run --group bench python bench/run.py run packing-paired --model liquid/d1.2-ultra
```

## Cost

Estimated USD per run at Jev pricing ($0.042 per million input tokens, its listed price in late 2026), from the `spent_usd_estimate` of the committed results. Small-tier estimates come from the comparison models' runs, converted to that price; another model's tokenizer may count differently, and `run.py` scales by `--price-per-mtok` when it is given.

| Benchmark | Reference | Small | Smoke |
| --- | --- | --- | --- |
| clinc150-choice (Jev only) | $0.337 | - | $0.002 |
| clinc150-reshape (Jev only) | $0.085 | - | $0.002 |
| clinc150-shortlist (Jev only) | $0.099 | - | $0.001 |
| label-estimators (Jev only) | unknown (printed by `capture --dry-run`) | - | - |
| filter-packing | $0.099 | $0.035 | $0.003 |
| filter-fit | $0.056 | $0.014 | $0.002 |
| label-fit | $0.105 | $0.034 | $0.005 |
| label-order | $0.059 | $0.059 | $0.002 |
| scifact-rank | $0.248 | $0.030 | $0.015 |
| rank-order (per seed) | $0.248 | - | $0.015 |
| group-clinc | $0.054 | $0.016 | < $0.001 |
| group-criteria | $0.127 | $0.043 | < $0.001 |
| group-fit | $0.015 | $0.008 | < $0.001 |
| group-prompts | $0.011 | - | < $0.001 |
| match-abtbuy | $0.086 | $0.030 | < $0.001 |
| match-amazon-google | $0.016 | $0.044 | < $0.001 |
| onet-questions | $0.056 | $0.024 | $0.009 |
| when2call-pack | $0.011 | $0.003 | < $0.001 |
| search-newsgroups | $0.026 | - | $0.003 |
| wording-checks | $0.019 | - | $0.002 |

The live reference tier comes to about $1.75 in all. The offline analyses and the simulations cost nothing.

The order benchmarks' measured costs, as recorded in their result files (d1.2-ultra at Jev's $0.042 per million, pplx-decider-v1.2 at its own $0.02): `label-order` $0.059 on Jev, $0.033 on liquid/d1.2-ultra and $0.020 on perplexity/pplx-decider-v1.2. `rank-order` at 50 claims and 2 shuffles cost about $0.087 per seed on pplx-decider-v1.2, and $0.17 and $0.13 per seed on d1.2-ultra. Its reference tier (50 claims, 1 repeat, 3 shuffles) is an estimate scaled from the Jev run, and is too expensive for Jev under a small API budget cap: the committed Jev runs used the first 20 claims and one shuffle, about $0.06 per seed:

```
uv run --group bench python bench/run.py run rank-order --iterations 2 -- --queries 20 --shuffles 1
```

Those committed files sit at the tier's result paths, so either command skips them; `--force` re-runs and overwrites them. The plan's cost estimate does not scale with arguments after `--`.

## Comparing with ours

```
uv run --group bench python bench/run.py report [--model SUBSTRING]
```

For every model with results under `bench/results` (yours included, once you have run something), this prints one row per primitive and dataset: the brute force's score, the cheapest reshape that keeps 97% of it, that reshape's score, and the token saving. A list of iterations per benchmark and model follows.

## The root README example

`pairs_scifact_1200.txt` in the root README's `jephos filter` example is the benchmark's SciFact (claim, abstract) pairs, one per line. From the repository root, this writes it, and `pairs_scifact_1200.txt.gold` with the relevance labels:

```sh
PYTHONPATH=bench/lib:bench/benchmarks uv run --group bench python bench/export_scifact_pairs.py
```

## Updating RESULTS.md

`RESULTS.md` is a hand-written document with generated tables in it. Each table computed from the result files, and the Contents list, sits between two HTML comments, `<!-- generated: NAME -->` and `<!-- /generated: NAME -->`; `report/report.py` has one builder per NAME (its `BLOCKS` registry). Everything outside those markers is prose: edit it by hand like any markdown file, and never edit inside a block, since the next write replaces it. The 2.1 benchmarks table, the Sources list, the Discussion and Future work are prose too.

```
uv run --group bench python bench/run.py report --write   # redraw figures/, rewrite the blocks
uv run --group bench python bench/run.py report --check   # writes nothing; exit 1 on (a), (b), (c), (e) or (f)
uv run --group bench python bench/run.py report --check --no-figures   # the same without (f): under a second instead of about 5 s
```

`--write` rewrites only the blocks and prints which ones changed; it refuses a page with a marker that has no builder, a builder that has no marker, or an unclosed or repeated marker. `--check` reports (a) blocks that no longer match the results (`--write` was not run), (b) links and Contents entries that do not resolve, (c) "section X.Y" references to a heading that does not exist, (d) numbers in the prose that appear neither in a block nor in any result file, rounded to the precision the prose writes, (e) figures the page shows that are missing, or tracked figures it does not show, and (f) figures that are stale: it draws every figure from `results/` into a temporary directory and lists, by name, each PNG whose SHA-256 differs from the committed copy in `figures/` or that `figures/` lacks (the fix is `--write`, which redraws them in place). The drawing is byte-for-byte repeatable on one machine, but depends on the installed fonts, so on a machine with other fonts every figure can show as stale; `--no-figures` skips (f), and `--results` skips it too, since the figures always come from `results/`. `--results DIR` and `--file PAGE` build from a copy of the results or write a copy of the page (the figures are then not redrawn), to see what a change would do.

After new results, run `--write` and then `--check`, and review the prose against the blocks that changed. For a person or an agent doing that review:

1. Read the list of blocks `--write` reported as changed. For each, read the prose of the section it sits in (the paragraphs before and after the block, usually a **Result.** paragraph) and the Summary, Model comparison and Discussion sentences that quote the same benchmark, and update every number, comparison word ("above", "within", "no more than") and conclusion that the new table contradicts. Prose numbers are frozen when written, so nothing updates them for you.
2. Go through the (d) list. Each entry is a number in the prose that no table or result file contains: a derived figure (a ratio such as "16x", a saving such as "48% fewer", a break-even count), a constant (255 options per question), or a stale number. Recompute each derived figure from the blocks and fix the stale ones. The list cannot catch a stale number that happens to equal some other value in the results (small whole numbers almost always do), so step 1 is the real review and (d) a safety net.
3. Fix whatever (a), (b), (c), (e) or (f) report (for stale figures, run `--write`), and run `--check` again until it exits 0.

## Layout

| Folder | What is in it |
| --- | --- |
| `run.py`, `suite.py` | The entry point and the registry it reads: tiers, prerequisites, costs, smoke sizes. |
| `lib/` | Shared helpers: result paths and model options (`runs.py`, `paths.py`), resumable journaled runs (`common.py`), metrics, the paired bootstrap (`paired.py`), iteration summaries, dataset loaders (`banking77.py`, `entity_match.py`). |
| `benchmarks/` | Live benchmarks: each asks a model and writes one result. |
| `analysis/` | Offline analyses of saved results and journals, plus the simulations (`scaling`, `minimize_sim`, `search_sim`). |
| `report/` | The tables of `RESULTS.md` and the checks on it (`report.py`, `blocks.py`), and the figures (`plots.py`, `pareto_data.py`, `theme.py`). |
| `results/` | Committed result summaries; `results/runs/` holds extra seeds and other models, with per-item sidecars. |
| `figures/` | The figures embedded in `RESULTS.md`. |
| `.cache/`, `.smoke/` | Journals and downloads; smoke-run output (both git-ignored). |
