# Repeat runs

Extra seeds and a second model for the filter-packing and SciFact re-ranking benchmarks.
The primary Jev seed-0 results (1200 pairs, 50 claims) stay in `../filter-packing.json` and `../scifact-rank.json`.
Files here use the same layout plus `model`, `vendor`, `seed`, `price_per_mtok` and an `errors` map (empty means every request succeeded).
The seed picks which claims are sampled; every run used 8 requests in flight.

| File | Model | Seed | Sample | Spend |
| --- | --- | --- | --- | --- |
| `filter-packing.jev-1.14.0.seed1.json` | Jev 1.14.0 (TypeSafe) | 1 | 60 claims, 600 pairs | $0.0497 |
| `filter-packing.jev-1.14.0.seed2.json` | Jev 1.14.0 (TypeSafe) | 2 | 60 claims, 600 pairs | $0.0493 |
| `scifact-rank.jev-1.14.0.seed1.json` | Jev 1.14.0 (TypeSafe) | 1 | 30 claims, N = 10, 50, 100 | $0.1510 |
| `scifact-rank.jev-1.14.0.seed2.json` | Jev 1.14.0 (TypeSafe) | 2 | 30 claims, N = 10, 50, 100 | $0.1482 |
| `filter-packing.liquid-d1.2-ultra.seed1.json` | liquid/d1.2-ultra (OpenRouter) | 1 | 40 claims, 400 pairs | $0.0230 |
| `scifact-rank.liquid-d1.2-ultra.seed1.json` | liquid/d1.2-ultra (OpenRouter) | 1 | 25 claims, N = 10, 50 | $0.0303 |
| `label-fit.liquid-d1.2-ultra.seed1.json` | liquid/d1.2-ultra (OpenRouter) | 1 | CLINC150, fit slice 100, 300 eval items | $0.0344 |
| `group-clinc.liquid-d1.2-ultra.seed0.json` | liquid/d1.2-ultra (OpenRouter) | 0 | CLINC150, 8 intents x 12 utterances = 96 items, 4,560 pairs | $0.0164 |
| `group-clinc.jev-1.14.0.seed1.json` | Jev 1.14.0 (TypeSafe) | 1 | CLINC150, 12 intents x 16 utterances = 192 items, 18,336 pairs | $0.0522 |

Jev total $0.450 (token estimate at $0.042 per million input tokens); OpenRouter total $0.104.

The group files hold local-search clustering under `results` and pivot under `results_pivot` (same pairwise answers). The liquid label run's fit found no neighbour count that held at tolerance 0.97 on the 100-item slice, so its fitted plan is all options (`options_per_judgment` null).

Failures: none; no failed judgments, refusals or vendor errors in any run.
The OpenRouter `cost_usd` values equal input tokens at $0.042 per million, so the service either reported no cost or reported the same figure; the runs do not distinguish the two.
Sample sizes differ from the primary runs and between models (and the liquid runs use only N = 10 and 50 for ranking, so there is no windowed variant), so compare qualitatively.
Reproduce with `bench/run.py run filter-packing` / `bench/run.py run scifact-rank --tier small` plus `-- --seed`, `--vendor`, `--model`, `--claims` / `--queries`, `--ns` (see `bench/run.py list`).

## Fit runs

`bench/benchmarks/filter_fit.py` and `bench/benchmarks/group_fit.py` fit a plan and run it. The primary Jev seed-0 results are `../filter-fit.json` (120 claims, 1,200 evaluation pairs, fit slice the next 20 claims = 200 pairs) and `../group-fit.json` (CLINC150, 12 intents x 16 = 192 items, 60 anchors, max_neighbours 50, tolerance 0.9): Jev $0.0555 and $0.0146. Each file compares with the matching filter-packing / group-clinc file (`vs_hand_set` / `reference`), whose numbers are read rather than asked again.

| File | Model | Seed | Sample | Spend |
| --- | --- | --- | --- | --- |
| `filter-fit.liquid-d1.2-ultra.seed1.json` | liquid/d1.2-ultra (OpenRouter) | 1 | 40 claims, 400 evaluation pairs (same as its filter-packing run), fit slice 10 claims = 100 pairs | $0.0143 |
| `group-fit.liquid-d1.2-ultra.seed0.json` | liquid/d1.2-ultra (OpenRouter) | 0 | CLINC150, 8 intents x 12 = 96 items (same as its group-clinc run), 60 anchors, max_neighbours 30, tolerance 0.9 | $0.0076 |

Fit runs: Jev $0.0833 (including $0.0017 of small smoke runs not kept), OpenRouter $0.0225. Failures: none; no failed judgments, cap trips or vendor errors. The group fits use the estimator that scores the clustering reached with k neighbours against the one at max_neighbours (the earlier pair-recall estimator picked 50 on Jev and 25 on the second model at a tolerance of 0.97 and cost about twice as much). Both now pick 25.
The liquid filter fit chose pack size 100 on a 100-pair slice, but on its 400 evaluation pairs the fitted run flipped 1% of decisions against brute force where the pack-1 repeat flipped none; under the fit's own rule applied to the 400-pair hand-set rows only pack 5 passes. Packing saves only about 2% of tokens on liquid (cost ratio 0.978); the savings are in requests and wall time.

## Further datasets

Live runs added after the fit runs (Jev unless noted): `onet-questions` (6 documents, 288 questions; second model 3 documents, 138 questions), `when2call-pack` (150 tasks; second model 60), `match-amazon-google` (100 Amazon x 1,100 Google, blocked runs only), `match-abtbuy` (the second model's 60 x 100 sample), and `search-newsgroups` (120 posts, 40 for the fit; `../search-newsgroups.json`). The Jev O*NET and When2Call results are `../onet-questions.json` and `../when2call-pack.json`; the rest are in this folder. Spend: Jev about $0.11 for the O*NET, When2Call, Amazon-Google and newsgroups runs and $0.086 for Abt-Buy; OpenRouter $0.030 for Abt-Buy, $0.024 for O*NET and $0.003 for When2Call (about $0.19 in all, under the $0.20 cap). Failures: none.

`group-prompts.*` (four wordings of the group question on the 96-utterance sample, 12 neighbours): Jev $0.0106, OpenRouter $0.0102. The earlier Jev run on that sample is `group-clinc.jev-1.14.0.seed0.json` ($0.0157).
