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
Reproduce with `bench/filter_packing.py` / `bench/scifact_rank.py` and `--seed`, `--vendor`, `--model`, `--claims` / `--queries`, `--ns`.
