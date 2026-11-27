# Benchmarks

These measure jephos's strategies against the naive approach on the same model, using public labeled datasets as ground truth. They are not attempts to reproduce published accuracy. The goal is to find sane defaults for the knobs (pack size, thresholds, abstention and escalation cutoffs, option counts) and to see which of them should be fitted per run instead of fixed.

No dataset is committed. Each script downloads its data from Hugging Face at a pinned revision into the library's cache, and raw judgments are journaled under `bench/.cache` (git-ignored) so a rerun costs nothing. Delete the journal to re-ask the model. Small result summaries under `bench/results` are committed.

```
uv run --group bench python bench/clinc150_choice.py
```

Scripts need `TYPESAFE_API_KEY` and stop before exceeding `--max-usd`.

| Script | Question |
|---|---|
| [`clinc150_choice.py`](clinc150_choice.py) | One Choice over 150 options: accuracy and cost, option-order sensitivity, does an abstention threshold fitted on a small sample transfer? |
| [`clinc150_shortlist.py`](clinc150_shortlist.py) | Reference point only (it needs labeled training data): a trained classifier proposes the top k options and Jev picks among them. |
| [`clinc150_reshape.py`](clinc150_reshape.py) | Label-free option reduction (nearest options by text embedding) against the 150-option brute force: cost, accuracy kept, agreement by confidence band; accuracy as the option count grows. |
| [`scifact_rank.py`](scifact_rank.py) | Re-ranking BM25's top-N for a claim: one Noul per pair, one Choice over N, and windowed Choice, at N = 10, 50, 100. |
| [`label_fit.py`](label_fit.py) | `Label.fit` on CLINC150: how well does the label-free quality estimate predict what each option count really keeps, and what does it choose? |
| [`filter_packing.py`](filter_packing.py) | `Filter` on SciFact pairs: drift of packed answers from one-question-per-request, against the model's own run-to-run noise, and what packing saves. |
| [`group_clinc.py`](group_clinc.py) | `Group` on CLINC150 utterances: adjusted Rand index against the intent partition for all pairs and for several embedding-neighbour counts, with pairs judged and cost. |
| [`minimize_sim.py`](minimize_sim.py) | `Minimize` against a simulated noisy oracle, compared with sequential delta debugging: judgments, sequential steps, exactness and confirmation. No API key. |
| [`match_abtbuy.py`](match_abtbuy.py) | `Match` on Abt-Buy or Amazon-Google product listings: all pairs against the k nearest candidates and the fitted plan; precision, recall, F1, cost. |
| [`onet_questions.py`](onet_questions.py) | Packing many questions about one document (EvalSafe O*NET): how far packed answers drift from one question per request. |
| [`when2call_pack.py`](when2call_pack.py) | Packing independent four-way choice tasks (When2Call): drift, accuracy and what packing saves. |
| [`search_newsgroups.py`](search_newsgroups.py) | `Search` on a real two-level hierarchy (20 Newsgroups) against one flat Choice over all groups, with the fitted beam. |
| [`search_sim.py`](search_sim.py) | `Search` against a simulated chooser on a 512-leaf tree: leaf accuracy and cost by beam width and error rate. No API key. |

Result summaries are in [`results/`](results), and [`RESULTS.md`](RESULTS.md) collects them into one table per primitive (brute force against the reshapes, with and without a plan, by score, requests, cost and time); `uv run python bench/report.py` rebuilds it. The headline findings and caveats are in the design doc's calibration section.
