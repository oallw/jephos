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
| [`scifact_rank.py`](scifact_rank.py) | Re-ranking BM25's top-N for a claim: one Noul per pair, one Choice over N, and windowed Choice, at N = 10, 20, 50. |

Result summaries are in [`results/`](results). The headline findings and caveats are in the design doc's calibration section.
