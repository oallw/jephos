# Measured results

## Contents

<!-- generated: contents -->

- [1. Summary](#1-summary)
- [2. Methodology](#2-methodology)
  - [2.1 Benchmarks and datasets](#21-benchmarks-and-datasets)
  - [2.2 Models and cost](#22-models-and-cost)
  - [2.3 Metrics, the brute force and the tolerance](#23-metrics-the-brute-force-and-the-tolerance)
  - [2.4 Iterations and how far to trust the numbers](#24-iterations-and-how-far-to-trust-the-numbers)
  - [2.5 Reproducing](#25-reproducing)
- [3. Model comparison](#3-model-comparison)
  - [3.1 jev-1.14.0](#31-jev-1140)
  - [3.2 liquid/d1.2-ultra](#32-liquidd12-ultra)
  - [3.3 perplexity/pplx-decider-v1.2](#33-perplexitypplx-decider-v12)
  - [3.4 subq-snap-1.3](#34-subq-snap-13)
- [4. Results by primitive](#4-results-by-primitive)
  - [4.1 filter: does packing questions into fewer requests change the answers?](#41-filter-does-packing-questions-into-fewer-requests-change-the-answers)
    - [4.1.1 Pooled, paired runs](#411-pooled-paired-runs)
  - [4.2 label: can each item be shown fewer options?](#42-label-can-each-item-be-shown-fewer-options)
    - [4.2.1 Paired comparison with the all-options run](#421-paired-comparison-with-the-all-options-run)
  - [4.3 rank: can one question put all the candidates in order?](#43-rank-can-one-question-put-all-the-candidates-in-order)
    - [4.3.1 Does the order of the candidates matter?](#431-does-the-order-of-the-candidates-matter)
  - [4.4 group: can pairs be skipped?](#44-group-can-pairs-be-skipped)
    - [4.4.1 With the improved question](#441-with-the-improved-question)
  - [4.5 match: can two lists be lined up without judging every pair?](#45-match-can-two-lists-be-lined-up-without-judging-every-pair)
  - [4.6 minimize: can an input be shrunk with fewer rounds? (simulated)](#46-minimize-can-an-input-be-shrunk-with-fewer-rounds-simulated)
  - [4.7 search: how wide a beam does a tree walk need? (simulated)](#47-search-how-wide-a-beam-does-a-tree-walk-need-simulated)
  - [4.8 More datasets](#48-more-datasets)
    - [4.8.1 Many questions about one document (EvalSafe O*NET)](#481-many-questions-about-one-document-evalsafe-onet)
    - [4.8.2 Independent tasks (When2Call)](#482-independent-tasks-when2call)
    - [4.8.3 A harder match (Amazon-Google)](#483-a-harder-match-amazon-google)
    - [4.8.4 A real hierarchy (20 Newsgroups)](#484-a-real-hierarchy-20-newsgroups)
    - [4.8.5 Does the wording of the question matter? (group)](#485-does-the-wording-of-the-question-matter-group)
    - [4.8.6 Does the wording matter for filter and match?](#486-does-the-wording-matter-for-filter-and-match)
    - [4.8.7 Not run](#487-not-run)
  - [4.9 How much do these numbers move?](#49-how-much-do-these-numbers-move)
    - [4.9.1 Repeating the group runs](#491-repeating-the-group-runs)
    - [4.9.2 Sampling error of the proportions](#492-sampling-error-of-the-proportions)
    - [4.9.3 What would tighten this](#493-what-would-tighten-this)
    - [4.9.4 Scaling](#494-scaling)
- [5. Discussion](#5-discussion)
- [6. Future work](#6-future-work)

<!-- /generated: contents -->

## 1. Summary

jephos works with *decision models*: small, fast models that answer a short question (yes or no, pick one of N) with a probability instead of writing text, for a few thousandths of a cent per judgment. Run over a large dataset, the naive way of using them gets expensive or slow: one request per item, every option shown to every item, every pair of items compared. jephos changes how the questions are sent (several to a request, fewer options per question, fewer pairs, a smarter search) so that the results stay close to the naive run, which these pages call the **brute force**, at lower cost and in less time. The question this page answers: **did the cheaper run give nearly the same result?** Each section sets one brute force beside the reshapes of it, with the quality score, the requests, tokens, cost and time.

![Jev (jev-1.14.0). Every primitive on one model: absolute score against ground truth against total input tokens. Each ringed marker is a brute force; each arrow goes to the cheapest reshape that keeps 97% of its score, labelled with its setting. Moving left without dropping is the aim.](figures/pareto_jev.png)

*Jev (jev-1.14.0). Every primitive on one model: absolute score against ground truth against total input tokens. Each ringed marker is a brute force; each arrow goes to the cheapest reshape that keeps 97% of its score, labelled with its setting. Moving left without dropping is the aim.*

<!-- generated: summary-table -->

| What is reshaped | Did it match the brute force? | What it saved |
|---|---|---|
| `filter`: pack questions into fewer requests | Yes: AUROC 0.957 vs 0.956; changed decisions 0.58% vs 0.75% between two identical brute-force runs (on Jev; d1.2-ultra and pplx-decider-v1.2 change more answers than their own noise, so check it per model) | 100x fewer requests, 48% fewer tokens, 38x faster |
| `label`: show fewer options | Accuracy kept at 20 options (0.898 vs 0.914), but 14% of the picks differ from the brute force's (a repeat of the brute force changes about 1%); the automatic plan is more cautious than needed on CLINC | 82% cheaper (same request count) |
| `rank`: one question over all candidates | Yes, no measurable loss: 0.772 vs 0.740 nDCG@10 at N=100 (interval includes 0); windows: no gain | 4x fewer requests, 17% cheaper, 2.5x faster |
| `group`: judge only near neighbours | With the improved question, yes on 3 of 3 Jev samples: 6 neighbours score 0.971 vs 0.960, 0.964 vs 0.975, 0.994 vs 1.000 ARI against all pairs. With the plain wording the brute force itself is weak (0.571), which is why section 4.4 looks different ([4.4.1](#441-with-the-improved-question), [4.8.5](#485-does-the-wording-of-the-question-matter-group)) | 4.2% of the pairs, 23x fewer requests |
| `match`: judge only near candidates | Yes: F1 0.947 vs 0.958 at 300 of 20,000 pairs (an easy benchmark) | 1.5% of the pairs, 67x fewer requests |
| `minimize`: batch the candidates (simulated) | Yes with a perfect judge; with noisy verdicts it needs repeated judgments | With a perfect judge: 30% fewer judgments and about 6x fewer sequential steps; with repeated judgments (3 votes) it uses about 2 to 4 times the baseline's judgments |
| `search`: beam (simulated) | Not measurable against a brute force on a large tree; on a small real tree (20 Newsgroups, section 4.8.4) the flat Choice beat the tree walk; within the simulation a beam of 2 repairs most early errors | Costs 1.7x the judgments of beam 1 and finds the leaf 6 points more often (5% error) |

<!-- /generated: summary-table -->

How these numbers were produced and how far to trust them is in [Methodology](#2-methodology); [Model comparison](#3-model-comparison) repeats this figure and gives the same comparison for all four models; sections 4.1 to 4.9 ([Results by primitive](#4-results-by-primitive)) give the details for each primitive.

## 2. Methodology

### 2.1 Benchmarks and datasets

Every benchmark uses public data with gold labels, at a scale where the brute force is affordable and can be computed at all, so that each reshape is compared with the run it replaces. The exceptions are named in the table: `minimize` and `search` are simulated and `search` has no brute force, the larger Amazon-Google sample and the wording studies are scored against the gold labels only, and O*NET's reference answers are model-made. Sample sizes are those of the reference run on jev-1.14.0.

| Section | Primitive | Dataset and task | Brute force | What is reshaped | Sample (reference run) | Metric |
|---|---|---|---|---|---|---|
| 4.1 | `filter` | SciFact (claim, abstract) pairs: "does this abstract bear on the claim?" | one question per request | questions per request | 1,200 pairs (99 relevant) | AUROC; flip rate against a repeat of the brute force |
| 4.2 | `label` | CLINC150 (150 intents plus out-of-scope): "which intent is this?" | all 150 options | options per utterance (embedding shortlist), by hand or by `Label.fit` | 600 utterances, fit on 200 others | accuracy on the in-scope utterances |
| 4.3 | `rank` | SciFact claims with BM25's top N abstracts: put the relevant ones first | one yes/no judgment per (claim, abstract) | one Choice over all N; windows of ten and a final Choice | 50 claims, N = 10, 50, 100 | nDCG@10 |
| 4.4 | `group` | CLINC150 utterances: recover the intents without being told them | judge every pair | judge only each item's k nearest neighbours by embedding | 192 utterances, 12 intents (18,336 pairs) | ARI |
| 4.5 | `match` | Abt-Buy product listings, lined up one-to-one | judge all pairs | judge only each left record's k nearest right records by embedding, or `Match.fit` | 100 x 200 (20,000 pairs) | F1 (precision, recall) |
| 4.6 | `minimize` (simulated) | an input of n lines of which two matter; a simulated judge with noise | classic sequential delta debugging (baseline) | every candidate reduction of a round asked together, optionally with votes | 64, 256, 1024 lines, 50 trials each | share of trials ending on exactly the two lines; judgments; sequential steps |
| 4.7 | `search` (simulated) | a tree of 512 leaves; a simulated chooser at each node | none (512 leaves do not fit one question) | the beam | 400 items | leaf accuracy; judgments per item |
| 4.8.1 | `filter` | EvalSafe O*NET: 50 yes/no, ordinal and choice questions per synthetic document | one question per request | questions per request | 6 documents (288 questions) | share of answers that differ from the brute force; agreement with a model-made reference |
| 4.8.2 | `label` | When2Call: pick the kind of reply to a request with tools on offer (four-way Choice) | one task per request | tasks per request | 150 tasks | accuracy; share of answers that differ from the brute force |
| 4.8.3 | `match` | Amazon-Google product listings, lined up one-to-one | judge all pairs (on the smaller sample only) | judge only each left record's k nearest right records, or `Match.fit` | 100 x 1100 against the gold matches; 100 x 300 with the brute force | F1 (precision, recall) |
| 4.8.4 | `search` | 20 Newsgroups posts routed to 19 groups under five topics | one Choice over all 19 groups (the reference) | a tree walk, topic then group, with a beam | 120 posts | group accuracy |
| 4.8.5 | `group` | CLINC150 utterances, four wordings of the question | none (the wordings are compared with each other) | the wording, at 12 nearest neighbours | 96 utterances, 8 intents (659 pairs) | ARI |
| 4.8.6 | `filter`, `match` | SciFact and Abt-Buy, three wordings each | none (the wordings are compared with each other) | the wording | 40 SciFact claims (400 pairs); Abt-Buy 60 x 100 | AUROC; F1 |

Sources:

- **SciFact:** Hugging Face [BeIR/scifact](https://huggingface.co/datasets/BeIR/scifact) and [BeIR/scifact-qrels](https://huggingface.co/datasets/BeIR/scifact-qrels) (pinned revisions; CC BY-SA 4.0 per the dataset tag); paper: Wadden et al., [Fact or Fiction: Verifying Scientific Claims](https://aclanthology.org/2020.emnlp-main.609/), EMNLP 2020; [allenai/scifact](https://github.com/allenai/scifact) on GitHub (its [licence file](https://github.com/allenai/scifact/blob/master/LICENSE.md): claims and annotations CC BY 4.0, abstracts ODC-By 1.0, code Apache-2.0); BEIR: Thakur et al., [BEIR: A Heterogenous Benchmark for Zero-shot Evaluation of Information Retrieval Models](https://arxiv.org/abs/2104.08663), NeurIPS 2021 Datasets and Benchmarks; [beir-cellar/beir](https://github.com/beir-cellar/beir) (Apache-2.0).
- **CLINC150:** Hugging Face [clinc/clinc_oos](https://huggingface.co/datasets/clinc/clinc_oos), config `plus` (pinned revision; CC BY 3.0 per the dataset tag); paper: Larson et al., [An Evaluation Dataset for Intent Classification and Out-of-Scope Prediction](https://aclanthology.org/D19-1131/), EMNLP-IJCNLP 2019; [clinc/oos-eval](https://github.com/clinc/oos-eval) on GitHub (CC BY 3.0 per its [licence file](https://github.com/clinc/oos-eval/blob/master/LICENSE)).
- **Banking77:** Hugging Face [PolyAI/banking77](https://huggingface.co/datasets/PolyAI/banking77) (pinned revision; CC BY 4.0); paper: Casanueva et al., [Efficient Intent Detection with Dual Sentence Encoders](https://aclanthology.org/2020.nlp4convai-1.5/), NLP4ConvAI 2020; [PolyAI-LDN/task-specific-datasets](https://github.com/PolyAI-LDN/task-specific-datasets) on GitHub.
- **Abt-Buy and Amazon-Google:** the Leipzig database group's [Benchmark datasets for entity resolution](https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution) (CC BY 4.0); the archives `Abt-Buy.zip` and `Amazon-GoogleProducts.zip` are checked against a pinned SHA-256; paper: Köpcke, Thor and Rahm, [Evaluation of entity resolution approaches on real-world match problems](https://vldb.org/pvldb/vol3/E04.pdf), PVLDB 3(1), 2010.
- **EvalSafe O*NET:** Hugging Face [typesafeAI/evalsafe-onet](https://huggingface.co/datasets/typesafeAI/evalsafe-onet) (Apache-2.0).
- **When2Call:** Hugging Face [nvidia/When2Call](https://huggingface.co/datasets/nvidia/When2Call), config `test`, split `mcq` (CC BY 4.0 per the dataset tag); paper: Ross et al., [When2Call: When (not) to Call Tools](https://aclanthology.org/2025.naacl-long.174/), NAACL 2025; [NVIDIA/When2Call](https://github.com/NVIDIA/When2Call) on GitHub.
- **20 Newsgroups:** loaded with scikit-learn's [fetch_20newsgroups](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html) (test split, headers, footers and quotes removed); the CMU Text Learning Group's [data archive page](https://www.cs.cmu.edu/afs/cs/project/theo-20/www/data/news20.html) says the collection was assembled by Ken Lang and states no licence.
- **Embedding model:** the shortlists and blockers use [BAAI/bge-small-en-v1.5](https://huggingface.co/BAAI/bge-small-en-v1.5) (MIT per its model card), run locally through [fastembed](https://github.com/qdrant/fastembed) (Apache-2.0).

### 2.2 Models and cost

Every live benchmark ran on jev-1.14.0 in late 2026; three comparison models ran for part of the benchmarks: liquid/d1.2-ultra and perplexity/pplx-decider-v1.2 through OpenRouter, and subq-snap-1.3 through SubQ's own API. Cost is input tokens at the model's price (Jev: $0.042 per million; output is free). The cost columns of d1.2-ultra apply Jev's price to its token counts, so they show token savings, not its real bill; pplx-decider-v1.2's use its own price ($0.02 per million input tokens, output $0); subq-snap-1.3's apply Jev's price to its token counts, since SubQ listed its price as free when these runs were made. The comparison models ran on smaller samples, given in each section. All three comparison models give identical answers when the same questions are asked twice (no decision flips between two identical runs, section 4.1.1; in the option-order runs every repeat was identical too, except one d1.2-ultra `label` pick in 300, sections 4.2.1 and 4.3.1), where Jev's own repeat changed 0.75% of the filter decisions (section 4.1); a comparison that uses a repeat run as its noise yardstick therefore has a yardstick of zero on those three models.

### 2.3 Metrics, the brute force and the tolerance

- **Brute force** is named in each section: it is the run with no reshaping, so its score is what the cheaper rows are compared with. In `filter` it is one question per request; elsewhere the questions are still packed, so only the thing being studied differs.
- **Arrows** after a column name say which way is better (↑ higher, ↓ lower).
- **★** marks the best row that is not the brute force: the cheapest one that stays within 3% of the brute force's score (and, where an interval or a repeat run exists, is not significantly worse). When no row qualifies, no row is marked. The ★ rows for O*NET and When2Call packing on d1.2-ultra, pplx-decider-v1.2 and subq-snap-1.3 rest on the score alone, and those runs changed far more answers than their repeats did (section 5); the same holds for `label` (see its *Agrees with all options* column).
- **Noise.** The model is not perfectly repeatable: asking the same questions twice gives slightly different probabilities. Where a brute force was run twice, the difference between the two is the yardstick for any other difference.
- **Cost** is input tokens at the model's price (Jev: $0.042 per million; output is free; the comparison models' prices are in [Models and cost](#22-models-and-cost)). **Wall time** is the whole batch with 8 requests in flight, so it is comparable only inside one table.

### 2.4 Iterations and how far to trust the numbers

**How far to trust this.** Every live result is one run on one sample (some have extra seeds below) with one model, jev-1.14.0, plus three comparison models for part of the benchmarks: liquid/d1.2-ultra and perplexity/pplx-decider-v1.2 through OpenRouter, and subq-snap-1.3 through SubQ's own API. `minimize` and `search` use simulated models. Where an interval is shown, read it: a difference whose interval includes 0 is not a difference these data can show. Several comparisons are also run as pooled or paired tests on the same items (packing in section 4.1.1, label in 4.2.1, rank's option order in 4.3.1), which are much sharper than comparing two intervals.

**Iterations.** Every headline row is one iteration: one data sample (one seed) and one run. The exceptions are where a section lists extra samples: filter packing pools four Jev samples in section 4.1.1 and three samples each for d1.2-ultra and pplx-decider-v1.2; rank at N=100 has three Jev samples; group with the improved question has three Jev samples (section 4.4.1); the label paired analysis (section 4.2.1) re-analyses one journaled run rather than adding samples. The option-order runs are a single iteration on each sample they use (label: one sample, seed 0, 300 utterances; rank: seeds 11 and 12), and the Jev rank sample is only the first 20 claims of each seed because of a hard cap on the API budget (section 4.3.1). The model's own run-to-run noise is measured separately, by repeating the brute force inside a run. `bench/run.py run NAME --iterations N` (or `bench/run.py all --iterations N`) runs more iterations, each on its own seed and sample, so these numbers can be re-checked with more robust statistics. The benchmarks and models with more than one iteration so far (brute-force score over the iterations, and in how many of them each reshape stays within 3% of that iteration's brute force); every other benchmark and model has one:

<!-- generated: iterations -->

| Benchmark | Model | Sample | Iterations | Brute force mean [min, max] | Within 3% of the brute force |
|---|---|---|---|---|---|
| `filter-packing` | jev-1.14.0 | 1200 pairs | 4 (seeds 0, 11, 12, 13) | 0.945 [0.931, 0.956] | 5 per request 4/4, 25 per request 4/4, 100 per request 4/4 |
| `filter-packing` | jev-1.14.0 | 600 pairs | 2 (seeds 1, 2) | 0.950 [0.948, 0.953] | 5 per request 2/2, 25 per request 2/2, 100 per request 2/2 |
| `filter-packing` | liquid/d1.2-ultra | 1200 pairs | 3 (seeds 0, 11, 12) | 0.959 [0.954, 0.965] | 5 per request 3/3, 25 per request 3/3, 100 per request 3/3 |
| `filter-packing` | perplexity/pplx-decider-v1.2 | 1200 pairs | 3 (seeds 0, 11, 12) | 0.957 [0.949, 0.965] | 5 per request 3/3, 25 per request 3/3, 100 per request 3/3 |
| `filter-packing` | subq-snap-1.3 | 400 pairs | 5 (seeds 1, 2, 3, 4, 5) | 0.959 [0.942, 0.975] | 5 per request 5/5, 25 per request 5/5, 100 per request 5/5 |
| `label-fit` | subq-snap-1.3 | 300 eval items, 100 fit slice | 5 (seeds 1, 2, 3, 4, 5) | 0.921 [0.909, 0.951] | 5 options 0/5, 10 options 3/5, 20 options 4/5, 40 options 4/5, 80 options 5/5 |
| `scifact-rank` | jev-1.14.0 | 50 claims, N=100 | 3 (seeds 0, 11, 12) | 0.725 [0.678, 0.757] | one Choice 3/3, windows 3/3 |
| `scifact-rank` | jev-1.14.0 | 30 claims, N=100 | 2 (seeds 1, 2) | 0.787 [0.761, 0.814] | one Choice 2/2, windows 2/2 |
| `scifact-rank` | subq-snap-1.3 | 25 claims, N=50 | 5 (seeds 1, 2, 3, 4, 5) | 0.762 [0.670, 0.820] | one Choice 5/5 |
| `group-clinc` | jev-1.14.0 | 192 items | 2 (seeds 0, 1) | 0.631 [0.571, 0.691] | 3 neighbours 0/2, 6 neighbours 2/2, 12 neighbours 2/2 |
| `group-clinc` | subq-snap-1.3 | 96 items | 5 (seeds 0, 1, 2, 3, 4) | 0.949 [0.913, 0.978] | 3 neighbours 0/5, 6 neighbours 0/5, 12 neighbours 0/5 |
| `group-criteria` | jev-1.14.0 | 192 items | 3 (seeds 0, 2, 3) | 0.978 [0.960, 1.000] | 3 neighbours 0/3, 6 neighbours 3/3, 12 neighbours 3/3 |
| `group-criteria` | subq-snap-1.3 | 96 items | 5 (seeds 0, 1, 2, 3, 4) | 0.993 [0.988, 1.000] | 3 neighbours 0/5, 6 neighbours 2/5, 12 neighbours 2/5 |
| `match-abtbuy` | subq-snap-1.3 | 60 left, 100 right | 5 (seeds 0, 1, 2, 3, 4) | 0.967 [0.949, 0.983] | 1 nearest 3/5, 3 nearest 5/5, 5 nearest 5/5, 10 nearest 5/5 |
| `match-amazon-google` | subq-snap-1.3 | 60 left, 200 right | 5 (seeds 0, 1, 2, 3, 4) | 0.967 [0.897, 1.000] | 1 nearest 1/5, 3 nearest 4/5, 5 nearest 5/5, 10 nearest 4/5 |
| `onet-questions` | subq-snap-1.3 | 3 documents | 5 (seeds 0, 1, 2, 3, 4) | 0.821 [0.780, 0.860] | 5 per request 5/5, 10 per request 4/5, 25 per request 4/5, 50 per request 4/5 |
| `when2call-pack` | subq-snap-1.3 | 60 tasks | 5 (seeds 0, 1, 2, 3, 4) | 0.713 [0.617, 0.767] | 5 per request 4/5, 25 per request 5/5 |

<!-- /generated: iterations -->

### 2.5 Reproducing

Every number here comes from the committed result files and can be re-measured with `bench/run.py`; [bench/README.md](README.md) gives the details. `run.py list` prints every benchmark with its kind, prerequisites and estimated cost; `run.py run NAME` runs one and `run.py all` runs every live benchmark, with `--vendor`, `--model` and `--price-per-mtok` for another model or provider. `--iterations N` repeats a benchmark on N seeds, and `--smoke` tries every benchmark on a tiny sample first. `run.py report` prints the brute force against the cheapest reshape within 3% for every model with results, so another model's numbers can be set beside these, and `run.py report --write` redraws the figures and rebuilds this page's tables from the result files. The tables and the Contents list sit between generated-block markers (HTML comments) and are the only part the tool rewrites; the text around them is written by hand, so after new results `run.py report --check` lists any table that is out of date, any broken link or section reference, any figure that no longer matches a fresh drawing from the results, and every number in the text that neither a table nor a result file contains, for a person to review.

## 3. Model comparison

For each model, the figure plots every primitive's brute force against the cheapest reshape that keeps 97% of its score, and the table lists the same pairs with their scores, input tokens and saving. Jev comes first; the other three models ran on smaller samples. How to read the scores, the ★ and the 3% tolerance is in [Metrics, the brute force and the tolerance](#23-metrics-the-brute-force-and-the-tolerance).

### 3.1 jev-1.14.0

![Jev (jev-1.14.0). Every primitive on one model: absolute score against ground truth against total input tokens. Each ringed marker is a brute force; each arrow goes to the cheapest reshape that keeps 97% of its score, labelled with its setting. Moving left without dropping is the aim.](figures/pareto_jev.png)

*Jev (jev-1.14.0). Every primitive on one model: absolute score against ground truth against total input tokens. Each ringed marker is a brute force; each arrow goes to the cheapest reshape that keeps 97% of its score, labelled with its setting. Moving left without dropping is the aim.*

<!-- generated: model-comparison-jev -->

| Primitive | Dataset (metric) | Brute force score | Brute force tokens | Cheapest within 3% | Score | Tokens | Saving |
|---|---|---|---|---|---|---|---|
| `filter` | O*NET (agreement) | 0.833 | 598,060 | ★ **50 per request** | **0.833** | **63,095** | **89% fewer** |
| `filter` | SciFact (AUROC) | 0.956 | 642,986 | ★ **100 per request** | **0.957** | **335,294** | **48% fewer** |
| `group` | CLINC150 (ARI) | 0.960 | 2,273,599 | ★ **6 neighbours** | **0.971** | **95,974** | **96% fewer** |
| `label` | CLINC150 (accuracy) | 0.914 | 707,161 | ★ **20 options** | **0.898** | **124,003** | **82% fewer** |
| `label` | When2Call (accuracy) | 0.753 | 85,197 | ★ **25 per request** | **0.733** | **47,901** | **44% fewer** |
| `match` | Abt-Buy (F1) | 0.958 | 1,735,300 | ★ **3 nearest** | **0.947** | **25,912** | **99% fewer** |
| `match` | Amazon-Google (F1) | 0.964 | 2,177,400 | ★ **1 nearest** | **0.942** | **7,130** | **100% fewer** |
| `rank` | SciFact (nDCG@10) | 0.740 | 1,428,138 | ★ **one Choice** | **0.772** | **1,182,290** | **17% fewer** |
| `search` | 20 Newsgroups (accuracy) | 0.825 | 66,210 | none within 3% | - | - | - |

<!-- /generated: model-comparison-jev -->

★ = cheapest reshape whose score is at least 97% of the brute force's. Sample sizes are in the figure's notes and the sections below.

On this model, packing stays within the repeat run's noise at every pack size (section 4.1.1) and saves about 48% of the input tokens at 100 claims per request.

### 3.2 liquid/d1.2-ultra

![d1.2-ultra (Liquid AI, through OpenRouter), on smaller samples. Every primitive on one model: absolute score against ground truth against total input tokens. Each ringed marker is a brute force; each arrow goes to the cheapest reshape that keeps 97% of its score, labelled with its setting. Moving left without dropping is the aim.](figures/pareto_d12.png)

*d1.2-ultra (Liquid AI, through OpenRouter), on smaller samples. Every primitive on one model: absolute score against ground truth against total input tokens. Each ringed marker is a brute force; each arrow goes to the cheapest reshape that keeps 97% of its score, labelled with its setting. Moving left without dropping is the aim.*

<!-- generated: model-comparison-d12 -->

| Primitive | Dataset (metric) | Brute force score | Brute force tokens | Cheapest within 3% | Score | Tokens | Saving |
|---|---|---|---|---|---|---|---|
| `filter` | O*NET (agreement) | 0.775 | 265,427 | ★ **50 per request** | **0.761** | **28,338** | **89% fewer** |
| `filter` | SciFact (AUROC) | 0.966 | 110,801 | none within 3% | - | - | - |
| `group` | CLINC150 (ARI) | 0.976 | 531,222 | ★ **6 neighbours** | **0.976** | **43,382** | **92% fewer** |
| `label` | CLINC150 (accuracy) | 0.976 | 197,848 | ★ **20 options** | **0.947** | **40,155** | **80% fewer** |
| `label` | When2Call (accuracy) | 0.683 | 16,961 | ★ **5 per request** | **0.683** | **16,673** | **2% fewer** |
| `match` | Abt-Buy (F1) | 0.949 | 521,880 | ★ **1 nearest** | **0.930** | **5,170** | **99% fewer** |
| `match` | Amazon-Google (F1) | 0.974 | 888,680 | ★ **1 nearest** | **0.974** | **4,389** | **100% fewer** |
| `rank` | SciFact (nDCG@10) | 0.815 | 339,865 | ★ **one Choice** | **0.805** | **260,356** | **23% fewer** |

<!-- /generated: model-comparison-d12 -->

★ = cheapest reshape whose score is at least 97% of the brute force's. Sample sizes are in the figure's notes and the sections below.

The `filter` SciFact row and the figure use the 40-claim sample (400 pairs) the filter fit ran on; the fit kept one question per request there, so its diamond sits on the ringed marker. On the pooled samples of section 4.1.1, packing moves 1.5% to 1.8% of the filter decisions on this model and saves only about 2% of the input tokens at 100 claims per request, so the fit has to be run per model rather than carried over from another.

### 3.3 perplexity/pplx-decider-v1.2

![pplx-decider-v1.2 (Perplexity, through OpenRouter), on smaller samples. Every primitive on one model: absolute score against ground truth against total input tokens. Each ringed marker is a brute force; each arrow goes to the cheapest reshape that keeps 97% of its score, labelled with its setting. Moving left without dropping is the aim.](figures/pareto_pplx.png)

*pplx-decider-v1.2 (Perplexity, through OpenRouter), on smaller samples. Every primitive on one model: absolute score against ground truth against total input tokens. Each ringed marker is a brute force; each arrow goes to the cheapest reshape that keeps 97% of its score, labelled with its setting. Moving left without dropping is the aim.*

<!-- generated: model-comparison-pplx -->

| Primitive | Dataset (metric) | Brute force score | Brute force tokens | Cheapest within 3% | Score | Tokens | Saving |
|---|---|---|---|---|---|---|---|
| `filter` | O*NET (agreement) | 0.739 | 282,119 | ★ **50 per request** | **0.732** | **30,123** | **89% fewer** |
| `filter` | SciFact (AUROC) | 0.971 | 132,912 | none within 3% | - | - | - |
| `group` | CLINC150 (ARI) | 0.988 | 496,246 | ★ **6 neighbours** | **0.988** | **40,525** | **92% fewer** |
| `label` | CLINC150 (accuracy) | 0.959 | 244,761 | ★ **10 options** | **0.931** | **28,442** | **88% fewer** |
| `label` | When2Call (accuracy) | 0.733 | 19,736 | ★ **25 per request** | **0.800** | **16,745** | **15% fewer** |
| `match` | Abt-Buy (F1) | 0.931 | 555,860 | ★ **1 nearest** | **0.938** | **5,535** | **99% fewer** |
| `match` | Amazon-Google (F1) | 1.000 | 933,220 | ★ **5 nearest** | **0.992** | **23,040** | **98% fewer** |
| `rank` | SciFact (nDCG@10) | 0.800 | 353,831 | ★ **one Choice** | **0.820** | **275,667** | **22% fewer** |

<!-- /generated: model-comparison-pplx -->

★ = cheapest reshape whose score is at least 97% of the brute force's. Sample sizes are in the figure's notes and the sections below.

The `filter` SciFact row and the figure use the 40-claim sample (400 pairs) the filter fit ran on; the fit kept one question per request there, so its diamond sits on the ringed marker. On the pooled samples of section 4.1.1, packing moves 3.5% to 5.8% of the filter decisions on this model and saves only about 16% of the input tokens at 100 claims per request, so the fit has to be run per model rather than carried over from another.

### 3.4 subq-snap-1.3

![subq-snap-1.3 (SubQ, direct API), on smaller samples. Every primitive on one model: absolute score against ground truth against total input tokens. Each ringed marker is a brute force; each arrow goes to the cheapest reshape that keeps 97% of its score, labelled with its setting. Moving left without dropping is the aim.](figures/pareto_subq.png)

*subq-snap-1.3 (SubQ, direct API), on smaller samples. Every primitive on one model: absolute score against ground truth against total input tokens. Each ringed marker is a brute force; each arrow goes to the cheapest reshape that keeps 97% of its score, labelled with its setting. Moving left without dropping is the aim.*

<!-- generated: model-comparison-subq -->

| Primitive | Dataset (metric) | Brute force score | Brute force tokens | Cheapest within 3% | Score | Tokens | Saving |
|---|---|---|---|---|---|---|---|
| `filter` | O*NET (agreement) | 0.812 | 282,119 | ★ **50 per request** | **0.790** | **30,123** | **89% fewer** |
| `filter` | SciFact (AUROC) | 0.963 | 132,512 | none within 3% | - | - | - |
| `group` | CLINC150 (ARI) | 0.988 | 496,154 | ★ **6 neighbours** | **0.988** | **40,517** | **92% fewer** |
| `label` | CLINC150 (accuracy) | 0.951 | 244,749 | ★ **10 options** | **0.923** | **28,430** | **88% fewer** |
| `label` | When2Call (accuracy) | 0.717 | 19,689 | ★ **25 per request** | **0.733** | **16,755** | **15% fewer** |
| `match` | Abt-Buy (F1) | 0.949 | 555,740 | ★ **1 nearest** | **0.929** | **5,533** | **99% fewer** |
| `match` | Amazon-Google (F1) | 1.000 | 932,980 | ★ **3 nearest** | **0.983** | **13,812** | **99% fewer** |
| `rank` | SciFact (nDCG@10) | 0.820 | 353,781 | ★ **one Choice** | **0.796** | **275,642** | **22% fewer** |

<!-- /generated: model-comparison-subq -->

![subq-snap-1.3, all five iterations. One panel per benchmark; each row is one reshape's score as a share of its own seed's brute force. One dot per seed, an orange bar from the lowest to the highest, a black tick at the mean, and a dashed line at 97%.](figures/spread_subq.png)

*subq-snap-1.3, all five iterations. One panel per benchmark; each row is one reshape's score as a share of its own seed's brute force. One dot per seed, an orange bar from the lowest to the highest, a black tick at the mean, and a dashed line at 97%.*

With five seeds a percentile or a confidence interval would say more than the data holds, so the figure shows every seed and the range between the lowest and the highest. A reshape "keeps 97%" only when the whole bar sits right of the dashed line: that is the case for packing the SciFact filter, for 3 to 10 nearest neighbours on Abt-Buy and for 80 options on CLINC150, and not for any neighbour count on the plain-question group benchmark (the 12-neighbour bar ends just short of the line). Score shares miss decision changes: packing keeps AUROC on every seed here while the filter fit refuses it.

★ = cheapest reshape whose score is at least 97% of the brute force's. Sample sizes are in the figure's notes and the sections below.

Every row above is its first sample; the model ran on five samples of each benchmark (seeds in the iterations table of section 2.4), and the headline rows are optimistic: 6 neighbours for `group` with the improved question stay within 3% on 2 of 5 samples (0 of 5 with the plain question), 10 options for CLINC150 `label` on 3 of 5, and 1 nearest for Abt-Buy on 3 of 5 and for Amazon-Google on 1 of 5. On the shared 400-pair SciFact samples it scores 0.959 on average with one question per request (range 0.942 to 0.975), and it repeats itself exactly. Its input token counts match pplx-decider-v1.2's almost to the token (O*NET brute force 282,119 for both, `group` 496,154 against 496,246), and the two models' P(yes) on the same pairs differ by 0.023 on average, so the two are closely related, though not the same model. Packing saves 15% of the tokens at 100 questions per request, because the per-request overhead is small (a 90-token probe costs Jev 280), and moves 2.1% to 3.8% of the decisions (200 claims pooled), more than d1.2-ultra's and fewer than pplx-decider-v1.2's; its AUROC stays within 3% of the brute force at every pack size on all five samples, which shows that the 3% score tolerance does not catch the flips. The filter fit therefore asks one question per request, as it does on the other two comparison models.

Details for each primitive follow in sections 4.1 to 4.9.

## 4. Results by primitive

One section per primitive, then the further datasets and the run-to-run spread; each follows the same structure: setup (the data, the brute force and what is reshaped), columns, table, result.

### 4.1 `filter`: does packing questions into fewer requests change the answers?

**Setup.** 1,200 (claim, abstract) pairs from [SciFact](https://huggingface.co/datasets/BeIR/scifact) (a scientific fact-checking set); the question is "does this abstract bear on the claim?" **Brute force:** one question per request, which is what you get from a plain loop over an API. **What we change:** how many questions share a request (the `pack_size` knob). Model jev-1.14.0, 8 requests in flight. The fitted pack size is measured separately, under *With a fitted plan* below.

**Columns.** *AUROC* (higher is better): how well the model's yes-probability separates relevant from irrelevant pairs; 0.5 is a coin flip, 1.0 is perfect. *Flip rate* (lower is better): the share of pairs whose keep/discard decision differs from the first brute-force run. *Mean change in P(yes)* (lower is better): the average size of the probability difference. The second brute-force row is the yardstick: the same questions asked again, so it shows how much the model differs from itself.

<!-- generated: filter-packing -->

| Run | AUROC ↑ | Flip rate ↓ | Mean change in P(yes) ↓ | Requests ↓ | Input tokens ↓ | Cost ↓ | Wall time ↓ |
|---|---|---|---|---|---|---|---|
| 1 question per request (brute force) | 0.956 | - | - | 1200 | 642,986 | $0.0270 | 26.6 s |
| 1 per request again (how much the model differs from itself) | 0.957 | 0.75% | 0.0085 | 1200 | 642,986 | $0.0270 | 25.4 s |
| 5 per request | 0.958 | 0.67% | 0.0085 | 240 | 394,346 | $0.0166 | 5.2 s |
| 25 per request | 0.957 | 0.58% | 0.0078 | 48 | 344,618 | $0.0145 | 1.3 s |
| ★ **100 per request** | **0.957** | **0.58%** | **0.0083** | **12** | **335,294** | **$0.0141** | **0.7 s** |

<!-- /generated: filter-packing -->

★ = cheapest packed row that keeps AUROC within 3% of the brute force and drifts no more than the repeat run does.

**Result.** Putting 100 questions into each request kept quality: AUROC 0.957 against 0.956 for one per request. It also changed 0.58% of the keep/discard decisions, no more than asking the same one-per-request questions a second time (0.75%), so the packing changed nothing the model does not already change by itself. It used 100x fewer requests (1,200 to 12), 48% fewer input tokens and finished in 0.7 s instead of 26.6 s (with 8 requests in flight; more parallelism would shrink the brute force's time, but not its request count). One run on 1,200 pairs of which 99 are relevant; the extra seeds and d1.2-ultra are below.

![Packing cuts requests by two orders of magnitude while the answers change no more than a repeat run changes them.](figures/filter.png)

*Packing cuts requests by two orders of magnitude while the answers change no more than a repeat run changes them.*

More runs (different samples; the comparison models' are smaller). Flip rate (with the number of pairs flipped) and change in P(yes) are shown as *repeat run / 100 per request*:

<!-- generated: filter-more-runs -->

| Model | Seed | Pairs | AUROC: brute → 100/request | Flip rate | Change in P(yes) | Requests | Tokens | Wall time |
|---|---|---|---|---|---|---|---|---|
| jev-1.14.0 | 0 | 1200 | 0.956 → 0.957 | 0.75% (9) / 0.58% (7) | 0.0085 / 0.0083 | 1200 → 12 | -48% | 26.6 s → 0.7 s |
| jev-1.14.0 | 1 | 600 | 0.948 → 0.950 | 0.00% (0) / 0.33% (2) | 0.0076 / 0.0071 | 600 → 6 | -48% | 12.6 s → 0.3 s |
| jev-1.14.0 | 2 | 600 | 0.953 → 0.952 | 0.50% (3) / 0.67% (4) | 0.0082 / 0.0077 | 600 → 6 | -48% | 12.9 s → 0.4 s |
| jev-1.14.0 | 11 | 1200 | 0.931 → 0.931 | 0.42% (5) / 0.58% (7) | 0.0086 / 0.0086 | 1200 → 12 | -48% | 28.7 s → 0.7 s |
| jev-1.14.0 | 12 | 1200 | 0.941 → 0.938 | 0.58% (7) / 0.67% (8) | 0.0086 / 0.0086 | 1200 → 12 | -48% | 28.3 s → 0.8 s |
| jev-1.14.0 | 13 | 1200 | 0.951 → 0.952 | 0.75% (9) / 0.50% (6) | 0.0078 / 0.0080 | 1200 → 12 | -48% | 29.0 s → 0.7 s |
| liquid/d1.2-ultra | 0 | 1200 | 0.965 → 0.964 | 0.00% (0) / 1.83% (22) | 0.0001 / 0.0271 | 1200 → 12 | -2% | 44.4 s → 2.4 s |
| liquid/d1.2-ultra | 1 | 400 | 0.966 → 0.958 | 0.00% (0) / 1.25% (5) | 0.0000 / 0.0268 | 400 → 4 | -2% | 15.4 s → 1.0 s |
| liquid/d1.2-ultra | 11 | 1200 | 0.954 → 0.948 | 0.00% (0) / 1.50% (18) | 0.0002 / 0.0266 | 1200 → 12 | -2% | 42.2 s → 2.2 s |
| liquid/d1.2-ultra | 12 | 1200 | 0.959 → 0.954 | 0.00% (0) / 1.50% (18) | 0.0000 / 0.0270 | 1200 → 12 | -2% | 44.0 s → 2.0 s |
| perplexity/pplx-decider-v1.2 | 0 | 1200 | 0.965 → 0.958 | 0.00% (0) / 5.83% (70) | 0.0000 / 0.0612 | 1200 → 12 | -16% | 44.4 s → 3.2 s |
| perplexity/pplx-decider-v1.2 | 1 | 400 | 0.971 → 0.967 | 0.00% (0) / 2.75% (11) | 0.0000 / 0.0360 | 400 → 4 | -16% | 15.1 s → 1.9 s |
| perplexity/pplx-decider-v1.2 | 11 | 1200 | 0.949 → 0.939 | 0.00% (0) / 5.42% (65) | 0.0000 / 0.0595 | 1200 → 12 | -16% | 44.6 s → 3.1 s |
| perplexity/pplx-decider-v1.2 | 12 | 1200 | 0.958 → 0.938 | 0.00% (0) / 6.25% (75) | 0.0000 / 0.0667 | 1200 → 12 | -16% | 44.2 s → 3.0 s |
| subq-snap-1.3 | 1 | 400 | 0.963 → 0.973 | 0.00% (0) / 2.50% (10) | 0.0000 / 0.0343 | 400 → 4 | -15% | 15.1 s → 1.0 s |
| subq-snap-1.3 | 2 | 400 | 0.961 → 0.981 | 0.00% (0) / 3.25% (13) | 0.0000 / 0.0470 | 400 → 4 | -15% | 12.1 s → 1.6 s |
| subq-snap-1.3 | 3 | 400 | 0.975 → 0.979 | 0.00% (0) / 2.25% (9) | 0.0000 / 0.0388 | 400 → 4 | -16% | 23.4 s → 0.9 s |
| subq-snap-1.3 | 4 | 400 | 0.958 → 0.971 | 0.00% (0) / 5.50% (22) | 0.0000 / 0.0561 | 400 → 4 | -15% | 12.0 s → 0.9 s |
| subq-snap-1.3 | 5 | 400 | 0.942 → 0.934 | 0.00% (0) / 4.00% (16) | 0.0000 / 0.0488 | 400 → 4 | -15% | 19.0 s → 1.0 s |

<!-- /generated: filter-more-runs -->

On Jev, AUROC holds on every seed and the decision flips stay within a few pairs of the repeat run (flip counts are in the *Flip rate* column). d1.2-ultra gives identical answers when asked twice, so its repeat run shows no change at all; packing moved its probabilities by about 0.03 on average, flipped a handful of decisions and lowered AUROC by 0.7 to 0.9 points, and saved almost no tokens because its per-request overhead is small. The third model also repeats itself exactly; at 100 per request it flipped 2.8% to 6.2% of decisions, lowered AUROC by 0.4 to 2.0 points and saved 16% of the tokens. Packing is safe on Jev and not on the other two models: it changes more answers than their own noise does, and section 4.1.1 tests that on pooled samples. Check it per model, not assume it.

**With a fitted plan.** `Filter.fit` runs the questions at 1 per request on a slice of other pairs as the reference, then at each candidate pack size, and keeps the largest pack size that changes no more decisions than the model does when asked twice. Flip rate is against the brute force run:

<!-- generated: filter-fitted-plan -->

| Model | Run | AUROC ↑ | Flip rate vs brute force ↓ | Requests ↓ | Input tokens ↓ | Cost ↓ | Wall time ↓ |
|---|---|---|---|---|---|---|---|
| jev-1.14.0 | 1 per request (brute force, 1200 pairs) | 0.957 | - | 1200 | 642,986 | $0.0270 | 25.9 s |
| jev-1.14.0 | with the fitted plan (100 per request) | 0.956 | 0.67% (8 pairs) | 13 | 335,553 | $0.0141 | 0.8 s |
| jev-1.14.0 | fitting the plan (once, on 200 other pairs) | - | - | 350 | 342,555 | $0.0144 | 7.7 s |
| jev-1.14.0 | 1 per request (brute force, 1200 pairs) | 0.933 | - | 1200 | 642,828 | $0.0270 | 27.7 s |
| jev-1.14.0 | with the fitted plan (100 per request) | 0.930 | 0.08% (1 pairs) | 13 | 335,395 | $0.0141 | 0.9 s |
| jev-1.14.0 | fitting the plan (once, on 200 other pairs) | - | - | 350 | 340,968 | $0.0143 | 8.5 s |
| liquid/d1.2-ultra | 1 per request (brute force, 400 pairs) | 0.966 | - | 400 | 110,801 | $0.0047 | 18.1 s |
| liquid/d1.2-ultra | with the fitted plan (1 per request) | 0.966 | 0.00% (0 pairs) | 400 | 110,801 | $0.0047 | 18.2 s |
| liquid/d1.2-ultra | fitting the plan (once, on 100 other pairs) | - | - | 175 | 121,136 | $0.0051 | 8.0 s |
| perplexity/pplx-decider-v1.2 | 1 per request (brute force, 400 pairs) | 0.971 | - | 400 | 132,912 | $0.0027 | 15.3 s |
| perplexity/pplx-decider-v1.2 | with the fitted plan (1 per request) | 0.971 | 0.00% (0 pairs) | 400 | 132,912 | $0.0027 | 15.2 s |
| perplexity/pplx-decider-v1.2 | fitting the plan (once, on 100 other pairs) | - | - | 175 | 133,076 | $0.0027 | 8.4 s |
| subq-snap-1.3 | 1 per request (brute force, 400 pairs) | 0.963 | - | 400 | 132,512 | $0.0056 | 14.8 s |
| subq-snap-1.3 | with the fitted plan (1 per request) | 0.963 | 0.00% (0 pairs) | 400 | 132,512 | $0.0056 | 19.3 s |
| subq-snap-1.3 | fitting the plan (once, on 100 other pairs) | - | - | 175 | 132,901 | $0.0056 | 8.2 s |
| subq-snap-1.3 | 1 per request (brute force, 400 pairs) | 0.961 | - | 400 | 131,202 | $0.0055 | 22.8 s |
| subq-snap-1.3 | with the fitted plan (1 per request) | 0.961 | 0.00% (0 pairs) | 400 | 131,202 | $0.0055 | 23.4 s |
| subq-snap-1.3 | fitting the plan (once, on 100 other pairs) | - | - | 175 | 136,042 | $0.0057 | 10.8 s |
| subq-snap-1.3 | 1 per request (brute force, 400 pairs) | 0.975 | - | 400 | 130,478 | $0.0055 | 23.2 s |
| subq-snap-1.3 | with the fitted plan (1 per request) | 0.975 | 0.00% (0 pairs) | 400 | 130,478 | $0.0055 | 22.9 s |
| subq-snap-1.3 | fitting the plan (once, on 100 other pairs) | - | - | 175 | 140,217 | $0.0059 | 10.9 s |
| subq-snap-1.3 | 1 per request (brute force, 400 pairs) | 0.958 | - | 400 | 132,079 | $0.0055 | 23.0 s |
| subq-snap-1.3 | with the fitted plan (1 per request) | 0.958 | 0.00% (0 pairs) | 400 | 132,079 | $0.0055 | 26.8 s |
| subq-snap-1.3 | fitting the plan (once, on 100 other pairs) | - | - | 175 | 129,307 | $0.0054 | 10.6 s |
| subq-snap-1.3 | 1 per request (brute force, 400 pairs) | 0.942 | - | 400 | 132,236 | $0.0056 | 22.8 s |
| subq-snap-1.3 | with the fitted plan (1 per request) | 0.942 | 0.00% (0 pairs) | 400 | 132,236 | $0.0056 | 23.0 s |
| subq-snap-1.3 | fitting the plan (once, on 100 other pairs) | - | - | 175 | 131,067 | $0.0055 | 10.8 s |

<!-- /generated: filter-fitted-plan -->

On Jev the fit picked 100 per request, the same as the best hand-set row, and the fitted run's flip rate stays within the repeat run's. On d1.2-ultra the earlier rule also picked 100, but its fitted run flipped 1% of decisions where a repeat of the brute force flipped none: the earlier fit estimated the model's own noise from a repeat run on only half of a small slice, which cannot tell a 1% change from none, so on a model whose repeat runs are identical it was too permissive. The fit costs about as much as a quarter to a half of one brute-force run of this size. On the third model it chose 25 per request, and its fitted run flipped 3.25% of decisions where a repeat of the brute force flipped none, for 15% fewer input tokens and AUROC 0.969 against 0.971. Those two fitted runs came from the earlier rule, which measured noise against an identical repeat and so accepted packing that changes answers. The fit now also compares how far a pack size moves P(yes) with how far the repeat run moves it, and refuses a pack size that moves it more; when none passes it asks one question per request. The table's fitted rows for the second and third model are re-runs with that rule: both choose one per request, so the fitted run equals the brute force (400 requests, no flips, no saving), and a Jev run on another sample (seed 11) still chooses 100 per request. An offline replay on 300 resampled slices of 100 pairs per model (`bench/results/fit-noise-floor.json`) agrees: the earlier rule picked packing that flipped on average 1.6% (d1.2-ultra) and 4.5% (pplx-decider-v1.2) of the held-out decisions; the new rule refused packing on every slice of both, and on Jev picked 100 per request on 92% of slices, 25 on 7% and refused on 0.3%.

#### 4.1.1 Pooled, paired runs

The per-seed table above compares aggregates. A sharper test pools several samples of claims and compares each pack size with the one-per-request run on the same pairs, resampling whole claims for the 95% interval (`bench/analysis/packing_paired.py`, from the per-item answers the benchmark saves). The runs were repeated with the pack order reversed, so that each pair sits at the mirror slot of the forward run, which separates an effect of the pair's position in the request from the packing itself.

**Columns.** *AUROC change*: packed minus one per request, so negative means packing lost ranking quality. *Decisions flipped*: the share of keep/discard decisions that differ from the one-per-request run, next to the same share for a second one-per-request run (the repeat). *Extra flips*: the first minus the second, with its interval; above 0 means packing changes answers by more than asking again does. *Late minus early slot*: for the 25- and 100-question packs, how much more the forward run's P(yes) differs from the reversed run's for pairs in the second half of a request than for pairs in the first half; 0 means the slot does not matter. *Edge minus middle slots*: how much further the forward run drifts from the reference in the first and last quarter of a request than in the middle half. *Tokens*: the input tokens saved against one per request.

<!-- generated: pooled-packing -->

| Model | Claims (pairs) | Per request | AUROC change ↑ | Decisions flipped | Extra flips ↓ | Late minus early slot | Edge minus middle slots | Tokens |
|---|---|---|---|---|---|---|---|---|
| jev-1.14.0 | 480 (4,800) | 5 | +0.000 [-0.002, +0.002] | 0.6% vs 0.7% | -0.000 [-0.002, +0.002] | - | - | -39% |
| jev-1.14.0 | 480 (4,800) | 25 | +0.000 [-0.001, +0.002] | 0.5% vs 0.7% | -0.001 [-0.003, +0.001] | +0.001 [-0.000, +0.001] | +0.001 [-0.000, +0.002] | -46% |
| jev-1.14.0 | 480 (4,800) | 100 | -0.000 [-0.002, +0.001] | 0.5% vs 0.7% | -0.001 [-0.003, +0.001] | -0.001 [-0.001, +0.000] | +0.001 [-0.001, +0.002] | -48% |
| liquid/d1.2-ultra | 360 (3,600) | 5 | -0.003 [-0.006, +0.001] | 1.5% vs 0.0% | +0.015 [+0.011, +0.020] | - | - | -2% |
| liquid/d1.2-ultra | 360 (3,600) | 25 | -0.005 [-0.008, -0.001] | 1.5% vs 0.0% | +0.015 [+0.011, +0.020] | +0.000 [-0.003, +0.003] | -0.003 [-0.005, +0.000] | -2% |
| liquid/d1.2-ultra | 360 (3,600) | 100 | -0.004 [-0.007, -0.001] | 1.6% vs 0.0% | +0.016 [+0.011, +0.022] | -0.004 [-0.007, -0.001] | +0.001 [-0.003, +0.004] | -2% |
| perplexity/pplx-decider-v1.2 | 360 (3,600) | 5 | +0.002 [-0.002, +0.006] | 3.5% vs 0.0% | +0.035 [+0.028, +0.042] | - | - | -13% |
| perplexity/pplx-decider-v1.2 | 360 (3,600) | 25 | -0.003 [-0.008, +0.003] | 4.5% vs 0.0% | +0.045 [+0.037, +0.054] | -0.006 [-0.015, +0.002] | +0.001 [-0.011, +0.011] | -15% |
| perplexity/pplx-decider-v1.2 | 360 (3,600) | 100 | -0.012 [-0.021, -0.004] | 5.8% vs 0.0% | +0.058 [+0.050, +0.068] | -0.008 [-0.020, +0.005] | +0.013 [-0.001, +0.027] | -16% |
| subq-snap-1.3 | 200 (2,000) | 5 | +0.007 [+0.002, +0.011] | 2.1% vs 0.0% | +0.021 [+0.015, +0.029] | - | - | -13% |
| subq-snap-1.3 | 200 (2,000) | 25 | +0.008 [+0.003, +0.013] | 3.8% vs 0.0% | +0.037 [+0.028, +0.048] | -0.011 [-0.018, -0.004] | -0.009 [-0.024, +0.005] | -15% |
| subq-snap-1.3 | 200 (2,000) | 100 | +0.007 [-0.002, +0.015] | 3.5% vs 0.0% | +0.035 [+0.026, +0.046] | -0.017 [-0.024, -0.009] | +0.006 [-0.011, +0.020] | -15% |

<!-- /generated: pooled-packing -->

**Jev:** packing is within the repeat run's noise at every size: AUROC changes by at most 0.001, the extra flips are 0 within their intervals, there is no position effect, and 100 per request saves about half the input tokens. **d1.2-ultra** repeats itself exactly, so any flip is packing's: 1.5% to 1.8% of decisions (the reversed-order run included), AUROC 0.004 lower at 100 per request (interval excludes 0, but is a fraction of a point), a small later-slot effect at 100 per request, and only about 2% of the tokens saved. **pplx-decider-v1.2** also repeats itself exactly, but packing flips 3.5% to 5.8% of decisions, lowers AUROC by 0.012 at 100 per request (0.003 at 25, which includes 0), shows a suggestive edge-slot effect at 100 per request (the interval just includes 0), and saves 16% of the tokens. Packing is safe on Jev; on the other two models it changes more answers than their own noise, so its savings should be set against that per model.

### 4.2 `label`: can each item be shown fewer options?

**Setup.** 600 utterances from [CLINC150](https://huggingface.co/datasets/clinc/clinc_oos) (150 customer-service intents, plus out-of-scope utterances that match none); the question is "which intent is this?" as a pick-one-of-150. A text-embedding model proposes, for each utterance, its nearest intent names; that shortlist stands in for whatever retrieval you would use. **Brute force:** every utterance sees all 150 options. **What we change:** how many options each utterance sees (the `options_per_judgment` knob), either set by hand or chosen by `Label.fit` on a separate 200-utterance slice without using any labels. Model jev-1.14.0, 8 requests in flight, 25 questions per request.

**Columns.** *Accuracy* (higher is better): the share of in-scope utterances given the correct intent (out-of-scope ones are left out because they have no correct intent). *Agrees with all options*: how often the run picks the same intent as the brute force, right or wrong.

<!-- generated: label-fit -->

| Run | Accuracy ↑ | Agrees with all options ↑ | Requests ↓ | Input tokens ↓ | Cost ↓ | Wall time ↓ |
|---|---|---|---|---|---|---|
| all 150 options (brute force) | 0.914 | 100% | 24 | 707,161 | $0.0297 | 1.2 s |
| 5 nearest options (set by hand) | 0.843 | 78.7% | 24 | 55,416 | $0.0023 | 0.6 s |
| 10 nearest (set by hand) | 0.876 | 83.2% | 24 | 78,529 | $0.0033 | 0.7 s |
| ★ **20 nearest (set by hand)** | **0.898** | **85.7%** | **24** | **124,003** | **$0.0052** | **0.7 s** |
| 40 nearest (set by hand) | 0.900 | 87.2% | 24 | 213,999 | $0.0090 | 0.7 s |
| 80 nearest (set by hand) | 0.914 | 89.2% | 24 | 393,711 | $0.0165 | 1.0 s |
| with the fitted plan (80 options) | 0.910 | 89.3% | 25 | 393,970 | $0.0165 | 1.1 s |
| fitting the plan (once, on 200 other items) | - | - | 48 | 524,386 | $0.0220 | 1.6 s |

<!-- /generated: label-fit -->

★ = cheapest hand-set row whose accuracy is within 3% of the brute force's.

**Result.** Showing each utterance only its 20 nearest intents instead of all 150 kept 98% of the brute force's accuracy (0.898 against 0.914) at 18% of the cost. Request counts do not change (all 24), because the questions are still packed 25 to a request; the saving is in tokens, since each question no longer repeats 150 option names. Two runs at the same setting (the 80-option row and the fitted-plan row) differ by 0.004 accuracy, so gaps of that size are noise; the starred row's gap to the brute force is 0.016, a few times larger but inside the 3% tolerance. On this CLINC150 run the fitted plan picked 80 (about 56% of the cost), more expensive than needed: its estimates are lower than the accuracy the labels show was kept. One reason is that about 18% of CLINC's utterances are out-of-scope (they match no intent), and the estimate has to count them although the accuracy column leaves them out; the Banking77 rows in the estimator study below have none, and the plan picks cheaper settings there. Fitting costs $0.0220, which is 74% of one brute-force run over these 600 items; with the plan chosen here the fit pays for itself after about 1,005 items. A plan is worth fitting when it will be reused or the run is much larger. One run, one sample.

![Fewer options per question keep most of the accuracy at a fraction of the cost; the fitted plan is more cautious than it needs to be on CLINC.](figures/label.png)

*Fewer options per question keep most of the accuracy at a fraction of the cost; the fitted plan is more cautious than it needs to be on CLINC.*

What the fit estimated for each option count (it stops at the first count whose lower bound reaches the 0.97 tolerance, so larger counts are not tried):

<!-- generated: label-fit-candidates -->

| Options per judgment | Estimated share of the brute force's quality kept | Lower bound (what selection uses) | Outcome |
|---|---|---|---|
| 5 | 0.909 | 0.874 | lower bound below the 0.97 tolerance |
| 10 | 0.915 | 0.883 | lower bound below the 0.97 tolerance |
| 20 | 0.937 | 0.908 | lower bound below the 0.97 tolerance |
| 40 | 0.955 | 0.932 | lower bound below the 0.97 tolerance |
| 80 | 0.996 | 0.988 | chosen |

<!-- /generated: label-fit-candidates -->

The estimator study (`bench/benchmarks/label_estimators.py`) replicated this on CLINC150 and Banking77 (77 banking intents, no out-of-scope items), three seeds each, comparing several ways of estimating the quality kept against the accuracy kept that the gold labels reveal. The one in use (a pooled estimate, labelled E7) is about 0.03 conservative on average and never picked a setting below the tolerance. The study fits on 150 items and checks on 400 (the main run above uses 200 and 600, which is why CLINC seed 0 differs). The table shows, per dataset and seed, *the option count the fit would choose / the cheapest count that really kept the tolerance*; "all" means no shortlist size qualified, so every option is kept:

<!-- generated: label-estimators -->

| Dataset | Seed | Tolerance 0.97 | Tolerance 0.95 | Tolerance 0.90 |
|---|---|---|---|---|
| clinc150 | 0 | all / 20 | 40 / 20 | 20 / 5 |
| clinc150 | 1 | all / 40 | all / 10 | 40 / 5 |
| clinc150 | 2 | all / 10 | all / 5 | 20 / 5 |
| banking77 | 0 | 20 / 5 | 10 / 5 | 5 / 5 |
| banking77 | 1 | 20 / 20 | 20 / 10 | 10 / 5 |
| banking77 | 2 | 20 / 5 | 10 / 5 | 5 / 5 |

<!-- /generated: label-estimators -->

Other runs of this benchmark (smaller samples; the plan column is what the fit chose at tolerance 0.97):

<!-- generated: label-more-runs -->

| Model | Seed | Fit / eval items | All options: accuracy | 20 options: accuracy (cost) | Plan |
|---|---|---|---|---|---|
| jev-1.14.0 | 0 | 200 / 600 | 0.914 | 0.898 (18% of the cost) | 80 options |
| liquid/d1.2-ultra | 1 | 100 / 300 | 0.976 | 0.947 (20% of the cost) | all options (none passed) |
| perplexity/pplx-decider-v1.2 | 1 | 100 / 300 | 0.959 | 0.939 (18% of the cost) | 80 options |
| subq-snap-1.3 | 1 | 100 / 300 | 0.951 | 0.935 (18% of the cost) | all options (none passed) |
| subq-snap-1.3 | 2 | 100 / 300 | 0.916 | 0.933 (18% of the cost) | 80 options |
| subq-snap-1.3 | 3 | 100 / 300 | 0.910 | 0.865 (18% of the cost) | all options (none passed) |
| subq-snap-1.3 | 4 | 100 / 300 | 0.909 | 0.909 (18% of the cost) | 80 options |
| subq-snap-1.3 | 5 | 100 / 300 | 0.920 | 0.900 (18% of the cost) | 40 options |

<!-- /generated: label-more-runs -->

On Banking77 the fit's choice is at or near the true cheapest (20 options at 0.97 against a true 5 to 20); on CLINC it often falls back to all options at 0.97, so it costs more but never gives up quality. In the study's resampling, a 50-item fit slice picked a setting below the tolerance in about 3% of draws at 0.97, against about 0% at 150 items, so use at least 100 to 150 items.

#### 4.2.1 Paired comparison with the all-options run

The label runs journal every judgment, so a reshape can be compared with the all-options run on the same utterances (`bench/analysis/paired_label.py`, offline). *Fewer options* and *All options* are the accuracies on the in-scope utterances both runs answered; *Kept* is their ratio. *Difference* is the paired difference with its 95% interval; *Unpaired ±* is the half-width an unpaired comparison of the two accuracies would have had. *Only fewer / only all* counts the utterances only one of the two got right; *p* is the exact McNemar test on those counts.

<!-- generated: label-paired -->

| Items | Options | In scope | Fewer options | All options | Kept | Difference [95%] | Unpaired ± | Only fewer / only all | p |
|---|---|---|---|---|---|---|---|---|---|
| 600 items (the table above) | 5 nearest | 491 | 0.843 | 0.918 | 91.8% | -0.075 [-0.108, -0.045] | ±0.040 | 12 / 49 | 0.000 |
| 600 items (the table above) | 10 nearest | 491 | 0.868 | 0.918 | 94.5% | -0.051 [-0.075, -0.026] | ±0.038 | 8 / 33 | 0.000 |
| 600 items (the table above) | 20 nearest | 491 | 0.896 | 0.918 | 97.6% | -0.022 [-0.045, -0.002] | ±0.036 | 9 / 20 | 0.061 |
| 600 items (the table above) | 40 nearest | 491 | 0.900 | 0.918 | 98.0% | -0.018 [-0.039, +0.002] | ±0.036 | 8 / 17 | 0.108 |
| 600 items (the table above) | 80 nearest | 456 | 0.912 | 0.921 | 99.0% | -0.009 [-0.024, +0.007] | ±0.036 | 5 / 9 | 0.424 |
| 2,000 items (embedding shortlist) | 5 nearest | 1,659 | 0.847 | 0.926 | 91.5% | -0.079 [-0.096, -0.063] | ±0.021 | 34 / 165 | 0.000 |
| 2,000 items (embedding shortlist) | 10 nearest | 1,659 | 0.873 | 0.926 | 94.3% | -0.052 [-0.066, -0.038] | ±0.020 | 25 / 112 | 0.000 |
| 2,000 items (embedding shortlist) | 20 nearest | 1,659 | 0.897 | 0.926 | 96.9% | -0.028 [-0.040, -0.016] | ±0.019 | 32 / 79 | 0.000 |
| 2,000 items (embedding shortlist) | 40 nearest | 1,659 | 0.910 | 0.926 | 98.2% | -0.016 [-0.027, -0.005] | ±0.019 | 34 / 61 | 0.007 |
| 5,500 items (classifier shortlist) | 5 nearest | 4,500 | 0.924 | 0.925 | 100.0% | -0.000 [-0.007, +0.007] | ±0.011 | 115 / 116 | 1.000 |
| 5,500 items (classifier shortlist) | 10 nearest | 4,500 | 0.927 | 0.925 | 100.2% | +0.002 [-0.004, +0.008] | ±0.011 | 102 / 93 | 0.567 |
| 5,500 items (classifier shortlist) | 20 nearest | 4,500 | 0.927 | 0.925 | 100.3% | +0.003 [-0.003, +0.008] | ±0.011 | 89 / 77 | 0.393 |

<!-- /generated: label-paired -->

The starred row's "within 3%" is borderline: 20 nearest options keep 97.6% of the all-options accuracy on the 600 items and 96.9% on the 2,000, and the paired interval excludes 0 on both sets (barely on the 600, where the exact McNemar test gives p = 0.061). The paired intervals are markedly tighter than the unpaired ones. The journaled all-options run scores 0.918 where the table above says 0.914: that table's brute force was a live run with no journal, so it cannot be reproduced from the journals. Re-asking the all-options question with the options in shuffled order changed accuracy by -0.008 [-0.025, +0.008]; that journaled run has no repeat in the original order, and the option-order runs below add one. With the classifier shortlist, 5, 10 and 20 options show no detectable loss against all options (every interval includes 0). The fitted-plan run is not journaled and no question is answered twice in these journals, so the fitted plan cannot be paired here.

**Option order, against a repeat of the identical question.** A separate run (`run.py run label-order`) asked 300 CLINC150 utterances (247 in scope, seed 0) the all-options question four times on each model: twice in the original option order, the second being the repeat baseline, and twice with the options shuffled, in a different pseudo-random order for every utterance. The four runs cost $0.059 on Jev, $0.033 on d1.2-ultra (at Jev's price) and $0.020 on pplx-decider-v1.2 (at its own). Each later run is compared with the first on the same utterances. *Same pick* is the share of utterances given the same intent (out-of-scope utterances included), *Difference* the paired accuracy difference on the in-scope utterances with its 95% interval, *Only original / only run right* the discordant counts, and *p* the exact McNemar test on them.

<!-- generated: label-order -->

| Model | Seed | Utterances (in scope) | Run | Same pick as the original order | Accuracy: original → run | Difference [95%] | Only original / only run right | p |
|---|---|---|---|---|---|---|---|---|
| jev-1.14.0 | 0 | 300 (247) | repeat of the original order | 99.0% (3 of 300 changed) | 0.911 → 0.911 | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |
| jev-1.14.0 | 0 | 300 (247) | shuffle 1 | 92.7% (22 of 300 changed) | 0.911 → 0.911 | +0.000 [-0.012, +0.012] | 1 / 1 | 1.000 |
| jev-1.14.0 | 0 | 300 (247) | shuffle 2 | 92.7% (22 of 300 changed) | 0.911 → 0.911 | +0.000 [-0.012, +0.012] | 1 / 1 | 1.000 |
| liquid/d1.2-ultra | 0 | 300 (247) | repeat of the original order | 99.7% (1 of 300 changed) | 0.976 → 0.976 | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |
| liquid/d1.2-ultra | 0 | 300 (247) | shuffle 1 | 93.0% (21 of 300 changed) | 0.976 → 0.968 | -0.008 [-0.020, +0.000] | 2 / 0 | 0.500 |
| liquid/d1.2-ultra | 0 | 300 (247) | shuffle 2 | 94.7% (16 of 300 changed) | 0.976 → 0.972 | -0.004 [-0.012, +0.000] | 1 / 0 | 1.000 |
| perplexity/pplx-decider-v1.2 | 0 | 300 (247) | repeat of the original order | 100.0% (0 of 300 changed) | 0.927 → 0.927 | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |
| perplexity/pplx-decider-v1.2 | 0 | 300 (247) | shuffle 1 | 92.3% (23 of 300 changed) | 0.927 → 0.939 | +0.012 [-0.008, +0.032] | 2 / 5 | 0.453 |
| perplexity/pplx-decider-v1.2 | 0 | 300 (247) | shuffle 2 | 92.0% (24 of 300 changed) | 0.927 → 0.935 | +0.008 [-0.004, +0.024] | 1 / 3 | 0.625 |
| subq-snap-1.3 | 0 | 300 (247) | repeat of the original order | 100.0% (0 of 300 changed) | 0.895 → 0.895 | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |
| subq-snap-1.3 | 0 | 300 (247) | shuffle 1 | 100.0% (0 of 300 changed) | 0.895 → 0.895 | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |
| subq-snap-1.3 | 0 | 300 (247) | shuffle 2 | 100.0% (0 of 300 changed) | 0.895 → 0.895 | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |
| subq-snap-1.3 | 1 | 300 (246) | repeat of the original order | 100.0% (0 of 300 changed) | 0.951 → 0.951 | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |
| subq-snap-1.3 | 1 | 300 (246) | shuffle 1 | 100.0% (0 of 300 changed) | 0.951 → 0.951 | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |
| subq-snap-1.3 | 1 | 300 (246) | shuffle 2 | 100.0% (0 of 300 changed) | 0.951 → 0.951 | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |
| subq-snap-1.3 | 2 | 300 (239) | repeat of the original order | 100.0% (0 of 300 changed) | 0.916 → 0.916 | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |
| subq-snap-1.3 | 2 | 300 (239) | shuffle 1 | 100.0% (0 of 300 changed) | 0.916 → 0.916 | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |
| subq-snap-1.3 | 2 | 300 (239) | shuffle 2 | 100.0% (0 of 300 changed) | 0.916 → 0.916 | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |
| subq-snap-1.3 | 3 | 300 (244) | repeat of the original order | 100.0% (0 of 300 changed) | 0.910 → 0.910 | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |
| subq-snap-1.3 | 3 | 300 (244) | shuffle 1 | 100.0% (0 of 300 changed) | 0.910 → 0.910 | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |
| subq-snap-1.3 | 3 | 300 (244) | shuffle 2 | 100.0% (0 of 300 changed) | 0.910 → 0.910 | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |
| subq-snap-1.3 | 4 | 300 (253) | repeat of the original order | 100.0% (0 of 300 changed) | 0.909 → 0.909 | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |
| subq-snap-1.3 | 4 | 300 (253) | shuffle 1 | 100.0% (0 of 300 changed) | 0.909 → 0.909 | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |
| subq-snap-1.3 | 4 | 300 (253) | shuffle 2 | 100.0% (0 of 300 changed) | 0.909 → 0.909 | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |

<!-- /generated: label-order -->

The repeat changed 3 of Jev's 300 picks, 1 of d1.2-ultra's and none of pplx-decider-v1.2's; every shuffle changed 16 to 24. On the two comparison models nearly all of that is an effect of the order: shuffling changed 5.3% to 8.0% of the picks where the repeat changed at most 0.3%. On Jev a shuffle changed 7.3% of the picks against 1.0% for the repeat. Accuracy moved much less than the picks: not at all on Jev (under each shuffle one utterance became right and one wrong), by -0.8 and -0.4 points on d1.2-ultra (the intervals reach 0) and by +1.2 and +0.8 points on pplx-decider-v1.2, with every interval including 0. So the order of the options changes which intent is picked for 5% to 8% of the utterances, but not measurably how often the pick is right. One sample of 300 utterances per model.

### 4.3 `rank`: can one question put all the candidates in order?

**Setup.** For each of 50 scientific claims ([SciFact](https://huggingface.co/datasets/BeIR/scifact)), a keyword search (BM25) returns the top N abstracts, and the job is to put the abstracts that really support or refute the claim first. **Brute force:** one yes/no judgment per (claim, abstract) pair, ordered by P(yes). **What we change:** a single pick-the-best question over all N abstracts (`Rank`); beyond one request's capacity, windows of ten and a final question (`Rank` with a request cap). Model jev-1.14.0, 8 requests in flight. `rank` has no plan: its brute force moves with how that question is phrased, so there is no stable target to fit against.

**Columns.** *nDCG@10* (higher is better): how well the relevant abstracts are placed in the top ten, with lower places counting less; 1.0 means all relevant abstracts are at the top. *95% interval*: a bootstrap over the 50 claims. *Change vs brute force*: the average per-claim difference in nDCG@10 and its interval; if the interval includes 0, the data do not show a difference. Requests, tokens, cost and time are totals over all 50 claims, each variant run as one concurrent batch.

<!-- generated: rank-by-n -->

**N = 10 candidates per claim** (the candidate set contains 75% of the relevant abstracts, which caps every score):

| Run | nDCG@10 ↑ | 95% interval | Change vs brute force (+ better) | Requests ↓ | Input tokens ↓ | Cost ↓ | Wall time ↓ |
|---|---|---|---|---|---|---|---|
| BM25 order (free; the starting order) | 0.631 | [0.52, 0.74] | -0.086 [-0.140, -0.039] | 0 | 0 | $0.0000 | - |
| one judgment per pair (brute force) | 0.717 | [0.60, 0.82] | - | 50 | 150,396 | $0.0063 | 1.3 s |
| ★ **one Choice over all N** | **0.722** | **[0.60, 0.83]** | **+0.005 [-0.029, +0.039]** | **50** | **131,542** | **$0.0055** | **1.3 s** |

**N = 50 candidates per claim** (the candidate set contains 79% of the relevant abstracts, which caps every score):

| Run | nDCG@10 ↑ | 95% interval | Change vs brute force (+ better) | Requests ↓ | Input tokens ↓ | Cost ↓ | Wall time ↓ |
|---|---|---|---|---|---|---|---|
| BM25 order (free; the starting order) | 0.631 | [0.52, 0.74] | -0.086 [-0.140, -0.038] | 0 | 0 | $0.0000 | - |
| one judgment per pair (brute force) | 0.717 | [0.60, 0.82] | - | 100 | 714,275 | $0.0300 | 2.7 s |
| ★ **one Choice over all N** | **0.717** | **[0.60, 0.82]** | **-0.000 [-0.037, +0.037]** | **50** | **598,868** | **$0.0252** | **1.7 s** |

**N = 100 candidates per claim** (the candidate set contains 85% of the relevant abstracts, which caps every score):

| Run | nDCG@10 ↑ | 95% interval | Change vs brute force (+ better) | Requests ↓ | Input tokens ↓ | Cost ↓ | Wall time ↓ |
|---|---|---|---|---|---|---|---|
| BM25 order (free; the starting order) | 0.631 | [0.52, 0.74] | -0.109 [-0.172, -0.053] | 0 | 0 | $0.0000 | - |
| one judgment per pair (brute force) | 0.740 | [0.64, 0.84] | - | 200 | 1,428,138 | $0.0600 | 5.4 s |
| ★ **one Choice over all N** | **0.772** | **[0.66, 0.87]** | **+0.032 [-0.003, +0.074]** | **50** | **1,182,290** | **$0.0497** | **2.2 s** |
| windows of 10 + final Choice (50 per request cap) | 0.751 | [0.64, 0.85] | +0.011 [-0.038, +0.059] | 550 | 1,687,840 | $0.0709 | 13.0 s |

<!-- /generated: rank-by-n -->

★ = cheapest row within 3% of the brute force's score whose change is not significantly negative.

**Result.** At every list length, one Choice question over all N abstracts scored the same as judging each abstract on its own: at N=100 0.772 against 0.740, a difference of +0.032 with a 95% interval of [-0.003, +0.074]. The intervals include zero at every N, so these data show no difference in quality (and with 50 claims could not rule out a loss of a few hundredths either). What it saves is clear: at N=100, 50 requests instead of 200, 17% lower cost and 2.2 s instead of 5.4 s. Splitting the candidates into windows (needed only when a request cannot hold them all) made things worse: 550 requests, 13.0 s and 118% of the brute force's cost for no gain in score. Both judgment-based orders beat the free BM25 order, by about 0.09 to 0.11 nDCG@10 (intervals exclude zero). One model, 50 claims, one run; see the other runs below.

![One question over all candidates matches one judgment per candidate, at a quarter of the requests at N=100; windows are slower than either.](figures/rank.png)

*One question over all candidates matches one judgment per candidate, at a quarter of the requests at N=100; windows are slower than either.*

More runs (smaller samples; d1.2-ultra has no N=100 run). *Change* is the variant's nDCG@10 minus the per-pair run's, with its 95% interval:

<!-- generated: rank-more-runs -->

| Model | Seed | Claims | N | Variant | Per pair nDCG@10 | Variant nDCG@10 | Change | Requests | Cost |
|---|---|---|---|---|---|---|---|---|---|
| jev-1.14.0 | 0 | 50 | 10 | one Choice | 0.717 | 0.722 | +0.005 [-0.029, +0.039] | 50 → 50 | -13% |
| jev-1.14.0 | 0 | 50 | 50 | one Choice | 0.717 | 0.717 | -0.000 [-0.037, +0.037] | 100 → 50 | -16% |
| jev-1.14.0 | 0 | 50 | 100 | one Choice | 0.740 | 0.772 | +0.032 [-0.003, +0.074] | 200 → 50 | -17% |
| jev-1.14.0 | 0 | 50 | 100 | windows | 0.740 | 0.751 | +0.011 [-0.038, +0.059] | 200 → 550 | +18% |
| jev-1.14.0 | 1 | 30 | 10 | one Choice | 0.692 | 0.701 | +0.009 [+0.000, +0.027] | 30 → 30 | -13% |
| jev-1.14.0 | 1 | 30 | 50 | one Choice | 0.748 | 0.772 | +0.024 [+0.000, +0.056] | 60 → 30 | -16% |
| jev-1.14.0 | 1 | 30 | 100 | one Choice | 0.761 | 0.788 | +0.028 [-0.025, +0.072] | 120 → 30 | -17% |
| jev-1.14.0 | 1 | 30 | 100 | windows | 0.761 | 0.768 | +0.007 [-0.056, +0.056] | 120 → 330 | +18% |
| jev-1.14.0 | 2 | 30 | 10 | one Choice | 0.738 | 0.750 | +0.012 [+0.000, +0.037] | 30 → 30 | -13% |
| jev-1.14.0 | 2 | 30 | 50 | one Choice | 0.793 | 0.815 | +0.022 [-0.027, +0.081] | 60 → 30 | -16% |
| jev-1.14.0 | 2 | 30 | 100 | one Choice | 0.814 | 0.848 | +0.034 [+0.000, +0.085] | 120 → 30 | -17% |
| jev-1.14.0 | 2 | 30 | 100 | windows | 0.814 | 0.837 | +0.024 [-0.022, +0.077] | 120 → 330 | +18% |
| jev-1.14.0 | 11 | 50 | 100 | one Choice | 0.678 | 0.695 | +0.018 [-0.020, +0.053] | 200 → 50 | -18% |
| jev-1.14.0 | 11 | 50 | 100 | windows | 0.678 | 0.692 | +0.015 [-0.029, +0.055] | 200 → 550 | +18% |
| jev-1.14.0 | 12 | 50 | 100 | one Choice | 0.757 | 0.844 | +0.086 [+0.031, +0.141] | 200 → 50 | -17% |
| jev-1.14.0 | 12 | 50 | 100 | windows | 0.757 | 0.841 | +0.084 [+0.031, +0.140] | 200 → 550 | +18% |
| liquid/d1.2-ultra | 1 | 25 | 10 | one Choice | 0.741 | 0.743 | +0.002 [-0.024, +0.029] | 25 → 25 | -21% |
| liquid/d1.2-ultra | 1 | 25 | 50 | one Choice | 0.815 | 0.805 | -0.010 [-0.063, +0.028] | 50 → 25 | -24% |
| perplexity/pplx-decider-v1.2 | 1 | 25 | 10 | one Choice | 0.750 | 0.728 | -0.023 [-0.059, +0.000] | 25 → 25 | -21% |
| perplexity/pplx-decider-v1.2 | 1 | 25 | 50 | one Choice | 0.800 | 0.820 | +0.020 [-0.010, +0.066] | 50 → 25 | -23% |
| subq-snap-1.3 | 1 | 25 | 10 | one Choice | 0.750 | 0.731 | -0.020 [-0.055, +0.000] | 25 → 25 | -20% |
| subq-snap-1.3 | 1 | 25 | 50 | one Choice | 0.820 | 0.796 | -0.024 [-0.068, +0.008] | 50 → 25 | -22% |
| subq-snap-1.3 | 2 | 25 | 10 | one Choice | 0.700 | 0.715 | +0.015 [+0.000, +0.044] | 25 → 25 | -21% |
| subq-snap-1.3 | 2 | 25 | 50 | one Choice | 0.778 | 0.783 | +0.005 [-0.018, +0.040] | 50 → 25 | -22% |
| subq-snap-1.3 | 3 | 25 | 10 | one Choice | 0.765 | 0.759 | -0.005 [-0.060, +0.044] | 25 → 25 | -20% |
| subq-snap-1.3 | 3 | 25 | 50 | one Choice | 0.745 | 0.759 | +0.015 [-0.016, +0.060] | 50 → 25 | -22% |
| subq-snap-1.3 | 4 | 25 | 10 | one Choice | 0.787 | 0.754 | -0.033 [-0.081, -0.001] | 25 → 25 | -20% |
| subq-snap-1.3 | 4 | 25 | 50 | one Choice | 0.798 | 0.786 | -0.012 [-0.060, +0.021] | 50 → 25 | -23% |
| subq-snap-1.3 | 5 | 25 | 10 | one Choice | 0.725 | 0.723 | -0.003 [-0.068, +0.060] | 25 → 25 | -20% |
| subq-snap-1.3 | 5 | 25 | 50 | one Choice | 0.670 | 0.729 | +0.059 [-0.001, +0.130] | 50 → 25 | -22% |

<!-- /generated: rank-more-runs -->

One Choice is ahead at N=100 on every Jev seed (+0.018 to +0.086), but most intervals touch or include zero: only 2 of 20 intervals in this table exclude zero (the largest gain is seed 12). On d1.2-ultra the difference is within noise. On the third model it is -0.023 at N=10 and +0.020 at N=50, with intervals that include zero or only touch it. Windows cost more than the per-pair run on every seed. Earlier runs of this benchmark put the claim in the question text instead of in each item and scored the per-pair run lower, which had made the single Choice look better; the per-pair prompt matters as much as the method.

#### 4.3.1 Does the order of the candidates matter?

On two Jev samples (N=100), the one-Choice question was asked three more times with the candidates in a different random order. *Change* is the shuffled run's nDCG@10 minus the original order's, with its paired 95% interval over claims; *Same top pick* is the share of claims whose first-ranked abstract is the same as in the original order.

<!-- generated: rank-shuffles -->

| Seed | Run | Original order nDCG@10 | Shuffled nDCG@10 | Change | Same top pick |
|---|---|---|---|---|---|
| 11 | shuffle 1 | 0.695 | 0.707 | +0.012 [-0.001, +0.029] | 92% |
| 11 | shuffle 2 | 0.695 | 0.708 | +0.013 [+0.000, +0.029] | 94% |
| 11 | shuffle 3 | 0.695 | 0.700 | +0.005 [-0.017, +0.026] | 94% |
| 12 | shuffle 1 | 0.844 | 0.836 | -0.008 [-0.034, +0.014] | 84% |
| 12 | shuffle 2 | 0.844 | 0.834 | -0.010 [-0.044, +0.024] | 88% |
| 12 | shuffle 3 | 0.844 | 0.817 | -0.027 [-0.068, +0.010] | 84% |

<!-- /generated: rank-shuffles -->

Shuffling moves nDCG@10 by -0.027 to +0.013, and every interval includes 0 or only just reaches it. The top pick changes for 6% to 16% of the claims. These runs have no repeat of the identical question; the table below adds that repeat baseline.

**Against a repeat of the identical question.** A later run (`run.py run rank-order`) asked the one-Choice question at N=100 on the claims of seeds 11 and 12 in the original BM25 order, again in the identical order (the repeat), and with the candidates shuffled, on all three models. The comparison models ran all 50 claims of each sample with two shuffles. Jev ran only the first 20 claims of each sample with one shuffle, because a hard cap on the API budget allowed no more, so its original-order nDCG@10 differs from the 50-claim values in the table above. On liquid/d1.2-ultra seed 12 both shuffled runs failed (`ExceptionGroup: unhandled errors in a TaskGroup`, recorded under `errors` in the result file), so that sample has only the repeat. *Same top pick* compares each run's first-ranked abstract with the original order's; *Change* is the run's nDCG@10 minus the original order's, with its paired 95% interval over claims.

<!-- generated: rank-order -->

| Model | Seed | Claims | Run | Same top pick as the original order | nDCG@10: original → run | Change [95%] |
|---|---|---|---|---|---|---|
| jev-1.14.0 | 11 | 20 | repeat of the identical question | 100% (0 of 20 changed) | 0.772 → 0.773 | +0.001 [-0.006, +0.009] |
| jev-1.14.0 | 11 | 20 | shuffle 1 | 100% (0 of 20 changed) | 0.772 → 0.792 | +0.020 [-0.003, +0.061] |
| jev-1.14.0 | 12 | 20 | repeat of the identical question | 95% (1 of 20 changed) | 0.786 → 0.794 | +0.008 [+0.000, +0.023] |
| jev-1.14.0 | 12 | 20 | shuffle 1 | 90% (2 of 20 changed) | 0.786 → 0.780 | -0.005 [-0.018, +0.003] |
| liquid/d1.2-ultra | 11 | 50 | repeat of the identical question | 100% (0 of 50 changed) | 0.727 → 0.727 | +0.000 [+0.000, +0.000] |
| liquid/d1.2-ultra | 11 | 50 | shuffle 1 | 82% (9 of 50 changed) | 0.727 → 0.716 | -0.011 [-0.030, +0.005] |
| liquid/d1.2-ultra | 11 | 50 | shuffle 2 | 92% (4 of 50 changed) | 0.727 → 0.726 | -0.001 [-0.013, +0.009] |
| liquid/d1.2-ultra | 12 | 50 | repeat of the identical question | 100% (0 of 50 changed) | 0.857 → 0.857 | +0.000 [+0.000, +0.000] |
| liquid/d1.2-ultra | 12 | 50 | shuffle 1 | failed, see errors | - | - |
| liquid/d1.2-ultra | 12 | 50 | shuffle 2 | failed, see errors | - | - |
| perplexity/pplx-decider-v1.2 | 11 | 50 | repeat of the identical question | 100% (0 of 50 changed) | 0.711 → 0.711 | +0.000 [+0.000, +0.000] |
| perplexity/pplx-decider-v1.2 | 11 | 50 | shuffle 1 | 92% (4 of 50 changed) | 0.711 → 0.693 | -0.018 [-0.048, +0.007] |
| perplexity/pplx-decider-v1.2 | 11 | 50 | shuffle 2 | 84% (8 of 50 changed) | 0.711 → 0.672 | -0.039 [-0.076, -0.007] |
| perplexity/pplx-decider-v1.2 | 12 | 50 | repeat of the identical question | 100% (0 of 50 changed) | 0.843 → 0.843 | +0.000 [+0.000, +0.000] |
| perplexity/pplx-decider-v1.2 | 12 | 50 | shuffle 1 | 84% (8 of 50 changed) | 0.843 → 0.842 | -0.001 [-0.025, +0.024] |
| perplexity/pplx-decider-v1.2 | 12 | 50 | shuffle 2 | 88% (6 of 50 changed) | 0.843 → 0.835 | -0.008 [-0.032, +0.014] |
| subq-snap-1.3 | 11 | 50 | repeat of the identical question | 100% (0 of 50 changed) | 0.695 → 0.695 | +0.000 [+0.000, +0.000] |
| subq-snap-1.3 | 11 | 50 | shuffle 1 | 100% (0 of 50 changed) | 0.695 → 0.695 | +0.000 [+0.000, +0.000] |
| subq-snap-1.3 | 11 | 50 | shuffle 2 | 100% (0 of 50 changed) | 0.695 → 0.695 | +0.000 [+0.000, +0.000] |
| subq-snap-1.3 | 11 | 50 | shuffle 3 | 100% (0 of 50 changed) | 0.695 → 0.695 | +0.000 [+0.000, +0.000] |

<!-- /generated: rank-order -->

On both comparison models the repeat gave the same top pick and the same nDCG@10 on every claim (interval [0, 0] on every sample), so every change in their shuffled rows is an effect of the order: the top pick changed for 8% to 18% of the claims, and nDCG@10 moved by -0.039 to -0.001, with one interval excluding 0 (pplx-decider-v1.2 seed 11, shuffle 2). On Jev the repeat is not exact: it changed 1 of 20 top picks on seed 12 and none on seed 11, against 2 and none for the shuffle. Pooled over the 40 claims, the repeat kept 39 top picks and the shuffle 38, which these data cannot separate.

### 4.4 `group`: can pairs be skipped?

**Setup.** 192 [CLINC150](https://huggingface.co/datasets/clinc/clinc_oos) utterances drawn from 12 intents and shuffled; the job is to recover the intents without being told them, by judging pairs ("do these express the same intent?") and clustering the answers. **Brute force:** judge every pair (18,336 of them). **What we change:** judge only each utterance's k nearest neighbours by text embedding (the caller supplies this blocking function) and cluster with the pairs not judged left out. Model jev-1.14.0, 8 requests in flight, 50 pairs per request. Fitting the neighbour count is implemented; this benchmark runs fixed counts.

**Columns.** *ARI* (adjusted Rand index; higher is better): agreement of the found clusters with the true intents, 1.0 identical, about 0 no better than random grouping. *Clusters*: how many groups were found (the truth is 12). *Pairs judged*: how many of the 18,336 pairs were asked.

<!-- generated: group-clinc -->

| Run | ARI ↑ | Clusters | Pairs judged ↓ | Requests ↓ | Input tokens ↓ | Cost ↓ | Wall time ↓ |
|---|---|---|---|---|---|---|---|
| all pairs (brute force) | 0.571 | 79 | 18,336 (100.0%) | 367 | 1,136,767 | $0.0477 | 8.5 s |
| 3 nearest neighbours judged | 0.521 | 78 | 418 (2.3%) | 9 | 25,915 | $0.0011 | 0.3 s |
| ★ **6 nearest neighbours judged** | **0.635** | **75** | **775 (4.2%)** | **16** | **47,924** | **$0.0020** | **0.4 s** |
| 12 nearest neighbours judged | 0.596 | 80 | 1,367 (7.5%) | 28 | 84,635 | $0.0036 | 0.7 s |

<!-- /generated: group-clinc -->

**Result.** Judging only each item's 6 nearest neighbours scored 0.635 against 0.571 for all pairs, while judging 4.2% of the pairs, in 16 requests instead of 367 and 0.4 s instead of 8.5 s. A blocked run can score above the brute force because a pair that was never judged cannot vote against a cluster, while the model's "different" answers are often wrong (the all-pairs run splits the true groups into many more clusters than there are intents). Blocking at 6 to 12 neighbours is about as good as all pairs; the order among those rows is within the spread between samples (see below), so do not read 6 as better than 12. Fewer neighbours lost more. The brute force is itself weak: it finds 79 clusters for 12 true intents, with this clustering step and threshold, which means the yes/no question "do these express the same intent?" answers "different" for many truly-same pairs. So the table shows how well blocking preserves a mediocre baseline, not how good grouping is (a different clustering step or threshold scores differently). One run on 192 utterances; the clustering step (local search) was recomputed offline from the saved pair judgments.

![Judging a few percent of the pairs recovers about as much as judging every pair.](figures/group.png)

*Judging a few percent of the pairs recovers about as much as judging every pair.*

More runs: ARI for all pairs and for k nearest neighbours (local-search clustering). d1.2-ultra's sample is smaller (8 intents of 12 utterances), so its numbers are not directly comparable:

<!-- generated: group-more-runs -->

| Model | Seed | Items | All pairs | k=3 | k=6 | k=12 | Requests: all pairs → k=12 |
|---|---|---|---|---|---|---|---|
| jev-1.14.0 | 0 | 192 | 0.571 | 0.521 | 0.635 | 0.596 | 367 → 28 |
| jev-1.14.0 | 0 | 96 | 0.505 | 0.399 | 0.552 | 0.519 | 92 → 14 |
| jev-1.14.0 | 1 | 192 | 0.691 | 0.621 | 0.682 | 0.699 | 367 → 29 |
| liquid/d1.2-ultra | 0 | 96 | 0.942 | 0.791 | 0.942 | 0.955 | 92 → 14 |
| subq-snap-1.3 | 0 | 96 | 0.945 | 0.592 | 0.835 | 0.893 | 92 → 14 |
| subq-snap-1.3 | 1 | 96 | 0.938 | 0.699 | 0.772 | 0.847 | 92 → 13 |
| subq-snap-1.3 | 2 | 96 | 0.970 | 0.723 | 0.833 | 0.869 | 92 → 13 |
| subq-snap-1.3 | 3 | 96 | 0.913 | 0.590 | 0.659 | 0.829 | 92 → 14 |
| subq-snap-1.3 | 4 | 96 | 0.978 | 0.817 | 0.917 | 0.941 | 92 → 14 |

<!-- /generated: group-more-runs -->

Jev's low ARI here comes from the wording of the question, not from the reshaping: with a description of what "same" means it matches d1.2-ultra (section 4.8.5). d1.2-ultra's pair answers cluster far better (ARI 0.94 on its sample), and blocking at 12 neighbours then matches it, but the sample is half the size. Across the two Jev samples the all-pairs score moves from 0.57 to 0.69, which shows how much a single sample can shift these numbers.

**With a fitted plan.** `Group.fit` runs the blocker on all items, judges a sample of anchor items against their neighbours up to the largest count it may ask for (50, or 30 for the smaller sample), clusters the anchors with only the nearest k neighbours and with all of them, and keeps the smallest k whose clustering agrees with the larger one (adjusted Rand index at least 0.9, by a conservative lower bound over resampled anchors):

<!-- generated: group-fitted-plan -->

| Model | Run | ARI ↑ | Pairs judged ↓ | Requests ↓ | Input tokens ↓ | Cost ↓ | Wall time ↓ |
|---|---|---|---|---|---|---|---|
| jev-1.14.0 | all pairs (brute force, 192 items) | 0.571 | 100% | 367 | 1,136,767 | $0.0477 | 8.5 s |
| jev-1.14.0 | with the fitted plan (25 neighbours) | 0.595 | 15.8% | 59 | 180,002 | $0.0076 | 1.8 s |
| jev-1.14.0 | fitting the plan (once, 60 anchors) | - | 2,670 pairs | 54 | 166,592 | $0.0070 | 1.5 s |
| liquid/d1.2-ultra | all pairs (brute force, 96 items) | 0.942 | 100% | 92 | 307,782 | $0.0129 | 4.6 s |
| liquid/d1.2-ultra | with the fitted plan (25 neighbours) | 0.942 | 33.5% | 32 | 103,013 | $0.0043 | 1.6 s |
| liquid/d1.2-ultra | fitting the plan (once, 60 anchors) | - | 1,146 pairs | 23 | 77,746 | $0.0033 | 2.1 s |
| subq-snap-1.3 | all pairs (brute force, 96 items) | 0.945 | 100% | 92 | 318,314 | $0.0134 | 4.7 s |
| subq-snap-1.3 | with the fitted plan (6 neighbours) | 0.841 | 8.2% | 9 | 26,021 | $0.0011 | 0.8 s |
| subq-snap-1.3 | fitting the plan (once, 60 anchors) | - | 1,146 pairs | 23 | 80,404 | $0.0034 | 1.5 s |
| subq-snap-1.3 | all pairs (brute force, 96 items) | 0.938 | 100% | 92 | 288,313 | $0.0121 | 4.3 s |
| subq-snap-1.3 | with the fitted plan (12 neighbours) | 0.855 | 14.0% | 14 | 40,248 | $0.0017 | 1.0 s |
| subq-snap-1.3 | fitting the plan (once, 60 anchors) | - | 1,190 pairs | 24 | 75,052 | $0.0032 | 1.2 s |
| subq-snap-1.3 | all pairs (brute force, 96 items) | 0.970 | 100% | 92 | 290,544 | $0.0122 | 4.3 s |
| subq-snap-1.3 | with the fitted plan (3 neighbours) | 0.736 | 4.5% | 6 | 13,185 | $0.0006 | 0.6 s |
| subq-snap-1.3 | fitting the plan (once, 60 anchors) | - | 1,117 pairs | 23 | 71,407 | $0.0030 | 1.2 s |
| subq-snap-1.3 | all pairs (brute force, 96 items) | 0.913 | 100% | 92 | 304,634 | $0.0128 | 4.3 s |
| subq-snap-1.3 | with the fitted plan (6 neighbours) | 0.685 | 8.2% | 9 | 25,127 | $0.0011 | 0.7 s |
| subq-snap-1.3 | fitting the plan (once, 60 anchors) | - | 1,183 pairs | 24 | 79,130 | $0.0033 | 1.3 s |
| subq-snap-1.3 | all pairs (brute force, 96 items) | 0.978 | 100% | 92 | 325,344 | $0.0137 | 4.3 s |
| subq-snap-1.3 | with the fitted plan (3 neighbours) | 0.801 | 4.5% | 6 | 14,929 | $0.0006 | 0.6 s |
| subq-snap-1.3 | fitting the plan (once, 60 anchors) | - | 1,192 pairs | 24 | 85,184 | $0.0036 | 1.5 s |

<!-- /generated: group-fitted-plan -->

On Jev the fit asked for 25 neighbours (the 12-neighbour estimate, 0.895 with a lower bound of 0.862, fell just under the 0.9 bar), so the fitted run judged 16% of all pairs instead of the 33% the earlier pair-recall estimator needed, and scored 0.595 against 0.571 for all pairs; a fixed 12 neighbours scores the same on 7% of the pairs and a fixed 6 scores 0.636 on 4%. On d1.2-ultra it asked for 25 of the 30 it was allowed and judged a third of all pairs for the same ARI as all pairs. So the fit now costs about half what it did, but it still asks for about twice the neighbours that clustering needs: agreement with the clustering at the maximum is a safe guide, not a tight one. On subq-snap-1.3 it was the opposite, on all five samples: the fit asked for 6, 12, 3, 6 and 3 neighbours, and the fitted runs kept only 76%, 91%, 75%, 89% and 82% of the all-pairs ARI (none within the 3% tolerance; all pairs score 0.91 to 0.98), because the anchors' agreement with the clustering at the maximum number of neighbours does not bound the loss against all pairs, and this model's pair answers need more neighbours than that agreement suggests (a fixed 12 neighbours keeps 90% to 96%). With the improved question of section 4.4.1, 6 neighbours stay within 3% on only 2 of the 5 samples. Run offline on the saved judgments of the three samples with five fit seeds each, the same estimator chose 6 or 12 every time, so the live picks here are within its seed-to-seed spread (and the tolerance of 0.9 was tuned on those three samples).

The same offline replay on the five subq-snap-1.3 samples does not reproduce the live losses: it chose 3 to 25 neighbours, and the chosen count's ARI against gold is at most 0.09 below the best count's. The replay answers every fit question from the saved all-pairs judgments, which assumes a pair gets the same answer whatever else shares its request. That holds on Jev and d1.2-ultra and not on subq-snap-1.3. `group-composition-offline` compares each pair's decision in the all-pairs run with its decision in the neighbour runs: it changes for 1.0% to 1.5% of pairs on Jev, 3.1% on d1.2-ultra and 10.2% to 19.2% on subq-snap-1.3. The fit's agreement estimate compares clusterings built from pairs judged in one composition, so it cannot see what a run that judges them in another composition loses. A guard against this has to compare answers across compositions (it would re-ask a sample of already judged pairs next to different pairs and refuse the plan when decisions flip more than they do on repeats), and it can only be validated with live runs on this model, which are free. The offline numbers separate the models cleanly (3.1% against 10.2%), so the signal exists.

#### 4.4.1 With the improved question

The same comparison with the question and criteria that fixed Jev's low scores (section 4.8.5): ARI for all pairs and for 3, 6 and 12 nearest neighbours, on 192 utterances (Jev) or 96 (d1.2-ultra and subq-snap-1.3; pplx-decider-v1.2 was not run with the plain question).

<!-- generated: group-improved -->

| Model | Seed | Items | All pairs | k=3 | k=6 | k=12 | Requests: all pairs → k=6 |
|---|---|---|---|---|---|---|---|
| jev-1.14.0 | 0 | 192 (12 intents) | 0.960 | 0.866 | 0.971 | 0.966 | 367 → 16 |
| jev-1.14.0 | 2 | 192 (12 intents) | 0.975 | 0.939 | 0.964 | 0.969 | 367 → 16 |
| jev-1.14.0 | 3 | 192 (12 intents) | 1.000 | 0.964 | 0.994 | 1.000 | 367 → 16 |
| liquid/d1.2-ultra | 0 | 96 (8 intents) | 0.976 | 0.865 | 0.976 | 0.976 | 92 → 8 |
| perplexity/pplx-decider-v1.2 | 0 | 96 (8 intents) | 0.988 | 0.874 | 0.988 | 0.988 | 92 → 8 |
| subq-snap-1.3 | 0 | 96 (8 intents) | 0.988 | 0.860 | 0.988 | 0.976 | 92 → 8 |
| subq-snap-1.3 | 1 | 96 (8 intents) | 0.988 | 0.925 | 0.907 | 0.938 | 92 → 8 |
| subq-snap-1.3 | 2 | 96 (8 intents) | 1.000 | 0.909 | 0.970 | 0.970 | 92 → 8 |
| subq-snap-1.3 | 3 | 96 (8 intents) | 1.000 | 0.877 | 0.942 | 0.961 | 92 → 8 |
| subq-snap-1.3 | 4 | 96 (8 intents) | 0.988 | 0.859 | 0.941 | 0.929 | 92 → 8 |

<!-- /generated: group-improved -->

With this question the brute force is no longer weak (ARI 0.96 to 1.00 on Jev), and blocking at 6 to 12 neighbours matches it, but never meaningfully beats it: the largest gain of a blocked run over all pairs is +0.011 (seed 0, jev-1.14.0), against +0.064 under the plain question. So the blocked scores above the brute force in the plain-question rows above came from the weak wording, not from blocking itself. Those rows stay because section 4.4 and its figure are built on the plain question; the overview chart and the Model comparison tables use this improved question. Three neighbours lose 0.04 to 0.11 on every model.

### 4.5 `match`: can two lists be lined up without judging every pair?

**Setup.** 100 product listings from one shop (Abt) are lined up one-to-one against 200 listings from another (Buy) that contain every partner plus 100 listings with no partner on the left (the [Abt-Buy](https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution) entity-matching benchmark, one-to-one subsample; the data is downloaded at runtime). The question is "do these two product listings describe the same product?" **Brute force:** judge all pairs and pick the best one-to-one assignment. **What we change:** judge only each left record's k nearest right records by text embedding (the caller's blocking function, not part of jephos), or the neighbour count `Match.fit` chooses. Model jev-1.14.0, 8 requests in flight, 50 pairs per request.

**Columns.** *Precision*: the share of the pairs returned that are right; *recall*: the share of the true pairs that were found; *F1*: their harmonic mean (all higher is better). *Pairs judged*: how many of the pairs were asked.

<!-- generated: match-abtbuy -->

| Run | Precision ↑ | Recall ↑ | F1 ↑ | Pairs judged ↓ | Requests ↓ | Input tokens ↓ | Cost ↓ | Wall time ↓ |
|---|---|---|---|---|---|---|---|---|
| all pairs (brute force, 20,000 pairs) | 1.000 | 0.920 | 0.958 | 20,000 (100.0%) | 400 | 1,735,300 | $0.0729 | 9.8 s |
| 1 nearest neighbour | 0.989 | 0.870 | 0.925 | 100 (0.5%) | 2 | 8,545 | $0.0004 | 0.2 s |
| ★ **3 nearest** | **1.000** | **0.900** | **0.947** | **300 (1.5%)** | **6** | **25,912** | **$0.0011** | **0.2 s** |
| 5 nearest | 1.000 | 0.920 | 0.958 | 500 (2.5%) | 10 | 43,254 | $0.0018 | 0.4 s |
| 10 nearest | 1.000 | 0.920 | 0.958 | 1,000 (5.0%) | 20 | 86,311 | $0.0036 | 0.9 s |
| with the fitted plan (6 nearest) | 1.000 | 0.920 | 0.958 | 600 (3.0%) | 13 | 51,959 | $0.0022 | 0.5 s |
| fitting the plan (once, on 60 left records) | - | - | - | 1,200 | 24 | 103,582 | $0.0043 | 0.7 s |

<!-- /generated: match-abtbuy -->

★ = cheapest blocked row whose F1 is within 3% of the brute force's.

**Result.** Judging only each record's 3 nearest candidates (by text embedding) found the same matches as judging all 20,000 pairs (0.947 F1 against 0.958), in 300 pairs, 6 requests and 0.2 s instead of 400 requests and 9.8 s, at 1.5% of the tokens. The fit chose 6 neighbours and matched the brute force's F1 exactly at 3.0% of the pairs; fitting itself cost $0.0043. This benchmark is easy: product names usually carry the model code on both sides, so the true partner is already among the 5 nearest by embedding for every record, and the brute force itself is limited by recall (it declines 8 of 100 pairs the gold says match), not by wrong matches. The assignment step makes no difference when no two left records compete for a partner, which was the case here for Jev; on d1.2-ultra's smaller sample greedy and optimal one-to-one assignment picked different pairs (optimal maximises the total of P(match) minus the threshold, which is not the same as the number of correct pairs). One run on a 100 by 200 subsample; a d1.2-ultra on 60 by 100.

![Matching: blocking to the nearest few candidates loses nothing here at a few percent of the pairs.](figures/match.png)

*Matching: blocking to the nearest few candidates loses nothing here at a few percent of the pairs.*

More runs (F1 of the brute force, of 3 nearest neighbours, and of the fitted plan; d1.2-ultra's sample is smaller):

<!-- generated: match-more-runs -->

| Model | Sample | All pairs F1 | 3 neighbours F1 | Fitted plan F1 | Requests: all pairs → 3 neighbours | Tokens: all pairs → 3 neighbours |
|---|---|---|---|---|---|---|
| jev-1.14.0 | 100 x 200 | 0.958 | 0.947 (1.5% of pairs) | 6 neighbours: 0.958 (3.0% of pairs) | 400 → 6 | 1,735,300 → 25,912 |
| liquid/d1.2-ultra | 60 x 100 | 0.949 | 0.949 (3.0% of pairs) | 3 neighbours: 0.949 (3.0% of pairs) | 120 → 4 | 521,880 → 15,468 |
| perplexity/pplx-decider-v1.2 | 60 x 100 | 0.931 | 0.957 (3.0% of pairs) | 3 neighbours: 0.966 (3.0% of pairs) | 120 → 4 | 555,860 → 16,509 |
| subq-snap-1.3 | 60 x 100 | 0.949 | 0.957 (3.0% of pairs) | 3 neighbours: 0.922 (3.0% of pairs) | 120 → 4 | 555,740 → 16,505 |
| subq-snap-1.3 | 60 x 100 | 0.957 | 0.957 (3.0% of pairs) | 3 neighbours: 0.957 (3.0% of pairs) | 120 → 4 | 565,540 → 17,072 |
| subq-snap-1.3 | 60 x 100 | 0.983 | 0.974 (3.0% of pairs) | 6 neighbours: 0.983 (6.0% of pairs) | 120 → 4 | 565,940 → 17,135 |
| subq-snap-1.3 | 60 x 100 | 0.966 | 0.957 (3.0% of pairs) | 3 neighbours: 0.957 (3.0% of pairs) | 120 → 4 | 541,640 → 16,105 |
| subq-snap-1.3 | 60 x 100 | 0.983 | 0.983 (3.0% of pairs) | 3 neighbours: 0.974 (3.0% of pairs) | 120 → 4 | 546,640 → 16,228 |

<!-- /generated: match-more-runs -->

Assignment variants on the same pair probabilities (recomputed from each all-pairs run, no new requests):

<!-- generated: match-assignment -->

| Model | Assignment | Precision ↑ | Recall ↑ | F1 ↑ | Pairs returned |
|---|---|---|---|---|---|
| jev-1.14.0 | optimal one-to-one | 1.000 | 0.920 | 0.958 | 92 |
| jev-1.14.0 | greedy one-to-one | 1.000 | 0.920 | 0.958 | 92 |
| jev-1.14.0 | many-to-one | 1.000 | 0.920 | 0.958 | 92 |
| liquid/d1.2-ultra | optimal one-to-one | 0.966 | 0.933 | 0.949 | 58 |
| liquid/d1.2-ultra | greedy one-to-one | 1.000 | 0.967 | 0.983 | 58 |
| liquid/d1.2-ultra | many-to-one | 0.983 | 0.950 | 0.966 | 58 |
| perplexity/pplx-decider-v1.2 | optimal one-to-one | 0.964 | 0.900 | 0.931 | 56 |
| perplexity/pplx-decider-v1.2 | greedy one-to-one | 1.000 | 0.933 | 0.966 | 56 |
| perplexity/pplx-decider-v1.2 | many-to-one | 0.982 | 0.917 | 0.948 | 56 |
| subq-snap-1.3 | optimal one-to-one | 0.966 | 0.933 | 0.949 | 58 |
| subq-snap-1.3 | greedy one-to-one | 1.000 | 0.967 | 0.983 | 58 |
| subq-snap-1.3 | many-to-one | 0.983 | 0.950 | 0.966 | 58 |
| subq-snap-1.3 | optimal one-to-one | 1.000 | 0.917 | 0.957 | 55 |
| subq-snap-1.3 | greedy one-to-one | 1.000 | 0.917 | 0.957 | 55 |
| subq-snap-1.3 | many-to-one | 1.000 | 0.917 | 0.957 | 55 |
| subq-snap-1.3 | optimal one-to-one | 1.000 | 0.967 | 0.983 | 58 |
| subq-snap-1.3 | greedy one-to-one | 1.000 | 0.967 | 0.983 | 58 |
| subq-snap-1.3 | many-to-one | 1.000 | 0.967 | 0.983 | 58 |
| subq-snap-1.3 | optimal one-to-one | 1.000 | 0.933 | 0.966 | 56 |
| subq-snap-1.3 | greedy one-to-one | 1.000 | 0.933 | 0.966 | 56 |
| subq-snap-1.3 | many-to-one | 1.000 | 0.933 | 0.966 | 56 |
| subq-snap-1.3 | optimal one-to-one | 1.000 | 0.967 | 0.983 | 58 |
| subq-snap-1.3 | greedy one-to-one | 1.000 | 0.967 | 0.983 | 58 |
| subq-snap-1.3 | many-to-one | 0.983 | 0.967 | 0.975 | 59 |

<!-- /generated: match-assignment -->

### 4.6 `minimize`: can an input be shrunk with fewer rounds? (simulated)

**Setup.** An input of n lines in which exactly two lines matter; a simulated judge answers "does this input still show the problem?" correctly except that it flips its verdict with the stated probability (noise). No model is involved. **Baseline:** classic sequential delta debugging against the same judge, which asks one question at a time. **What we change:** ask every candidate reduction of a round together (and optionally several times, "votes"), then confirm the result.

**Columns.** *Exact*: the share of 50 trials that ended on exactly the two required lines (higher is better); in brackets, the average number of judgments (lower is better). *Steps*: how many times the algorithm had to wait for answers, which stands in for latency (jephos / sequential).

<!-- generated: minimize-sim -->

| Lines | Noise | jephos, 1 vote: exact (judgments) | 3 votes | 5 votes | Sequential baseline: exact (judgments) | Steps, 1 vote: jephos vs sequential |
|---|---|---|---|---|---|---|
| 64 | 0% | 100% (47) | 100% (142) | 100% (237) | 100% (66) | 11 vs 66 |
| 64 | 2% | 60% (55) | 100% (142) | 100% (237) | 34% (55) | 10 vs 55 |
| 64 | 5% | 34% (48) | 88% (142) | 100% (237) | 4% (40) | 9 vs 40 |
| 256 | 0% | 100% (67) | 100% (202) | 100% (337) | 100% (96) | 15 vs 96 |
| 256 | 2% | 48% (85) | 100% (202) | 100% (337) | 24% (86) | 13 vs 86 |
| 256 | 5% | 16% (70) | 82% (206) | 100% (337) | 2% (58) | 12 vs 58 |
| 1024 | 0% | 100% (87) | 100% (262) | 100% (437) | 100% (126) | 19 vs 126 |
| 1024 | 2% | 40% (136) | 100% (262) | 100% (437) | 12% (113) | 16 vs 113 |
| 1024 | 5% | 8% (98) | 78% (311) | 98% (437) | 2% (79) | 14 vs 79 |

<!-- /generated: minimize-sim -->

**Result.** With a perfect judge, batching all candidate reductions into one round found exactly the two required lines every time using 30% fewer judgments and about 6x fewer sequential steps than classic delta debugging, which is the speed-up that matters when each step is a network round trip. With a judge that gets 2% of verdicts wrong, one vote per candidate finds the right lines in only 48% of runs at 256 lines (the one-at-a-time baseline: 24%); asking each candidate three times and averaging raises that to 100%, at three times the judgments. This is a simulation: the errors here are independent coin flips, which is the easiest case for repeating a question; a real model tends to repeat its own mistakes, so real gains from votes will be smaller. No real model was run on this primitive.

![Batching cuts the waiting steps about six-fold; repeated judgments recover most of what noise destroys.](figures/minimize.png)

*Batching cuts the waiting steps about six-fold; repeated judgments recover most of what noise destroys.*

### 4.7 `search`: how wide a beam does a tree walk need? (simulated)

**Setup.** A tree with 512 leaves (8 children per node, 3 levels); each of 400 items has a true leaf; at each node a simulated model picks the child that contains it with probability 1 minus the per-node error, and on a path that has already gone wrong (no child contains the leaf) it picks a child at random. **Baseline:** none; a flat question over all leaves is not possible here. **What we vary:** the beam, the number of paths kept alive at each level.

**Columns.** *Leaf accuracy* (higher is better): the share of items whose found leaf is the true one. *Judgments per item* (lower is better); items with identical text share judgments, so this is an average over all input items.

<!-- generated: search-sim -->

| Per-node error | Beam | Leaf accuracy ↑ | Judgments per item ↓ |
|---|---|---|---|
| 0.05 per node | 1 | 88.0% | 2.12 |
| ★ **0.05 per node** | **2** | **94.5%** | **3.52** |
| 0.05 per node | 3 | 94.5% | 4.93 |
| 0.1 per node | 1 | 77.0% | 2.12 |
| ★ **0.1 per node** | **2** | **92.7%** | **3.52** |
| 0.1 per node | 3 | 92.7% | 4.93 |
| 0.2 per node | 1 | 48.5% | 2.12 |
| ★ **0.2 per node** | **2** | **81.2%** | **3.52** |
| 0.2 per node | 3 | 81.2% | 4.93 |

<!-- /generated: search-sim -->

★ = the narrowest beam within 3% of the best accuracy at that error rate.

**Result.** A beam of 1 (always follow the single best child) finds the right leaf 88% of the time when the simulated model errs 5% of the time at each level; keeping the best two paths alive raises that to 94.5% for 1.7x the judgments, and a third path adds nothing (94.5%). The pattern is the same at 10% and 20% error, and the gain from the second path grows with the error: 77.0% to 92.7% at 10%, 48.5% to 81.2% at 20%. There is no brute-force row: a tree with 512 leaves cannot be asked as one flat pick-one-of-512 question (one question holds at most 255 options), which is the reason to walk a tree at all. Simulated; the one real tree walk (section 4.8.4) is small enough for a flat Choice, so the case of more than 255 leaves rests on this simulation only.

![A second path per item repairs most early mistakes; a third adds cost without benefit.](figures/search.png)

*A second path per item repairs most early mistakes; a third adds cost without benefit.*

### 4.8 More datasets

Six further experiments, chosen to test the findings above on data from outside the first ones. Each is one run on a small sample with a small cost, and the comparison models' samples are the smallest, so read their numbers as a warning sign, not a measurement.

#### 4.8.1 Many questions about one document (EvalSafe O*NET)

**Setup.** [EvalSafe O*NET](https://huggingface.co/datasets/typesafeAI/evalsafe-onet) (TypeSafe, Apache-2.0) has synthetic workplace documents with 50 yes/no, ordinal and choice questions each, and a reference answer for every question from the consensus of two other models. This is the setting the library's request packing was made for: a request carries one document once and up to N of its questions. 6 documents (288 questions: 150 yes/no, 96 ordinal, 42 choice) were asked one question per request (brute force) and packed 5, 10, 25 and 50 per request; questions the two reference models disagreed on are left out. The brute force was repeated on 3 documents to measure the model's own noise. Second model: 3 documents.

**Columns.** *Differs from brute force*: the share of questions whose top answer is not the same as in the first one-per-request run. *Agrees with reference*: the share of questions whose top answer is the reference consensus (not a measure of correctness, since the reference is itself model-made). 

<!-- generated: onet-questions -->

| Model | Run | Differs from brute force ↓ | Agrees with reference ↑ | Requests ↓ | Input tokens ↓ | Cost ↓ | Wall time ↓ |
|---|---|---|---|---|---|---|---|
| jev-1.14.0 | 1 per request (brute force, 288 questions) | - | 0.833 | 288 | 598,060 | $0.0251 | 22.5 s |
| jev-1.14.0 | 1 per request again (first 138 questions) | 2.2% | 0.833 | 138 | 320,005 | - | - |
| jev-1.14.0 | 5 per request | 1.7% | 0.830 | 58 | 162,070 | $0.0068 | 6.1 s |
| jev-1.14.0 | 25 per request | 2.1% | 0.826 | 12 | 74,872 | $0.0031 | 2.0 s |
| jev-1.14.0 | 50 per request | 2.1% | 0.833 | 6 | 63,095 | $0.0026 | 1.6 s |
| liquid/d1.2-ultra | 1 per request (brute force, 138 questions) | - | 0.775 | 138 | 265,427 | $0.0111 | 15.1 s |
| liquid/d1.2-ultra | 1 per request again (first 38 questions) | 0.0% | 0.737 | 38 | 127,582 | - | - |
| liquid/d1.2-ultra | 5 per request | 8.7% | 0.768 | 28 | 72,537 | $0.0030 | 3.0 s |
| liquid/d1.2-ultra | 25 per request | 12.3% | 0.761 | 6 | 33,959 | $0.0014 | 1.8 s |
| liquid/d1.2-ultra | 50 per request | 13.0% | 0.761 | 3 | 28,338 | $0.0012 | 1.9 s |
| perplexity/pplx-decider-v1.2 | 1 per request (brute force, 138 questions) | - | 0.739 | 138 | 282,119 | $0.0056 | 13.0 s |
| perplexity/pplx-decider-v1.2 | 1 per request again (first 38 questions) | 0.0% | 0.605 | 38 | 129,135 | - | - |
| perplexity/pplx-decider-v1.2 | 5 per request | 10.9% | 0.739 | 28 | 76,979 | $0.0015 | 3.3 s |
| perplexity/pplx-decider-v1.2 | 25 per request | 10.1% | 0.746 | 6 | 36,029 | $0.0007 | 2.0 s |
| perplexity/pplx-decider-v1.2 | 50 per request | 10.9% | 0.732 | 3 | 30,123 | $0.0006 | 2.8 s |
| subq-snap-1.3 | 1 per request (brute force, 138 questions) | - | 0.812 | 138 | 282,119 | $0.0118 | 13.3 s |
| subq-snap-1.3 | 1 per request again (first 38 questions) | 0.0% | 0.789 | 38 | 129,135 | - | - |
| subq-snap-1.3 | 5 per request | 10.1% | 0.804 | 28 | 76,979 | $0.0032 | 3.2 s |
| subq-snap-1.3 | 25 per request | 16.7% | 0.739 | 6 | 36,029 | $0.0015 | 2.2 s |
| subq-snap-1.3 | 50 per request | 21.0% | 0.790 | 3 | 30,123 | $0.0013 | 1.4 s |
| subq-snap-1.3 | 1 per request (brute force, 150 questions) | - | 0.813 | 150 | 496,525 | $0.0209 | 11.8 s |
| subq-snap-1.3 | 1 per request again (first 50 questions) | 0.0% | 0.760 | 50 | 328,232 | - | - |
| subq-snap-1.3 | 5 per request | 6.7% | 0.807 | 30 | 114,245 | $0.0048 | 3.0 s |
| subq-snap-1.3 | 25 per request | 12.0% | 0.847 | 6 | 37,879 | $0.0016 | 1.4 s |
| subq-snap-1.3 | 50 per request | 10.7% | 0.853 | 3 | 28,352 | $0.0012 | 1.3 s |
| subq-snap-1.3 | 1 per request (brute force, 150 questions) | - | 0.840 | 150 | 453,066 | $0.0190 | 11.3 s |
| subq-snap-1.3 | 1 per request again (first 50 questions) | 0.0% | 0.760 | 50 | 328,232 | - | - |
| subq-snap-1.3 | 5 per request | 8.0% | 0.847 | 30 | 106,426 | $0.0045 | 2.9 s |
| subq-snap-1.3 | 25 per request | 10.7% | 0.833 | 6 | 37,188 | $0.0016 | 1.2 s |
| subq-snap-1.3 | 50 per request | 9.3% | 0.833 | 3 | 28,552 | $0.0012 | 1.3 s |
| subq-snap-1.3 | 1 per request (brute force, 150 questions) | - | 0.860 | 150 | 239,122 | $0.0100 | 10.2 s |
| subq-snap-1.3 | 1 per request again (first 50 questions) | 0.0% | 0.820 | 50 | 43,814 | - | - |
| subq-snap-1.3 | 5 per request | 6.7% | 0.853 | 30 | 62,722 | $0.0026 | 2.6 s |
| subq-snap-1.3 | 25 per request | 8.0% | 0.840 | 6 | 27,532 | $0.0012 | 1.3 s |
| subq-snap-1.3 | 50 per request | 8.0% | 0.833 | 3 | 23,152 | $0.0010 | 1.2 s |
| subq-snap-1.3 | 1 per request (brute force, 150 questions) | - | 0.780 | 150 | 342,014 | $0.0144 | 11.3 s |
| subq-snap-1.3 | 1 per request again (first 50 questions) | 0.0% | 0.780 | 50 | 126,848 | - | - |
| subq-snap-1.3 | 5 per request | 10.7% | 0.807 | 30 | 85,054 | $0.0036 | 3.4 s |
| subq-snap-1.3 | 25 per request | 16.0% | 0.780 | 6 | 33,752 | $0.0014 | 1.3 s |
| subq-snap-1.3 | 50 per request | 18.0% | 0.787 | 3 | 27,358 | $0.0011 | 1.3 s |

<!-- /generated: onet-questions -->

![Packing 50 questions per request costs a tenth of the tokens and moves no more answers on Jev than a repeat run does; on d1.2-ultra it moves about one in eight.](figures/onet.png)

*Packing 50 questions per request costs a tenth of the tokens and moves no more answers on Jev than a repeat run does; on d1.2-ultra it moves about one in eight.*

**Result.** On Jev, packing all 50 questions of a document into one request kept 83% agreement with the reference (the same as the brute force), changed 2.1% of top answers (a repeat of the brute force changed 2.2%) and used 11% of the input tokens: 6 requests instead of 288 for six documents. d1.2-ultra behaves differently: a repeat of its brute force changed none of 38 answers, but every packed run changed 8% to 13% of 138, the agreement with the reference fell by up to three points, and the answers' probabilities moved more (total-variation distance 0.07 to 0.11 against 0.01 on Jev). So the same reshape is nearly free on one model and not on another, which is why the fit has to be run per model. Small samples: 138 to 288 questions, 3 to 6 documents.

#### 4.8.2 Independent tasks (When2Call)

**Setup.** NVIDIA's [When2Call](https://huggingface.co/datasets/nvidia/When2Call) (CC BY 4.0): a user request and the tools on offer, and the job is to pick the kind of reply (answer directly, call a tool, ask for more information, or say it cannot be done). Each task is a four-way Choice question with its own text, so packing can save only per-request overhead, not repeated content. Tasks are balanced across reply types; the gold reply type is the dataset's.

<!-- generated: when2call -->

| Model | Run | Differs from brute force ↓ | Accuracy ↑ | Requests ↓ | Input tokens ↓ | Cost ↓ | Wall time ↓ |
|---|---|---|---|---|---|---|---|
| jev-1.14.0 | 1 per request (brute force, 150 tasks) | - | 0.753 | 150 | 85,197 | $0.0036 | 3.3 s |
| jev-1.14.0 | 1 per request again | 4.7% | 0.733 | 150 | 85,197 | $0.0036 | 3.3 s |
| jev-1.14.0 | 5 per request | 1.3% | 0.747 | 30 | 54,117 | $0.0023 | 0.7 s |
| jev-1.14.0 | 25 per request | 3.3% | 0.733 | 6 | 47,901 | $0.0020 | 0.2 s |
| liquid/d1.2-ultra | 1 per request (brute force, 60 tasks) | - | 0.683 | 60 | 16,961 | $0.0007 | 2.7 s |
| liquid/d1.2-ultra | 1 per request again | 0.0% | 0.683 | 60 | 16,961 | $0.0007 | 3.1 s |
| liquid/d1.2-ultra | 5 per request | 6.7% | 0.683 | 12 | 16,673 | $0.0007 | 0.7 s |
| liquid/d1.2-ultra | 25 per request | 6.7% | 0.650 | 3 | 16,619 | $0.0007 | 0.5 s |
| perplexity/pplx-decider-v1.2 | 1 per request (brute force, 60 tasks) | - | 0.733 | 60 | 19,736 | $0.0004 | 2.3 s |
| perplexity/pplx-decider-v1.2 | 1 per request again | 0.0% | 0.733 | 60 | 19,736 | $0.0004 | 2.3 s |
| perplexity/pplx-decider-v1.2 | 5 per request | 6.7% | 0.733 | 12 | 17,192 | $0.0003 | 0.7 s |
| perplexity/pplx-decider-v1.2 | 25 per request | 13.3% | 0.800 | 3 | 16,745 | $0.0003 | 0.6 s |
| subq-snap-1.3 | 1 per request (brute force, 60 tasks) | - | 0.717 | 60 | 19,689 | $0.0008 | 1.9 s |
| subq-snap-1.3 | 1 per request again | 0.0% | 0.717 | 60 | 19,689 | $0.0008 | 2.0 s |
| subq-snap-1.3 | 5 per request | 11.7% | 0.683 | 12 | 17,193 | $0.0007 | 0.5 s |
| subq-snap-1.3 | 25 per request | 13.3% | 0.733 | 3 | 16,755 | $0.0007 | 1.8 s |
| subq-snap-1.3 | 1 per request (brute force, 60 tasks) | - | 0.733 | 60 | 20,923 | $0.0009 | 2.1 s |
| subq-snap-1.3 | 1 per request again | 0.0% | 0.733 | 60 | 20,923 | $0.0009 | 2.0 s |
| subq-snap-1.3 | 5 per request | 8.3% | 0.750 | 12 | 18,427 | $0.0008 | 0.6 s |
| subq-snap-1.3 | 25 per request | 10.0% | 0.817 | 3 | 17,989 | $0.0008 | 0.4 s |
| subq-snap-1.3 | 1 per request (brute force, 60 tasks) | - | 0.733 | 60 | 18,789 | $0.0008 | 2.0 s |
| subq-snap-1.3 | 1 per request again | 0.0% | 0.733 | 60 | 18,789 | $0.0008 | 2.0 s |
| subq-snap-1.3 | 5 per request | 8.3% | 0.783 | 12 | 16,293 | $0.0007 | 0.5 s |
| subq-snap-1.3 | 25 per request | 13.3% | 0.767 | 3 | 15,855 | $0.0007 | 0.3 s |
| subq-snap-1.3 | 1 per request (brute force, 60 tasks) | - | 0.767 | 60 | 19,525 | $0.0008 | 2.1 s |
| subq-snap-1.3 | 1 per request again | 0.0% | 0.767 | 60 | 19,525 | $0.0008 | 2.0 s |
| subq-snap-1.3 | 5 per request | 6.7% | 0.767 | 12 | 17,029 | $0.0007 | 0.5 s |
| subq-snap-1.3 | 25 per request | 15.0% | 0.817 | 3 | 16,591 | $0.0007 | 0.4 s |
| subq-snap-1.3 | 1 per request (brute force, 60 tasks) | - | 0.617 | 60 | 19,308 | $0.0008 | 2.0 s |
| subq-snap-1.3 | 1 per request again | 0.0% | 0.617 | 60 | 19,308 | $0.0008 | 2.0 s |
| subq-snap-1.3 | 5 per request | 13.3% | 0.717 | 12 | 16,812 | $0.0007 | 0.5 s |
| subq-snap-1.3 | 25 per request | 18.3% | 0.750 | 3 | 16,374 | $0.0007 | 0.4 s |

<!-- /generated: when2call -->

**Result.** Packing 5 or 25 tasks per request kept accuracy on Jev (0.73 to 0.75, the range of the two brute-force runs) and changed 1% to 3% of answers, within the repeat run's 5%, but saved 36% to 44% of the tokens rather than 89%, because the tool lists dominate and are not shared. The wall time fell by more than the tokens did (3.3 s to 0.2 s) because far fewer requests were needed. On d1.2-ultra (60 tasks) the token count barely changed (16,961 to 16,619) and 7% of answers moved. Packing independent tasks is a latency and request-count saving, not a token saving.

#### 4.8.3 A harder match (Amazon-Google)

**Setup.** 100 Amazon products against 1100 Google products, of which only 100 are the partners (the Leipzig [Amazon-Google](https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution) benchmark, one-to-one subsample, rendered as title plus manufacturer). All 110,000 pairs would cost about $0.3, so the brute force was not run and the rows are scored against the gold matches. Blocking recall (a partner among the k nearest by embedding): k=1: 0.80, k=3: 0.99, k=5: 1.00, k=10: 1.00, k=20: 1.00.

<!-- generated: amazon-google -->

| Run | Precision ↑ | Recall ↑ | F1 ↑ | Pairs judged ↓ | Requests ↓ | Input tokens ↓ | Cost ↓ |
|---|---|---|---|---|---|---|---|
| 1 nearest | 0.939 | 0.770 | 0.846 | 100 (0.09%) | 2 | 7,135 | $0.0003 |
| 3 nearest | 0.957 | 0.890 | 0.922 | 300 (0.27%) | 6 | 21,462 | $0.0009 |
| 5 nearest | 0.957 | 0.890 | 0.922 | 500 (0.45%) | 10 | 35,937 | $0.0015 |
| 10 nearest | 0.957 | 0.890 | 0.922 | 1,000 (0.91%) | 20 | 72,307 | $0.0030 |
| with the fitted plan (20 nearest) | 0.968 | 0.900 | 0.933 | 2,000 (1.82%) | 41 | 145,318 | $0.0061 |
| fitting the plan (once, 1,200 pairs) | - | - | - | 1,200 | 24 | 87,169 | $0.0037 |

<!-- /generated: amazon-google -->

**Result.** This is harder than Abt-Buy: F1 plateaus at 0.92 where Abt-Buy reached 0.96, because the model declines some true pairs even when the partner is in the shortlist (the partner is among the 3 nearest for 99% of records, so blocking is not the limit). Judging 3 nearest neighbours reaches the same F1 as 10 at a third of the cost. The fit asked for the maximum it was allowed, 20, which scored 0.933 (one more match found) but judged twice as many pairs as 10, so on this data it is again the cautious choice. 100 of 1,100 right records are partners; the rest are distractors.

**With the brute force.** The same data with a smaller right side, so that all pairs could be judged (Jev: 100 x 300; the other models: 60 x 200):

<!-- generated: amazon-google-brute-force -->

| Model | Sample | Run | Precision ↑ | Recall ↑ | F1 ↑ | Pairs judged ↓ | Input tokens ↓ | Cost ↓ |
|---|---|---|---|---|---|---|---|---|
| jev-1.14.0 | 100 x 300 | all pairs (30,000) | 1.000 | 0.930 | 0.964 | 30,000 | 2,177,400 | $0.0915 |
| jev-1.14.0 | 100 x 300 | 1 nearest | 0.989 | 0.900 | 0.942 | 100 | 7,130 | $0.0003 |
| jev-1.14.0 | 100 x 300 | 3 nearest | 1.000 | 0.920 | 0.958 | 300 | 21,508 | $0.0009 |
| jev-1.14.0 | 100 x 300 | 5 nearest | 1.000 | 0.940 | 0.969 | 500 | 35,941 | $0.0015 |
| jev-1.14.0 | 100 x 300 | 10 nearest | 1.000 | 0.940 | 0.969 | 1,000 | 72,039 | $0.0030 |
| jev-1.14.0 | 100 x 300 | fitted plan (6 nearest) | 1.000 | 0.930 | 0.964 | 600 | 43,332 | $0.0018 |
| liquid/d1.2-ultra | 60 x 200 | all pairs (12,000) | 1.000 | 0.950 | 0.974 | 12,000 | 888,680 | $0.0373 |
| liquid/d1.2-ultra | 60 x 200 | 1 nearest | 1.000 | 0.950 | 0.974 | 60 | 4,389 | $0.0002 |
| liquid/d1.2-ultra | 60 x 200 | 3 nearest | 1.000 | 0.950 | 0.974 | 180 | 13,050 | $0.0006 |
| liquid/d1.2-ultra | 60 x 200 | 5 nearest | 1.000 | 0.950 | 0.974 | 300 | 21,799 | $0.0009 |
| liquid/d1.2-ultra | 60 x 200 | 10 nearest | 1.000 | 0.950 | 0.974 | 600 | 44,008 | $0.0019 |
| liquid/d1.2-ultra | 60 x 200 | fitted plan (3 nearest) | 1.000 | 0.950 | 0.974 | 180 | 13,056 | $0.0006 |
| perplexity/pplx-decider-v1.2 | 60 x 200 | all pairs (12,000) | 1.000 | 1.000 | 1.000 | 12,000 | 933,220 | $0.0187 |
| perplexity/pplx-decider-v1.2 | 60 x 200 | 1 nearest | 1.000 | 0.933 | 0.966 | 60 | 4,665 | $0.0001 |
| perplexity/pplx-decider-v1.2 | 60 x 200 | 3 nearest | 0.983 | 0.950 | 0.966 | 180 | 13,816 | $0.0003 |
| perplexity/pplx-decider-v1.2 | 60 x 200 | 5 nearest | 1.000 | 0.983 | 0.992 | 300 | 23,040 | $0.0005 |
| perplexity/pplx-decider-v1.2 | 60 x 200 | 10 nearest | 1.000 | 1.000 | 1.000 | 600 | 46,397 | $0.0009 |
| perplexity/pplx-decider-v1.2 | 60 x 200 | fitted plan (20 nearest) | 1.000 | 1.000 | 1.000 | 1,200 | 93,889 | $0.0019 |

<!-- /generated: amazon-google-brute-force -->

On Jev, judging 5 nearest candidates scored 0.969 against 0.964 for all pairs, at 1.7% of the tokens, and the fit chose 6 neighbours at the brute force's score. d1.2-ultra matched the brute force at every neighbour count, including one. With 300 right records F1 is 0.96, with 1,100 it was 0.92: the extra distractors cost precision (0.957 against 1.000), which blocking does not remove, since the distractors that fool the model are also the nearest ones. One run per sample; see section 4.9 for how much such numbers move.

#### 4.8.4 A real hierarchy (20 Newsgroups)

**Setup.** 120 posts from 19 groups of [20 Newsgroups](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_20newsgroups.html) under five topics taken from the group names (comp, rec, sci, politics, religion) are routed to their group, either by one Choice over all 19 groups or by walking the tree: topic, then group. Unlike the simulated tree this one is small enough for a flat Choice, so the flat answer is the reference.

<!-- generated: newsgroups -->

| Run | Group accuracy ↑ | Topic accuracy ↑ | Agrees with flat ↑ | Judgments ↓ | Requests ↓ | Input tokens ↓ | Cost ↓ |
|---|---|---|---|---|---|---|---|
| one Choice over all 19 groups (reference) | 0.825 | 0.917 | - | 120 | 5 | 66,210 | $0.0028 |
| tree walk, beam 1 | 0.750 | 0.817 | 0.867 | 240 | 10 | 59,329 | $0.0025 |
| tree walk, beam 2 | 0.750 | 0.808 | 0.858 | 360 | 15 | 89,296 | $0.0038 |
| tree walk, beam 3 | 0.758 | 0.817 | 0.867 | 480 | 20 | 118,737 | $0.0050 |
| tree walk with the fitted plan (beam 4) | 0.758 | 0.817 | 0.867 | 600 | 25 | 147,021 | $0.0062 |
| fitting the plan (once, 40 posts) | - | - | - | - | 26 | 127,953 | $0.0054 |

<!-- /generated: newsgroups -->

**Result.** A tree walk is not worth it here: the flat Choice was more accurate (0.825 against 0.750 at beam 1) at about the same cost, since 19 options are cheap. Widening the beam did not help, and the fit asked for its maximum beam of 4 (the 3% tolerance could not be met by a narrower beam on 40 posts), which costs more than the flat answer. The tree walk exists for trees whose leaves do not fit in one question (more than 255 options); this benchmark does not test that case, which is why the earlier simulated tree is the only evidence for it.

#### 4.8.5 Does the wording of the question matter? (group)

**Setup.** Jev's score on `group` is far below d1.2-ultra's (ARI 0.57 and 0.69 on 192 utterances against 0.94 on 96). The question is our own: [CLINC150](https://huggingface.co/datasets/clinc/clinc_oos) provides utterances and intent names, no prompts. To separate the model from the wording, four wordings were asked on the same 96 utterances (8 intents), each utterance against its 12 nearest neighbours (659 pairs), on both models. The criteria are Noul criteria: "true: Both utterances ask a virtual assistant for the same kind of help, even if the wording, names or details differ." and "false: They ask for different kinds of help, even if they share words or a topic."

<!-- generated: group-prompts -->

| Model | Question | ARI ↑ | Clusters found | Pairs judged same | Input tokens ↓ |
|---|---|---|---|---|---|
| jev-1.14.0 | plain: "Do these two utterances express the same intent?" | 0.521 | 45 (gold: 8) | 32% | 42,504 |
| jev-1.14.0 | plain, with criteria | 0.905 | 15 (gold: 8) | 63% | 80,726 |
| jev-1.14.0 | "Would a virtual assistant handle these two utterances with the same action?" | 0.760 | 21 (gold: 8) | 51% | 45,140 |
| jev-1.14.0 | same-action question, with criteria | 0.951 | 12 (gold: 8) | 69% | 83,362 |
| liquid/d1.2-ultra | plain: "Do these two utterances express the same intent?" | 0.955 | 12 (gold: 8) | 67% | 44,365 |
| liquid/d1.2-ultra | plain, with criteria | 0.952 | 12 (gold: 8) | 70% | 74,020 |
| liquid/d1.2-ultra | "Would a virtual assistant handle these two utterances with the same action?" | 0.964 | 11 (gold: 8) | 74% | 47,001 |
| liquid/d1.2-ultra | same-action question, with criteria | 0.976 | 10 (gold: 8) | 73% | 76,656 |
| subq-snap-1.3 | plain: "Do these two utterances express the same intent?" | 0.893 | 15 (gold: 8) | 60% | 45,889 |
| subq-snap-1.3 | plain, with criteria | 0.945 | 11 (gold: 8) | 66% | 68,954 |
| subq-snap-1.3 | "Would a virtual assistant handle these two utterances with the same action?" | 0.976 | 10 (gold: 8) | 71% | 48,525 |
| subq-snap-1.3 | same-action question, with criteria | 0.976 | 10 (gold: 8) | 72% | 71,590 |

<!-- /generated: group-prompts -->

**Result.** Jev is very sensitive to the wording and d1.2-ultra is not. With the plain question Jev judges only 32% of neighbouring pairs the same and splits the 8 intents into 45 clusters (ARI 0.52); with criteria it reaches 0.90 and with the same-action question plus criteria 0.95, matching d1.2-ultra, which scores between 0.95 and 0.98 on every wording. So the low Jev numbers in the `group` section are a property of that prompt, not of the reshaping (the all-pairs brute force is equally low) and not of the sample. Criteria cost tokens, since the descriptions travel with every question: about 1.9 times the input tokens for Jev. Caveats: one sample, four wordings tried and picked by their score against the gold intents, so the best wording's 0.95 is optimistic; section 4.4 and its figure still use the plain question, so they show the weaker setting; the overview chart and the Model comparison tables use the improved question (section 4.4.1).

#### 4.8.6 Does the wording matter for `filter` and `match`?

**Setup.** The `group` result above suggests checking the other Noul-based primitives. Three wordings each, on 40 [SciFact](https://huggingface.co/datasets/BeIR/scifact) claims (400 pairs, pack size 25, AUROC against gold) and on [Abt-Buy](https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution) (60 x 100, 5 nearest candidates, F1 against gold). Plain `filter`: "Does this abstract provide evidence that bears on the claim?"; reworded: "Would a scientist cite this abstract as evidence for or against the claim?"; plain `match`: "Do these two product listings describe the same product?"; reworded: "Is this the exact same item: the same brand and the same model?". The criteria describe what yes and no mean.

<!-- generated: wording-checks -->

| Model | Question | filter AUROC ↑ | filter: share judged yes | match F1 ↑ | match precision / recall |
|---|---|---|---|---|---|
| jev-1.14.0 | plain | 0.953 | 13.8% | 0.931 | 0.964 / 0.900 |
| jev-1.14.0 | plain, with criteria | 0.949 | 13.5% | 0.966 | 1.000 / 0.933 |
| jev-1.14.0 | reworded | 0.952 | 12.8% | 0.957 | 1.000 / 0.917 |
| liquid/d1.2-ultra | plain | 0.957 | 12.5% | 0.949 | 0.966 / 0.933 |
| liquid/d1.2-ultra | plain, with criteria | 0.953 | 9.2% | 0.940 | 0.965 / 0.917 |
| liquid/d1.2-ultra | reworded | 0.915 | 12.5% | 0.940 | 0.965 / 0.917 |
| subq-snap-1.3 | plain | 0.963 | 11.7% | 0.940 | 0.965 / 0.917 |
| subq-snap-1.3 | plain, with criteria | 0.952 | 7.7% | 0.940 | 0.965 / 0.917 |
| subq-snap-1.3 | reworded | 0.922 | 10.2% | 0.931 | 0.964 / 0.900 |

<!-- /generated: wording-checks -->

**Result.** Neither primitive shows the large swing `group` did. `filter` AUROC stays within 0.005 of the plain question for both models except d1.2-ultra's reworded question (0.915 against 0.957). `match` F1 moves by 0.01 to 0.035, which is one or two pairs of 60, and the sign differs by model (criteria help Jev, slightly hurt d1.2-ultra), so it is within noise on this sample size. So the sensitivity is specific to `group`'s task (deciding whether two short utterances are the same intent, with no definition of the intent), not a general property of the model. Criteria add 12% to 55% more input tokens (the descriptions travel with every question).

#### 4.8.7 Not run

- **Hard knowledge and reasoning sets (HLE multiple choice, AA-Omniscience):** one question per item, about 500 items, answers need reasoning, so there is nothing to pack, sort, group or match. Not a fit.
- **TREC-DL for `rank`:** needs the MS MARCO passage collection and its relevance judgments, and a rank run of 100 passages per query costs about $0.05 on Jev; not set up.
- **A real failing log or diff for `minimize`:** public corpora with a known minimal failing input are large (bug databases) and were not set up; the simulated study remains the only evidence.
- **Newsgroups search on d1.2-ultra, and a larger O*NET sample for it:** not run.
- **Label wording:** the options of a `label` question are the dataset's own class names, so there is no wording to vary beyond the instruction; not tested.

### 4.9 How much do these numbers move?

Most results here are one run of one sample, so two questions matter: how much would a repeat of the same run differ (the model's own noise and the fit's sample), and how far could the true value be from what a sample of this size shows (sampling error). Both are small samples, so the answer is: more than the 3% tolerance the tables use. Neither was measured for every number; what was measured is below.

#### 4.9.1 Repeating the `group` runs

The blocked `group` runs and the fit were repeated with the improved question on the same utterances, with a different anchor sample for the fit each time (Jev: 5 runs; d1.2-ultra: 4). The all-pairs run was not repeated.

<!-- generated: group-repeats -->

| Model | Run | Repeats | ARI range | ARI mean |
|---|---|---|---|---|
| jev-1.14.0 | 3 neighbours | 5 | 0.866 to 0.903 | 0.881 |
| jev-1.14.0 | 6 neighbours | 5 | 0.887 to 0.971 | 0.954 |
| jev-1.14.0 | 12 neighbours | 5 | 0.960 to 0.966 | 0.963 |
| jev-1.14.0 | the fitted plan's run | 5 | 0.887 to 0.971 | 0.949 |
| jev-1.14.0 | neighbours the fit chose | 5 | 6, 6, 25, 12, 12 | - |
| liquid/d1.2-ultra | 3 neighbours | 4 | 0.865 to 0.865 | 0.865 |
| liquid/d1.2-ultra | 6 neighbours | 4 | 0.976 to 0.976 | 0.976 |
| liquid/d1.2-ultra | 12 neighbours | 4 | 0.976 to 0.976 | 0.976 |
| liquid/d1.2-ultra | the fitted plan's run | 4 | 0.849 to 0.976 | 0.912 |
| liquid/d1.2-ultra | neighbours the fit chose | 4 | 30, 30, 6, 6 | - |

<!-- /generated: group-repeats -->

On Jev the same setting scores anywhere from 0.887 to 0.971 (6 neighbours) between repeats, and the fit picked 6, 6, 25, 12 and 12 neighbours depending on its anchor sample, so a single fit or a single run can be off by 0.08 ARI, more than the 3% tolerance. d1.2-ultra was nearly deterministic on fixed settings (0.976 every time at 6 and 12 neighbours) but its fit picked 30 in two repeats and 6 in the other two; the 30-neighbour run scored 0.849 both times it ran, below the 6-neighbour run, which shows that judging more pairs does not always cluster better.

#### 4.9.2 Sampling error of the proportions

Accuracies, recalls and flip rates are proportions of a known number of items, so a 95% Wilson interval can be computed from the counts alone:

<!-- generated: proportion-intervals -->

| Quantity | Count | Value | 95% interval |
|---|---|---|---|
| O*NET, Jev: answers changed by 50 questions per request | 6/288 | 2.1% | 1.0% to 4.5% |
| O*NET, Jev: answers changed by a repeat of the brute force | 3/138 | 2.2% | 0.7% to 6.2% |
| O*NET, d1.2-ultra: answers changed by 50 per request | 18/138 | 13.0% | 8.4% to 19.7% |
| When2Call, Jev: brute-force accuracy | 113/150 | 75.3% | 67.9% to 81.5% |
| Newsgroups, Jev: flat Choice group accuracy | 99/120 | 82.5% | 74.7% to 88.3% |
| Newsgroups, Jev: tree walk (beam 1) group accuracy | 90/120 | 75.0% | 66.6% to 81.9% |
| Abt-Buy, Jev: recall of all pairs | 92/100 | 92.0% | 85.0% to 95.9% |

<!-- /generated: proportion-intervals -->

With 100 to 300 items the intervals are 5 to 15 points wide. The 3% tolerance that picks the starred rows is smaller than that, so a starred row is a reasonable choice from the data, not a statistically established tie with the brute force. Two settings are clearly different only when their intervals do not overlap: the flat Choice and the tree walk on newsgroups (74.7% to 88.3% against 66.6% to 81.9%) overlap, so that comparison is suggestive, not established.

#### 4.9.3 What would tighten this

Still open:

- Several settings were chosen on the data they are reported on: the `group` tolerance and wording, the `label` estimator, the `filter` fit rule, and the ★ row (the cheapest of three to five settings on the evaluation sample, so it is optimistic). No held-out data or seeds were run for any of them.
- The 97% tolerance is a ratio of each benchmark's own metric, so it is not the same loss on AUROC, nDCG, ARI and F1, and with 100 to 300 items it is smaller than the intervals (section 4.9.2).
- A zero-flip repeat on three models may come from provider-side caching rather than deterministic decoding; this was not tested, so the repeat run is only as good a noise yardstick as that assumption.
- Repeats of the `match` runs, and of the `label` reshapes (the option-order runs repeat only the all-options question); the match results are single runs on one sample per model.
- Per-item values saved beyond `filter`, so that `match`, `rank` and `group` comparisons can be paired as well.
- Sample choice moved results more than model noise did (the two Jev `group` samples scored 0.57 and 0.69 under the plain question), so more samples per dataset are worth more than more repeats of one.

#### 4.9.4 Scaling

How the number of model judgments (and of requests, in brackets) grows with the number of items n, for the settings used above: `filter` at 1 versus 25 questions per request, `group` over all pairs versus 6 neighbours, and `match` of n against n records over all pairs versus 6 neighbours. Pairs go 50 to a request. The filter and blocked counts are counted from the library's own first round of questions at every size, and so are the all-pairs counts up to n = 600; the script asserts each equals the closed-form formula, and the all-pairs counts above 600 are the formula alone. No model was called.

<!-- generated: scaling -->

| n | filter, 1 per request | filter, 25 per request | group, all pairs | group, 6 neighbours | match, all pairs | match, 6 neighbours |
|---|---|---|---|---|---|---|
| 100 | 100 (100) | 100 (4) | 4,950 (99) | 600 (12) | 10,000 (200) | 600 (12) |
| 2,000 | 2,000 (2,000) | 2,000 (80) | 1,999,000 (39,980) | 12,000 (240) | 4,000,000 (80,000) | 12,000 (240) |
| 10,000 | 10,000 (10,000) | 10,000 (400) | 49,995,000 (999,900) | 60,000 (1,200) | 100,000,000 (2,000,000) | 60,000 (1,200) |
| 100,000 | 100,000 (100,000) | 100,000 (4,000) | 4,999,950,000 (99,999,000) | 600,000 (12,000) | 10,000,000,000 (200,000,000) | 600,000 (12,000) |

<!-- /generated: scaling -->

All pairs grows with n squared and the reshaped runs grow with n, so the saving grows with the data: at 100,000 items judging every pair is out of reach (billions of judgments) while 6 neighbours stays at 600,000. Packing changes the request count but not the number of judgments.

## 5. Discussion

**What holds on Jev.** On jev-1.14.0, 8 of the 9 brute forces in the [Jev comparison](#31-jev-1140) have a reshape that keeps at least 97% of their score; the exception is `search` on 20 Newsgroups, where no reshape came within 3% (section 4.8.4).

**Where the savings come from.** Packing saves requests: 100x fewer at 100 claims per request (section 4.1). Fewer options and blocked pairs save tokens: the label shortlist is 82% cheaper at the same request count (section 4.2), and blocking judges 4.2% of the pairs in `group` (section 4.4) and 1.5% in `match` (section 4.5). Packing saves tokens only as far as per-request overhead goes: about 48% at 100 claims per request on Jev, 2% on d1.2-ultra and 16% on pplx-decider-v1.2 (section 4.1.1), and on When2Call's independent tasks it is a latency and request-count saving, not a token saving (section 4.8.2).

**Packing is not safe on the other three models.** All repeat themselves exactly, so every flip is packing's: d1.2-ultra flips 1.5% to 1.8%, subq-snap-1.3 2.1% to 3.8% (five samples, 2,000 pairs) and pplx-decider-v1.2 3.5% to 5.8% of the filter decisions where a repeat flips none (section 4.1.1), and on O*NET every packed run changed 8.7% to 13.0% of d1.2-ultra's answers and 6.7% to 21.0% of subq-snap-1.3's across five samples (section 4.8.1). The same reshape is nearly free on Jev and not on these models, so the fit has to be run per model.

**Wording moved `group` more than any reshape.** With the plain question Jev's all-pairs ARI is 0.571 (section 4.4); with the improved question and criteria it is 0.960 (section 4.4.1), and on the same 96 utterances the wording alone moved Jev from 0.52 to 0.95 (section 4.8.5). Under the improved question blocking at 6 to 12 neighbours matches all pairs but never meaningfully beats it, so the blocked rows that score above the brute force in section 4.4 come from the weak wording. `filter` and `match` show no such swing (section 4.8.6).

**`fit` is cautious on Jev, and was too permissive on models that repeat themselves exactly until its rule changed.** On Jev the label fit chose 80 options where 20 stayed within 3% (section 4.2), the group fit 25 neighbours where 6 suffice (section 4.4), the Amazon-Google fit the maximum of 20 neighbours it was allowed (section 4.8.3) and the Newsgroups fit its maximum beam of 4 (section 4.8.4); the filter fit chose 100 per request, the same as the best hand-set row (section 4.1). On the other two models the earlier filter fit's runs flipped 1.00% (d1.2-ultra) and 3.25% (pplx-decider-v1.2) of the decisions where a repeat of the brute force flipped none, because a noise estimate taken from an identical repeat is zero; with the shift-in-P(yes) test it asks one question per request on both, and still chooses 100 per request on Jev in 92% of resampled slices (section 4.1).

**The starred `label` row is borderline.** Paired with the all-options run, 20 nearest options keep 97.6% of its accuracy on 600 utterances and 96.9% on 2,000, and the paired interval excludes 0 on both sets (section 4.2.1).

**`rank`.** One Choice over all N candidates scored the same as one judgment per pair at every list length (at N=100: 0.772 against 0.740, interval includes 0) with 4x fewer requests, and windows cost more than the per-pair run on every seed for no gain (section 4.3). On d1.2-ultra and pplx-decider-v1.2, whose repeat of the identical question gives the same top pick and nDCG@10 on every claim, shuffling the candidates changes the top pick for 8% to 18% of the claims, an effect of the order, while nDCG@10 moves by at most a few hundredths (-0.039 to -0.001, one interval excludes 0). On Jev the repeat itself changes 1 of 40 top picks and a shuffle 2, which these data cannot separate; shuffles on two earlier 50-claim Jev samples moved nDCG@10 by -0.027 to +0.013 (section 4.3.1).

**Option order changes `label` picks, not accuracy.** Shuffling the 150 options changed 5% to 8% of the picks on the comparison models, whose repeat changed at most 1 in 300, and 7.3% on Jev, whose repeat changed 1.0%; accuracy moved by at most 1.2 points and every interval includes 0 (section 4.2.1).

**What is simulated.** `minimize` and `search` rest on simulations only: batching cut the sequential steps about 6x with a perfect judge (section 4.6), and a beam of 2 found the leaf 6.5 points more often than a beam of 1 at 5% error (section 4.7). The one real tree walk, on 20 Newsgroups, was less accurate than a flat Choice (0.825 against 0.750 at beam 1) at about the same cost, and that tree is small enough for a flat question, so the case the tree walk exists for (more than 255 leaves) has not been run on a real model (section 4.8.4).

**Easy benchmarks and small samples.** Abt-Buy is easy: the true partner is among the 5 nearest by embedding for every record, and the brute force is limited by recall, not by wrong matches (section 4.5); on the harder Amazon-Google set F1 plateaus at 0.92 with 1,100 right records (section 4.8.3). With 100 to 300 items a proportion's interval is 5 to 15 points wide, wider than the 3% tolerance, so a starred row is a reasonable choice from the data, not an established tie with the brute force (section 4.9.2).

## 6. Future work

Measurements that would extend these results or make them more robust; the detailed list of what is done and what is open is in [section 4.9.3](#493-what-would-tighten-this).

- **More iterations.** The headline rows with `--iterations`, including repeats of the `match` and `label` runs; more samples per dataset are worth more than more repeats of one (section 4.9.3).
- **Paired comparisons beyond packing.** Per-item answers saved beyond `filter` packing, and a paired analysis of the `match` and `rank` repeats like the one in section 4.1.1.
- **Real data for the simulated primitives.** A real taxonomy with more than 255 leaves for `search`, and real failing inputs with a known minimal input for `minimize` (sections 4.6, 4.7 and 4.8.7).
- **Another re-ranking set.** TREC-DL or another re-ranking set for `rank` (section 4.8.7).
- **Order effects.** Order-swap tests for `label` and `rank`, each against a repeat of the identical question, like the shuffled-order runs; a Jev `rank` repeat baseline on all 50 claims of each sample, since the budget allowed only 20 per sample, too few to separate the repeat's top-pick changes from a shuffle's; the two d1.2-ultra seed-12 shuffles that failed; and larger samples than 300 utterances and 50 claims (sections 4.2.1 and 4.3.1).
- **The comparison models on what they skipped.** `search` on 20 Newsgroups for both, and the plain-wording `group` runs for pplx-decider-v1.2 (sections 4.4.1 and 4.8.7).
- **The fit on models that repeat themselves.** Live re-runs of the filter fit on more samples of each model, to confirm the offline replay (one question per request on d1.2-ultra and pplx-decider-v1.2; 100 per request on 92% of Jev slices), and the same replay for the label, group and match fits, whose reference rounds are themselves packed (section 4.1).
