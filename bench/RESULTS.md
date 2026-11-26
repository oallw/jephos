# Measured results

## The short version

jephos works with *decision models*: small, fast models that answer a short question (yes or no, pick one of N) with a probability instead of writing text, for a few thousandths of a cent per judgment. Run over a large dataset, the naive way of using them gets expensive or slow: one request per item, every option shown to every item, every pair of items compared. jephos changes how the questions are sent (several to a request, fewer options per question, fewer pairs, a smarter search) so that the results stay close to the naive run, which these pages call the **brute force**, at lower cost and in less time.

The question this page answers: **did the cheaper run give nearly the same result?** Each section sets one brute force beside the reshapes of it, with the quality score, the requests, tokens, cost and time.

| What is reshaped | Did it match the brute force? | What it saved |
|---|---|---|
| `filter`: pack questions into fewer requests | Yes: AUROC 0.957 vs 0.956; changed decisions 0.58% vs 0.75% between two identical brute-force runs | 100x fewer requests, 48% fewer tokens, 38x faster |
| `label`: show fewer options | Yes at 20 options: accuracy 0.898 vs 0.914; the automatic plan is more cautious than needed on CLINC | 82% cheaper (same request count) |
| `rank`: one question over all candidates | Yes, no measurable loss: 0.772 vs 0.740 nDCG@10 at N=100 (interval includes 0); windows: no gain | 4x fewer requests, 17% cheaper, 2.5x faster |
| `group`: judge only near neighbours | Yes on two Jev samples: 6 neighbours score within 3% of all pairs or above (0.635 vs 0.571; the second sample: 0.682 vs 0.691 at 6) | 4.2% of the pairs, 23x fewer requests |
| `minimize`: batch the candidates (simulated) | Yes with a perfect judge; with noisy verdicts it needs repeated judgments | With a perfect judge: 30% fewer judgments and about 6x fewer sequential steps; with repeated judgments (3 votes) it uses about 2 to 3 times the baseline's judgments |
| `search`: beam (simulated) | Cannot say against a brute force (none is possible); within the simulation a beam of 2 repairs most early errors | Costs 1.7x the judgments of beam 1 and finds the leaf 13 points more often (5% error) |

**How far to trust this.** Every live result is one run on one sample (some have extra seeds below) with one model, jev-1.14.0, plus a second model (liquid/d1.2-ultra, through OpenRouter) for part of the benchmarks; its cost columns apply Jev's price to its token counts, so they show token savings, not its real bill. `minimize` and `search` use simulated models. Where an interval is shown, read it: a difference whose interval includes 0 is not a difference these data can show. The "match" verdicts use a tolerance of 3%: a cheaper row counts as matching when its score is at least 97% of the brute force's and it is no worse than the model's own repeatability allows.

## How to read the tables

- **Brute force** is named in each section: it is the run with no reshaping, so its score is what the cheaper rows are compared with. In `filter` it is one question per request; elsewhere the questions are still packed, so only the thing being studied differs.
- **Arrows** after a column name say which way is better (↑ higher, ↓ lower).
- **★** marks the best row that is not the brute force: the cheapest one that stays within 3% of the brute force's score (and, where an interval or a repeat run exists, is not significantly worse). When no row qualifies, no row is marked.
- **Noise.** The model is not perfectly repeatable: asking the same questions twice gives slightly different probabilities. Where a brute force was run twice, the difference between the two is the yardstick for any other difference.
- **Cost** is input tokens at the model's price (Jev: $0.042 per million; output is free). **Wall time** is the whole batch with 8 requests in flight, so it is comparable only inside one table.

## At a glance

![Every primitive and both models: absolute score against ground truth against total input tokens. Each ringed marker is a brute force; each arrow goes to the cheapest reshape that keeps 97% of its score, labelled with its setting. Moving left without dropping is the aim.](figures/pareto.png)

*Every primitive and both models: absolute score against ground truth against total input tokens. Each ringed marker is a brute force; each arrow goes to the cheapest reshape that keeps 97% of its score, labelled with its setting. Moving left without dropping is the aim.*



## 1. `filter`: does packing questions into fewer requests change the answers?

**Setup.** 1,200 (claim, abstract) pairs from SciFact (a scientific fact-checking set); the question is "does this abstract bear on the claim?" **Brute force:** one question per request, which is what you get from a plain loop over an API. **What we change:** how many questions share a request (the `pack_size` knob). Model jev-1.14.0, 8 requests in flight. There is no plan column: fitting the pack size is implemented but was not part of this benchmark.

**Columns.** *AUROC* (higher is better): how well the model's yes-probability separates relevant from irrelevant pairs; 0.5 is a coin flip, 1.0 is perfect. *Flip rate* (lower is better): the share of pairs whose keep/discard decision differs from the first brute-force run. *Mean change in P(yes)* (lower is better): the average size of the probability difference. The second brute-force row is the yardstick: the same questions asked again, so it shows how much the model differs from itself.

| Run | AUROC ↑ | Flip rate ↓ | Mean change in P(yes) ↓ | Requests ↓ | Input tokens ↓ | Cost ↓ | Wall time ↓ |
|---|---|---|---|---|---|---|---|
| 1 question per request (brute force) | 0.956 | - | - | 1200 | 642,986 | $0.0270 | 26.6 s |
| 1 per request again (how much the model differs from itself) | 0.957 | 0.75% | 0.0085 | 1200 | 642,986 | $0.0270 | 25.4 s |
| 5 per request | 0.958 | 0.67% | 0.0085 | 240 | 394,346 | $0.0166 | 5.2 s |
| 25 per request | 0.957 | 0.58% | 0.0078 | 48 | 344,618 | $0.0145 | 1.3 s |
| ★ **100 per request** | **0.957** | **0.58%** | **0.0083** | **12** | **335,294** | **$0.0141** | **0.7 s** |

★ = cheapest packed row that keeps AUROC within 3% of the brute force and drifts no more than the repeat run does.

**Result.** Putting 100 questions into each request kept quality: AUROC 0.957 against 0.956 for one per request. It also changed 0.58% of the keep/discard decisions, no more than asking the same one-per-request questions a second time (0.75%), so the packing changed nothing the model does not already change by itself. It used 100x fewer requests (1,200 to 12), 48% fewer input tokens and finished in 0.7 s instead of 26.6 s (with 8 requests in flight; more parallelism would shrink the brute force's time, but not its request count). One run on 1,200 pairs of which 99 are relevant; the extra seeds and the second model are below.

![Packing cuts requests by two orders of magnitude while the answers change no more than a repeat run changes them.](figures/filter.png)

*Packing cuts requests by two orders of magnitude while the answers change no more than a repeat run changes them.*

More runs (different samples; the second model is smaller). Flip rate (with the number of pairs flipped) and change in P(yes) are shown as *repeat run / 100 per request*:

| Model | Seed | Pairs | AUROC: brute → 100/request | Flip rate | Change in P(yes) | Requests | Tokens | Wall time |
|---|---|---|---|---|---|---|---|---|
| jev-1.14.0 | 0 | 1200 | 0.956 → 0.957 | 0.75% (9) / 0.58% (7) | 0.0085 / 0.0083 | 1200 → 12 | -48% | 26.6 s → 0.7 s |
| jev-1.14.0 | 1 | 600 | 0.948 → 0.950 | 0.00% (0) / 0.33% (2) | 0.0076 / 0.0071 | 600 → 6 | -48% | 12.6 s → 0.3 s |
| jev-1.14.0 | 2 | 600 | 0.953 → 0.952 | 0.50% (3) / 0.67% (4) | 0.0082 / 0.0077 | 600 → 6 | -48% | 12.9 s → 0.4 s |
| liquid/d1.2-ultra | 1 | 400 | 0.966 → 0.958 | 0.00% (0) / 1.25% (5) | 0.0000 / 0.0268 | 400 → 4 | -2% | 15.4 s → 1.0 s |

On Jev, AUROC holds on every seed and the decision flips stay within a few pairs of the repeat run (flip counts are in the *Flip rate* column). The second model gives identical answers when asked twice, so its repeat run shows no change at all; packing moved its probabilities by about 0.03 on average, flipped a handful of decisions and lowered AUROC by 0.7 to 0.9 points, and saved almost no tokens because its per-request overhead is small. Packing is safe on Jev and should be checked, not assumed, on another model.

## 2. `label`: can each item be shown fewer options?

**Setup.** 600 utterances from CLINC150 (150 customer-service intents, plus out-of-scope utterances that match none); the question is "which intent is this?" as a pick-one-of-150. A text-embedding model proposes, for each utterance, its nearest intent names; that shortlist stands in for whatever retrieval you would use. **Brute force:** every utterance sees all 150 options. **What we change:** how many options each utterance sees (the `options_per_judgment` knob), either set by hand or chosen by `Label.fit` on a separate 200-utterance slice without using any labels. Model jev-1.14.0, 8 requests in flight, 25 questions per request.

**Columns.** *Accuracy* (higher is better): the share of in-scope utterances given the correct intent (out-of-scope ones are left out because they have no correct intent). *Agrees with all options*: how often the run picks the same intent as the brute force, right or wrong.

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

★ = cheapest hand-set row whose accuracy is within 3% of the brute force's.

**Result.** Showing each utterance only its 20 nearest intents instead of all 150 kept 98% of the brute force's accuracy (0.898 against 0.914) at 18% of the cost. Request counts do not change (all 24), because the questions are still packed 25 to a request; the saving is in tokens, since each question no longer repeats 150 option names. Two runs at the same setting (the 80-option row and the fitted-plan row) differ by 0.004 accuracy, so gaps of that size are noise; the starred row's gap to the brute force is 0.016, a few times larger but inside the 3% tolerance. On this CLINC150 run the fitted plan picked 80 (about 56% of the cost), more expensive than needed: its estimates are lower than the accuracy the labels show was kept. One reason is that about 18% of CLINC's utterances are out-of-scope (they match no intent), and the estimate has to count them although the accuracy column leaves them out; the Banking77 rows in the estimator study below have none, and the plan picks cheaper settings there. Fitting costs $0.0220, which is 74% of one brute-force run over these 600 items; with the plan chosen here the fit pays for itself after about 1,005 items. A plan is worth fitting when it will be reused or the run is much larger. One run, one sample.

![Fewer options per question keep most of the accuracy at a fraction of the cost; the fitted plan is more cautious than it needs to be on CLINC.](figures/label.png)

*Fewer options per question keep most of the accuracy at a fraction of the cost; the fitted plan is more cautious than it needs to be on CLINC.*

What the fit estimated for each option count (it stops at the first count whose lower bound reaches the 0.97 tolerance, so larger counts are not tried):

| Options per judgment | Estimated share of the brute force's quality kept | Lower bound (what selection uses) | Outcome |
|---|---|---|---|
| 5 | 0.909 | 0.874 | lower bound below the 0.97 tolerance |
| 10 | 0.915 | 0.883 | lower bound below the 0.97 tolerance |
| 20 | 0.937 | 0.908 | lower bound below the 0.97 tolerance |
| 40 | 0.955 | 0.932 | lower bound below the 0.97 tolerance |
| 80 | 0.996 | 0.988 | chosen |

The estimator study (`bench/label_estimators.py`) replicated this on CLINC150 and Banking77 (77 banking intents, no out-of-scope items), three seeds each, comparing several ways of estimating the quality kept against the accuracy kept that the gold labels reveal. The one in use (a pooled estimate, labelled E7) is about 0.03 conservative on average and never picked a setting below the tolerance. The study fits on 150 items and checks on 400 (the main run above uses 200 and 600, which is why CLINC seed 0 differs). The table shows, per dataset and seed, *the option count the fit would choose / the cheapest count that really kept the tolerance*; "all" means no shortlist size qualified, so every option is kept:

| Dataset | Seed | Tolerance 0.97 | Tolerance 0.95 | Tolerance 0.90 |
|---|---|---|---|---|
| clinc150 | 0 | all / 20 | 40 / 20 | 20 / 5 |
| clinc150 | 1 | all / 40 | all / 10 | 40 / 5 |
| clinc150 | 2 | all / 10 | all / 5 | 20 / 5 |
| banking77 | 0 | 20 / 5 | 10 / 5 | 5 / 5 |
| banking77 | 1 | 20 / 20 | 20 / 10 | 10 / 5 |
| banking77 | 2 | 20 / 5 | 10 / 5 | 5 / 5 |

Other runs of this benchmark (smaller samples; the plan column is what the fit chose at tolerance 0.97):

| Model | Seed | Fit / eval items | All options: accuracy | 20 options: accuracy (cost) | Plan |
|---|---|---|---|---|---|
| jev-1.14.0 | 0 | 200 / 600 | 0.914 | 0.898 (18% of the cost) | 80 options |
| liquid/d1.2-ultra | 1 | 100 / 300 | 0.976 | 0.947 (20% of the cost) | all options (none passed) |

On Banking77 the fit's choice is at or near the true cheapest (20 options at 0.97 against a true 5 to 20); on CLINC it often falls back to all options at 0.97, so it costs more but never gives up quality. In the study's resampling, a 50-item fit slice picked a setting below the tolerance in about 3% of draws at 0.97, against about 0% at 150 items, so use at least 100 to 150 items.

## 3. `rank`: can one question put all the candidates in order?

**Setup.** For each of 50 scientific claims (SciFact), a keyword search (BM25) returns the top N abstracts, and the job is to put the abstracts that really support or refute the claim first. **Brute force:** one yes/no judgment per (claim, abstract) pair, ordered by P(yes). **What we change:** a single pick-the-best question over all N abstracts (`Rank`); beyond one request's capacity, windows of ten and a final question (`Rank` with a request cap). Model jev-1.14.0, 8 requests in flight. `rank` has no plan: its brute force moves with how that question is phrased, so there is no stable target to fit against.

**Columns.** *nDCG@10* (higher is better): how well the relevant abstracts are placed in the top ten, with lower places counting less; 1.0 means all relevant abstracts are at the top. *95% interval*: a bootstrap over the 50 claims. *Change vs brute force*: the average per-claim difference in nDCG@10 and its interval; if the interval includes 0, the data do not show a difference. Requests, tokens, cost and time are totals over all 50 claims, each variant run as one concurrent batch.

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

★ = cheapest row within 3% of the brute force's score whose change is not significantly negative.

**Result.** At every list length, one Choice question over all N abstracts scored the same as judging each abstract on its own: at N=100 0.772 against 0.740, a difference of +0.032 with a 95% interval of [-0.003, +0.074]. The intervals include zero at every N, so these data show no difference in quality (and with 50 claims could not rule out a loss of a few hundredths either). What it saves is clear: at N=100, 50 requests instead of 200, 17% lower cost and 2.2 s instead of 5.4 s. Splitting the candidates into windows (needed only when a request cannot hold them all) made things worse: 550 requests, 13.0 s and 118% of the brute force's cost for no gain in score. Both judgment-based orders beat the free BM25 order, by about 0.09 to 0.11 nDCG@10 (intervals exclude zero). One model, 50 claims, one run; see the other runs below.

![One question over all candidates matches one judgment per candidate at a quarter of the requests; windows are slower than either.](figures/rank.png)

*One question over all candidates matches one judgment per candidate at a quarter of the requests; windows are slower than either.*

More runs (smaller samples; the second model has no N=100 run). *Change* is the variant's nDCG@10 minus the per-pair run's, with its 95% interval:

| Model | Seed | Claims | N | Per pair nDCG@10 | One Choice nDCG@10 | Change | Requests | Cost |
|---|---|---|---|---|---|---|---|---|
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
| liquid/d1.2-ultra | 1 | 25 | 10 | one Choice | 0.741 | 0.743 | +0.002 [-0.024, +0.029] | 25 → 25 | -21% |
| liquid/d1.2-ultra | 1 | 25 | 50 | one Choice | 0.815 | 0.805 | -0.010 [-0.063, +0.028] | 50 → 25 | -24% |

One Choice is slightly ahead at N=100 on every Jev seed (about +0.03), but the intervals touch or include zero: only 0 of 14 intervals in this table exclude zero. On the second model the difference is within noise. Windows cost more than the per-pair run on every seed. Earlier runs of this benchmark put the claim in the question text instead of in each item and scored the per-pair run lower, which had made the single Choice look better; the per-pair prompt matters as much as the method.

## 4. `group`: can pairs be skipped?

**Setup.** 192 CLINC150 utterances drawn from 12 intents and shuffled; the job is to recover the intents without being told them, by judging pairs ("do these express the same intent?") and clustering the answers. **Brute force:** judge every pair (18,336 of them). **What we change:** judge only each utterance's k nearest neighbours by text embedding (the caller supplies this blocking function) and cluster with the pairs not judged left out. Model jev-1.14.0, 8 requests in flight, 50 pairs per request. Fitting the neighbour count is implemented; this benchmark runs fixed counts.

**Columns.** *ARI* (adjusted Rand index; higher is better): agreement of the found clusters with the true intents, 1.0 identical, about 0 no better than random grouping. *Clusters*: how many groups were found (the truth is 12). *Pairs judged*: how many of the 18,336 pairs were asked.

| Run | ARI ↑ | Clusters | Pairs judged ↓ | Requests ↓ | Input tokens ↓ | Cost ↓ | Wall time ↓ |
|---|---|---|---|---|---|---|---|
| all pairs (brute force) | 0.571 | 79 | 18,336 (100.0%) | 367 | 1,136,767 | $0.0477 | 8.5 s |
| 3 nearest neighbours judged | 0.521 | 78 | 418 (2.3%) | 9 | 25,915 | $0.0011 | 0.3 s |
| ★ **6 nearest neighbours judged** | **0.635** | **75** | **775 (4.2%)** | **16** | **47,924** | **$0.0020** | **0.4 s** |
| 12 nearest neighbours judged | 0.596 | 80 | 1,367 (7.5%) | 28 | 84,635 | $0.0036 | 0.7 s |

**Result.** Judging only each item's 6 nearest neighbours scored 0.635 against 0.571 for all pairs, while judging 4.2% of the pairs, in 16 requests instead of 367 and 0.4 s instead of 8.5 s. A blocked run can score above the brute force because a pair that was never judged cannot vote against a cluster, while the model's "different" answers are often wrong (the all-pairs run splits the true groups into many more clusters than there are intents). Blocking at 6 to 12 neighbours is about as good as all pairs; the order among those rows is within the spread between samples (see below), so do not read 6 as better than 12. Fewer neighbours lost more. The brute force is itself weak: it finds 79 clusters for 12 true intents, with this clustering step and threshold, which means the yes/no question "do these express the same intent?" answers "different" for many truly-same pairs. So the table shows how well blocking preserves a mediocre baseline, not how good grouping is (a different clustering step or threshold scores differently; see the design doc). One run on 192 utterances; the clustering step (local search, see the design doc) was recomputed offline from the saved pair judgments.

![Judging a few percent of the pairs recovers about as much as judging every pair.](figures/group.png)

*Judging a few percent of the pairs recovers about as much as judging every pair.*

More runs: ARI for all pairs and for k nearest neighbours (local-search clustering). The second model's sample is smaller (8 intents of 12 utterances), so its numbers are not directly comparable:

| Model | Seed | Items | All pairs | k=3 | k=6 | k=12 | Requests: all pairs → k=12 |
|---|---|---|---|---|---|---|---|
| jev-1.14.0 | 0 | 192 | 0.571 | 0.521 | 0.635 | 0.596 | 367 → 28 |
| jev-1.14.0 | 1 | 192 | 0.691 | 0.621 | 0.682 | 0.699 | 367 → 29 |
| liquid/d1.2-ultra | 0 | 96 | 0.942 | 0.791 | 0.942 | 0.955 | 92 → 14 |

The second model's pair answers cluster far better (ARI 0.94 on its sample), and blocking at 12 neighbours then matches it, but the sample is half the size. Across the two Jev samples the all-pairs score moves from 0.57 to 0.69, which shows how much a single sample can shift these numbers.

## 5. `minimize`: can an input be shrunk with fewer rounds? (simulated)

**Setup.** An input of n lines in which exactly two lines matter; a simulated judge answers "does this input still show the problem?" correctly except that it flips its verdict with the stated probability (noise). No model is involved. **Baseline:** classic sequential delta debugging against the same judge, which asks one question at a time. **What we change:** ask every candidate reduction of a round together (and optionally several times, "votes"), then confirm the result.

**Columns.** *Exact*: the share of 50 trials that ended on exactly the two required lines (higher is better); in brackets, the average number of judgments (lower is better). *Steps*: how many times the algorithm had to wait for answers, which stands in for latency (jephos / sequential).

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

**Result.** With a perfect judge, batching all candidate reductions into one round found exactly the two required lines every time using 30% fewer judgments and about 6x fewer sequential steps than classic delta debugging, which is the speed-up that matters when each step is a network round trip. With a judge that gets 2% of verdicts wrong, one vote per candidate finds the right lines in only 48% of runs at 256 lines (the one-at-a-time baseline: 24%); asking each candidate three times and averaging raises that to 100%, at three times the judgments. This is a simulation: the errors here are independent coin flips, which is the easiest case for repeating a question; a real model tends to repeat its own mistakes, so real gains from votes will be smaller. No real model was run on this primitive.

![Batching cuts the waiting steps about six-fold; repeated judgments recover most of what noise destroys.](figures/minimize.png)

*Batching cuts the waiting steps about six-fold; repeated judgments recover most of what noise destroys.*

## 6. `search`: how wide a beam does a tree walk need? (simulated)

**Setup.** A tree with 512 leaves (8 children per node, 3 levels); each of 400 items has a true leaf; at each node a simulated model picks the child that contains it with probability 1 minus the per-node error. **Baseline:** none; a flat question over all leaves is not possible here. **What we vary:** the beam, the number of paths kept alive at each level.

**Columns.** *Leaf accuracy* (higher is better): the share of items whose found leaf is the true one. *Judgments per item* (lower is better); items with identical text share judgments, so this is an average over all input items.

| Per-node error | Beam | Leaf accuracy ↑ | Judgments per item ↓ |
|---|---|---|---|
| 0.05 per node | 1 | 83.3% | 2.08 |
| ★ **0.05 per node** | **2** | **96.3%** | **3.52** |
| 0.05 per node | 3 | 95.5% | 4.93 |
| 0.1 per node | 1 | 70.0% | 2.04 |
| ★ **0.1 per node** | **2** | **89.7%** | **3.52** |
| 0.1 per node | 3 | 88.2% | 4.93 |
| 0.2 per node | 1 | 56.5% | 1.98 |
| ★ **0.2 per node** | **2** | **81.2%** | **3.52** |
| 0.2 per node | 3 | 81.8% | 4.93 |

★ = the narrowest beam within 3% of the best accuracy at that error rate.

**Result.** A beam of 1 (always follow the single best child) finds the right leaf 83% of the time when the simulated model errs 5% of the time at each level; keeping the best two paths alive raises that to 96% for 1.7x the judgments, and a third path adds nothing (96%). The pattern is the same at 10% and 20% error. There is no brute-force row: a tree with 512 leaves cannot be asked as one flat pick-one-of-512 question (one question holds at most 255 options), which is the reason to walk a tree at all. Simulated; no real model or real hierarchy was run on this primitive yet.

![A second path per item repairs most early mistakes; a third adds cost without benefit.](figures/search.png)

*A second path per item repairs most early mistakes; a third adds cost without benefit.*
