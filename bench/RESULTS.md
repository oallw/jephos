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
| `match`: judge only near candidates | Yes: F1 0.947 vs 0.958 at 300 of 20,000 pairs (an easy benchmark) | 1.5% of the pairs, 67x fewer requests |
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

![Jev (jev-1.14.0). Every primitive on one model: absolute score against ground truth against total input tokens. Each ringed marker is a brute force; each arrow goes to the cheapest reshape that keeps 97% of its score, labelled with its setting. Moving left without dropping is the aim.](figures/pareto_jev.png)

*Jev (jev-1.14.0). Every primitive on one model: absolute score against ground truth against total input tokens. Each ringed marker is a brute force; each arrow goes to the cheapest reshape that keeps 97% of its score, labelled with its setting. Moving left without dropping is the aim.*

![d1.2-ultra (Liquid AI, through OpenRouter), on smaller samples. Every primitive on one model: absolute score against ground truth against total input tokens. Each ringed marker is a brute force; each arrow goes to the cheapest reshape that keeps 97% of its score, labelled with its setting. Moving left without dropping is the aim.](figures/pareto_d12.png)

*d1.2-ultra (Liquid AI, through OpenRouter), on smaller samples. Every primitive on one model: absolute score against ground truth against total input tokens. Each ringed marker is a brute force; each arrow goes to the cheapest reshape that keeps 97% of its score, labelled with its setting. Moving left without dropping is the aim.*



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

**With a fitted plan.** `Filter.fit` runs the questions at 1 per request on a slice of other pairs as the reference, then at each candidate pack size, and keeps the largest pack size that changes no more decisions than the model does when asked twice. Flip rate is against the brute force run:

| Model | Run | AUROC ↑ | Flip rate vs brute force ↓ | Requests ↓ | Input tokens ↓ | Cost ↓ | Wall time ↓ |
|---|---|---|---|---|---|---|---|
| jev-1.14.0 | 1 per request (brute force, 1200 pairs) | 0.957 | - | 1200 | 642,986 | $0.0270 | 25.9 s |
| jev-1.14.0 | with the fitted plan (100 per request) | 0.956 | 0.67% (8 pairs) | 13 | 335,553 | $0.0141 | 0.8 s |
| jev-1.14.0 | fitting the plan (once, on 200 other pairs) | - | - | 350 | 342,555 | $0.0144 | 7.7 s |
| liquid/d1.2-ultra | 1 per request (brute force, 400 pairs) | 0.966 | - | 400 | 110,801 | $0.0047 | 14.5 s |
| liquid/d1.2-ultra | with the fitted plan (100 per request) | 0.959 | 1.00% (4 pairs) | 5 | 108,431 | $0.0046 | 1.5 s |
| liquid/d1.2-ultra | fitting the plan (once, on 100 other pairs) | - | - | 175 | 121,136 | $0.0051 | 7.5 s |

On Jev the fit picked 100 per request, the same as the best hand-set row, and the fitted run's flip rate stays within the repeat run's. On the second model it also picked 100, but its fitted run flipped 1% of decisions where a repeat of the brute force flipped none: the fit estimates the model's own noise from a repeat run on only half of a small slice, which cannot tell a 1% change from none, so on a model whose repeat runs are identical it is too permissive. The fit costs about as much as a quarter to a half of one brute-force run of this size.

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
| jev-1.14.0 | 0 | 96 | 0.505 | 0.399 | 0.552 | 0.519 | 92 → 14 |
| jev-1.14.0 | 1 | 192 | 0.691 | 0.621 | 0.682 | 0.699 | 367 → 29 |
| liquid/d1.2-ultra | 0 | 96 | 0.942 | 0.791 | 0.942 | 0.955 | 92 → 14 |

Jev's low ARI here comes from the wording of the question, not from the reshaping: with a description of what "same" means it matches the second model (section 8.5). The second model's pair answers cluster far better (ARI 0.94 on its sample), and blocking at 12 neighbours then matches it, but the sample is half the size. Across the two Jev samples the all-pairs score moves from 0.57 to 0.69, which shows how much a single sample can shift these numbers.

**With a fitted plan.** `Group.fit` runs the blocker on all items, judges a sample of anchor items against their neighbours up to the largest count it may ask for (50, or 30 for the smaller sample), clusters the anchors with only the nearest k neighbours and with all of them, and keeps the smallest k whose clustering agrees with the larger one (adjusted Rand index at least 0.9, by a conservative lower bound over resampled anchors):

| Model | Run | ARI ↑ | Pairs judged ↓ | Requests ↓ | Input tokens ↓ | Cost ↓ | Wall time ↓ |
|---|---|---|---|---|---|---|---|
| jev-1.14.0 | all pairs (brute force, 192 items) | 0.571 | 100% | 367 | 1,136,767 | $0.0477 | 8.5 s |
| jev-1.14.0 | with the fitted plan (25 neighbours) | 0.595 | 15.8% | 59 | 180,002 | $0.0076 | 1.8 s |
| jev-1.14.0 | fitting the plan (once, 60 anchors) | - | 2,670 pairs | 54 | 166,592 | $0.0070 | 1.5 s |
| liquid/d1.2-ultra | all pairs (brute force, 96 items) | 0.942 | 100% | 92 | 307,782 | $0.0129 | 4.6 s |
| liquid/d1.2-ultra | with the fitted plan (25 neighbours) | 0.942 | 33.5% | 32 | 103,013 | $0.0043 | 1.6 s |
| liquid/d1.2-ultra | fitting the plan (once, 60 anchors) | - | 1,146 pairs | 23 | 77,746 | $0.0033 | 2.1 s |

On Jev the fit asked for 25 neighbours (the 12-neighbour estimate, 0.895 with a lower bound of 0.862, fell just under the 0.9 bar), so the fitted run judged 16% of all pairs instead of the 33% the earlier pair-recall estimator needed, and scored 0.595 against 0.571 for all pairs; a fixed 12 neighbours scores the same on 7% of the pairs and a fixed 6 scores 0.636 on 4%. On the second model it asked for 25 of the 30 it was allowed and judged a third of all pairs for the same ARI as all pairs. So the fit now costs about half what it did, but it still asks for about twice the neighbours that clustering needs: agreement with the clustering at the maximum is a safe guide, not a tight one. Run offline on the saved judgments of the three samples with five fit seeds each, the same estimator chose 6 or 12 every time, so the live picks here are within its seed-to-seed spread (and the tolerance of 0.9 was tuned on those three samples).

## 5. `match`: can two lists be lined up without judging every pair?

**Setup.** 100 product listings from one shop (Abt) are lined up one-to-one against 200 listings from another (Buy) that contain every partner plus 100 listings with no partner on the left (the Abt-Buy entity-matching benchmark, one-to-one subsample; the data is downloaded at runtime). The question is "do these two product listings describe the same product?" **Brute force:** judge all pairs and pick the best one-to-one assignment. **What we change:** judge only each left record's k nearest right records by text embedding (the caller's blocking function, not part of jephos), or the neighbour count `Match.fit` chooses. Model jev-1.14.0, 8 requests in flight, 50 pairs per request.

**Columns.** *Precision*: the share of the pairs returned that are right; *recall*: the share of the true pairs that were found; *F1*: their harmonic mean (all higher is better). *Pairs judged*: how many of the pairs were asked.

| Run | Precision ↑ | Recall ↑ | F1 ↑ | Pairs judged ↓ | Requests ↓ | Input tokens ↓ | Cost ↓ | Wall time ↓ |
|---|---|---|---|---|---|---|---|---|
| all pairs (brute force, 20,000 pairs) | 1.000 | 0.920 | 0.958 | 20,000 (100.0%) | 400 | 1,735,300 | $0.0729 | 9.8 s |
| 1 nearest neighbour | 0.989 | 0.870 | 0.925 | 100 (0.5%) | 2 | 8,545 | $0.0004 | 0.2 s |
| ★ **3 nearest** | **1.000** | **0.900** | **0.947** | **300 (1.5%)** | **6** | **25,912** | **$0.0011** | **0.2 s** |
| 5 nearest | 1.000 | 0.920 | 0.958 | 500 (2.5%) | 10 | 43,254 | $0.0018 | 0.4 s |
| 10 nearest | 1.000 | 0.920 | 0.958 | 1,000 (5.0%) | 20 | 86,311 | $0.0036 | 0.9 s |
| with the fitted plan (6 nearest) | 1.000 | 0.920 | 0.958 | 600 (3.0%) | 13 | 51,959 | $0.0022 | 0.5 s |
| fitting the plan (once, on 60 left records) | - | - | - | 1,200 | 24 | 103,582 | $0.0043 | 0.7 s |

★ = cheapest blocked row whose F1 is within 3% of the brute force's.

**Result.** Judging only each record's 3 nearest candidates (by text embedding) found the same matches as judging all 20,000 pairs (0.947 F1 against 0.958), in 300 pairs, 6 requests and 0.2 s instead of 400 requests and 9.8 s, at 1.5% of the tokens. The fit chose 6 neighbours and matched the brute force's F1 exactly at 3.0% of the pairs; fitting itself cost $0.0043. This benchmark is easy: product names usually carry the model code on both sides, so the true partner is already among the 5 nearest by embedding for every record, and the brute force itself is limited by recall (it declines 8 of 100 pairs the gold says match), not by wrong matches. The assignment step makes no difference when no two left records compete for a partner, which was the case here for Jev; on the second model's smaller sample greedy and optimal one-to-one assignment picked different pairs (optimal maximises the total of P(match) minus the threshold, which is not the same as the number of correct pairs). One run on a 100 by 200 subsample; a second model on 60 by 100.

![Matching: blocking to the nearest few candidates loses nothing here at a few percent of the pairs.](figures/match.png)

*Matching: blocking to the nearest few candidates loses nothing here at a few percent of the pairs.*

More runs (F1 of the brute force, of 3 nearest neighbours, and of the fitted plan; the second model's sample is smaller):

| Model | Sample | All pairs F1 | 3 neighbours F1 | Fitted plan F1 | Requests: all pairs → 3 neighbours | Tokens: all pairs → 3 neighbours |
|---|---|---|---|---|---|---|
| jev-1.14.0 | 100 x 200 | 0.958 | 0.947 (1.5% of pairs) | 6 neighbours: 0.958 (3.0% of pairs) | 400 → 6 | 1,735,300 → 25,912 |
| liquid/d1.2-ultra | 60 x 100 | 0.949 | 0.949 (3.0% of pairs) | 3 neighbours: 0.949 (3.0% of pairs) | 120 → 4 | 521,880 → 15,468 |

Assignment variants on the same pair probabilities (recomputed from each all-pairs run, no new requests):

| Model | Assignment | Precision ↑ | Recall ↑ | F1 ↑ | Pairs returned |
|---|---|---|---|---|---|
| jev-1.14.0 | optimal one-to-one | 1.000 | 0.920 | 0.958 | 92 |
| jev-1.14.0 | greedy one-to-one | 1.000 | 0.920 | 0.958 | 92 |
| jev-1.14.0 | many-to-one | 1.000 | 0.920 | 0.958 | 92 |
| liquid/d1.2-ultra | optimal one-to-one | 0.966 | 0.933 | 0.949 | 58 |
| liquid/d1.2-ultra | greedy one-to-one | 1.000 | 0.967 | 0.983 | 58 |
| liquid/d1.2-ultra | many-to-one | 0.983 | 0.950 | 0.966 | 58 |

## 6. `minimize`: can an input be shrunk with fewer rounds? (simulated)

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

## 7. `search`: how wide a beam does a tree walk need? (simulated)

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

## 8. More datasets

Five further experiments, chosen to test the findings above on data from outside the first ones. Each is one run on a small sample with a small cost, and the second model's samples are the smallest because its budget was nearly spent, so read the second model's numbers as a warning sign, not a measurement.

### 8.1 Many questions about one document (EvalSafe O*NET)

**Setup.** EvalSafe O*NET (TypeSafe, Apache-2.0) has synthetic workplace documents with 50 yes/no, ordinal and choice questions each, and a reference answer for every question from the consensus of two other models. This is the setting the library's request packing was made for: a request carries one document once and up to N of its questions. 6 documents (288 questions: 150 yes/no, 96 ordinal, 42 choice) were asked one question per request (brute force) and packed 5, 10, 25 and 50 per request; questions the two reference models disagreed on are left out. The brute force was repeated on 3 documents to measure the model's own noise. Second model: 3 documents.

**Columns.** *Differs from brute force*: the share of questions whose top answer is not the same as in the first one-per-request run. *Agrees with reference*: the share of questions whose top answer is the reference consensus (not a measure of correctness, since the reference is itself model-made). 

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

![Packing 50 questions per request costs a tenth of the tokens and moves no more answers on Jev than a repeat run does; on the second model it moves about one in eight.](figures/onet.png)

*Packing 50 questions per request costs a tenth of the tokens and moves no more answers on Jev than a repeat run does; on the second model it moves about one in eight.*

**Result.** On Jev, packing all 50 questions of a document into one request kept 83% agreement with the reference (the same as the brute force), changed 2.1% of top answers (a repeat of the brute force changed 2.2%) and used 11% of the input tokens: 6 requests instead of 288 for six documents. The second model behaves differently: a repeat of its brute force changed none of 38 answers, but every packed run changed 8% to 13% of 138, the agreement with the reference fell by up to three points, and the answers' probabilities moved more (total-variation distance 0.07 to 0.11 against 0.01 on Jev). So the same reshape is nearly free on one model and not on another, which is why the fit has to be run per model. Small samples: 138 to 288 questions, 3 to 6 documents.

### 8.2 Independent tasks (When2Call)

**Setup.** NVIDIA's When2Call (CC BY 4.0): a user request and the tools on offer, and the job is to pick the kind of reply (answer directly, call a tool, ask for more information, or say it cannot be done). Each task is a four-way Choice question with its own text, so packing can save only per-request overhead, not repeated content. Tasks are balanced across reply types; the gold reply type is the dataset's.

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

**Result.** Packing 5 or 25 tasks per request kept accuracy on Jev (0.73 to 0.75, the range of the two brute-force runs) and changed 1% to 3% of answers, within the repeat run's 5%, but saved 36% to 44% of the tokens rather than 89%, because the tool lists dominate and are not shared. The wall time fell by more than the tokens did (3.3 s to 0.2 s) because far fewer requests were needed. On the second model (60 tasks) the token count barely changed (16,961 to 16,619) and 7% of answers moved. Packing independent tasks is a latency and request-count saving, not a token saving.

### 8.3 A harder match (Amazon-Google)

**Setup.** 100 Amazon products against 1100 Google products, of which only 100 are the partners (the Leipzig Amazon-Google benchmark, one-to-one subsample, rendered as title plus manufacturer). All 110,000 pairs would cost about $0.3, so the brute force was not run and the rows are scored against the gold matches. Blocking recall (a partner among the k nearest by embedding): k=1: 0.80, k=3: 0.99, k=5: 1.00, k=10: 1.00, k=20: 1.00.

| Run | Precision ↑ | Recall ↑ | F1 ↑ | Pairs judged ↓ | Requests ↓ | Input tokens ↓ | Cost ↓ |
|---|---|---|---|---|---|---|---|
| 1 nearest | 0.939 | 0.770 | 0.846 | 100 (0.09%) | 2 | 7,135 | $0.0003 |
| 3 nearest | 0.957 | 0.890 | 0.922 | 300 (0.27%) | 6 | 21,462 | $0.0009 |
| 5 nearest | 0.957 | 0.890 | 0.922 | 500 (0.45%) | 10 | 35,937 | $0.0015 |
| 10 nearest | 0.957 | 0.890 | 0.922 | 1,000 (0.91%) | 20 | 72,307 | $0.0030 |
| with the fitted plan (20 nearest) | 0.968 | 0.900 | 0.933 | 2,000 (1.82%) | 41 | 145,318 | $0.0061 |
| fitting the plan (once, 1,200 pairs) | - | - | - | 1,200 | 24 | 87,169 | $0.0037 |

**Result.** This is harder than Abt-Buy: F1 plateaus at 0.92 where Abt-Buy reached 0.96, because the model declines some true pairs even when the partner is in the shortlist (the partner is among the 3 nearest for 99% of records, so blocking is not the limit). Judging 3 nearest neighbours reaches the same F1 as 10 at a third of the cost. The fit asked for the maximum it was allowed, 20, which scored 0.933 (one more match found) but judged twice as many pairs as 10, so on this data it is again the cautious choice. 100 of 1,100 right records are partners; the rest are distractors.

**With the brute force.** The same data with a smaller right side, so that all pairs could be judged (Jev: 100 x 300; the second model: 60 x 200):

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

On Jev, judging 5 nearest candidates scored 0.969 against 0.964 for all pairs, at 1.7% of the tokens, and the fit chose 6 neighbours at the brute force's score. The second model matched the brute force at every neighbour count, including one. With 300 right records F1 is 0.96, with 1,100 it was 0.92: the extra distractors cost precision (0.957 against 1.000), which blocking does not remove, since the distractors that fool the model are also the nearest ones. One run per sample; see section 9 for how much such numbers move.

### 8.4 A real hierarchy (20 Newsgroups)

**Setup.** 120 posts from 19 newsgroups under five topics taken from the group names (comp, rec, sci, politics, religion) are routed to their group, either by one Choice over all 19 groups or by walking the tree: topic, then group. Unlike the simulated tree this one is small enough for a flat Choice, so the flat answer is the reference.

| Run | Group accuracy ↑ | Topic accuracy ↑ | Agrees with flat ↑ | Judgments ↓ | Requests ↓ | Input tokens ↓ | Cost ↓ |
|---|---|---|---|---|---|---|---|
| one Choice over all 19 groups (reference) | 0.825 | 0.917 | - | 120 | 5 | 66,210 | $0.0028 |
| tree walk, beam 1 | 0.750 | 0.817 | 0.867 | 240 | 10 | 59,329 | $0.0025 |
| tree walk, beam 2 | 0.750 | 0.808 | 0.858 | 360 | 15 | 89,296 | $0.0038 |
| tree walk, beam 3 | 0.758 | 0.817 | 0.867 | 480 | 20 | 118,737 | $0.0050 |
| tree walk with the fitted plan (beam 4) | 0.758 | 0.817 | 0.867 | 600 | 25 | 147,021 | $0.0062 |
| fitting the plan (once, 40 posts) | - | - | - | - | 26 | 127,953 | $0.0054 |

**Result.** A tree walk is not worth it here: the flat Choice was more accurate (0.825 against 0.750 at beam 1) at about the same cost, since 19 options are cheap. Widening the beam did not help, and the fit asked for its maximum beam of 4 (the 3% tolerance could not be met by a narrower beam on 40 posts), which costs more than the flat answer. The tree walk exists for trees whose leaves do not fit in one question (more than 255 options); this benchmark does not test that case, which is why the earlier simulated tree is the only evidence for it.

### 8.5 Does the wording of the question matter? (group)

**Setup.** Jev's score on `group` is far below the second model's (ARI 0.57 and 0.69 on 192 utterances against 0.94 on 96). The question is our own: CLINC150 provides utterances and intent names, no prompts. To separate the model from the wording, four wordings were asked on the same 96 utterances (8 intents), each utterance against its 12 nearest neighbours (659 pairs), on both models. The criteria are Noul criteria: "true: Both utterances ask a virtual assistant for the same kind of help, even if the wording, names or details differ." and "false: They ask for different kinds of help, even if they share words or a topic."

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

**Result.** Jev is very sensitive to the wording and the second model is not. With the plain question Jev judges only 32% of neighbouring pairs the same and splits the 8 intents into 45 clusters (ARI 0.52); with criteria it reaches 0.90 and with the same-action question plus criteria 0.95, matching the second model, which scores between 0.95 and 0.98 on every wording. So the low Jev numbers in the `group` section are a property of that prompt, not of the reshaping (the all-pairs brute force is equally low) and not of the sample. Criteria cost tokens, since the descriptions travel with every question: about 1.9 times the input tokens for Jev. Caveats: one sample, four wordings tried and picked by their score against the gold intents, so the best wording's 0.95 is optimistic; the `group` section and the overview chart still use the plain question, so they show the weaker setting.

### 8.6 Does the wording matter for `filter` and `match`?

**Setup.** The `group` result above suggests checking the other Noul-based primitives. Three wordings each, on 40 SciFact claims (400 pairs, pack size 25, AUROC against gold) and on Abt-Buy (60 x 100, 5 nearest candidates, F1 against gold). Plain `filter`: "Does this abstract provide evidence that bears on the claim?"; reworded: "Would a scientist cite this abstract as evidence for or against the claim?"; plain `match`: "Do these two product listings describe the same product?"; reworded: "Is this the exact same item: the same brand and the same model?". The criteria describe what yes and no mean.

| Model | Question | filter AUROC ↑ | filter: share judged yes | match F1 ↑ | match precision / recall |
|---|---|---|---|---|---|
| jev-1.14.0 | plain | 0.953 | 13.8% | 0.931 | 0.964 / 0.900 |
| jev-1.14.0 | plain, with criteria | 0.949 | 13.5% | 0.966 | 1.000 / 0.933 |
| jev-1.14.0 | reworded | 0.952 | 12.8% | 0.957 | 1.000 / 0.917 |
| liquid/d1.2-ultra | plain | 0.957 | 12.5% | 0.949 | 0.966 / 0.933 |
| liquid/d1.2-ultra | plain, with criteria | 0.953 | 9.2% | 0.940 | 0.965 / 0.917 |
| liquid/d1.2-ultra | reworded | 0.915 | 12.5% | 0.940 | 0.965 / 0.917 |

**Result.** Neither primitive shows the large swing `group` did. `filter` AUROC stays within 0.005 of the plain question for both models except the second model's reworded question (0.915 against 0.957). `match` F1 moves by 0.01 to 0.035, which is one or two pairs of 60, and the sign differs by model (criteria help Jev, slightly hurt the second model), so it is within noise on this sample size. So the sensitivity is specific to `group`'s task (deciding whether two short utterances are the same intent, with no definition of the intent), not a general property of the model. Criteria add 12% to 55% more input tokens (the descriptions travel with every question).

### 8.7 Not run

- **Hard knowledge and reasoning sets (HLE multiple choice, AA-Omniscience):** one question per item, about 500 items, answers need reasoning, so there is nothing to pack, sort, group or match. Not a fit.
- **TREC-DL for `rank`:** needs the MS MARCO passage collection and its relevance judgments, and a rank run of 100 passages per query costs about $0.05 on Jev; not set up.
- **A real failing log or diff for `minimize`:** public corpora with a known minimal failing input are large (bug databases) and were not set up; the simulated study remains the only evidence.
- **Newsgroups search on the second model, and a larger O*NET sample for it:** not run.
- **Label wording:** the options of a `label` question are the dataset's own class names, so there is no wording to vary beyond the instruction; not tested.

## 9. How much do these numbers move?

Most results here are one run of one sample, so two questions matter: how much would a repeat of the same run differ (the model's own noise and the fit's sample), and how far could the true value be from what a sample of this size shows (sampling error). Both are small samples, so the answer is: more than the 3% tolerance the tables use. Neither was measured for every number; what was measured is below.

### 9.1 Repeating the `group` runs

The blocked `group` runs and the fit were repeated with the improved question on the same utterances, with a different anchor sample for the fit each time (Jev: 5 runs; the second model: 4). The all-pairs run was not repeated.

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

On Jev the same setting scores anywhere from 0.887 to 0.971 (6 neighbours) between repeats, and the fit picked 6, 25, 12 and 12 neighbours depending on its anchor sample, so a single fit or a single run can be off by 0.08 ARI, more than the 3% tolerance. The second model was nearly deterministic on fixed settings (0.976 every time at 6 and 12 neighbours) but its fit picked 30 in two repeats and 6 in the other two; the 30-neighbour run scored 0.849 both times it ran, below the 6-neighbour run, which shows that judging more pairs does not always cluster better.

### 9.2 Sampling error of the proportions

Accuracies, recalls and flip rates are proportions of a known number of items, so a 95% Wilson interval can be computed from the counts alone:

| Quantity | Count | Value | 95% interval |
|---|---|---|---|
| O*NET, Jev: answers changed by 50 questions per request | 6/288 | 2.1% | 1.0% to 4.5% |
| O*NET, Jev: answers changed by a repeat of the brute force | 3/138 | 2.2% | 0.7% to 6.2% |
| O*NET, second model: answers changed by 50 per request | 18/138 | 13.0% | 8.4% to 19.7% |
| When2Call, Jev: brute-force accuracy | 113/150 | 75.3% | 67.9% to 81.5% |
| Newsgroups, Jev: flat Choice group accuracy | 99/120 | 82.5% | 74.7% to 88.3% |
| Newsgroups, Jev: tree walk (beam 1) group accuracy | 90/120 | 75.0% | 66.6% to 81.9% |
| Abt-Buy, Jev: recall of all pairs | 92/100 | 92.0% | 85.0% to 95.9% |

With 100 to 300 items the intervals are 5 to 15 points wide. The 3% tolerance that picks the starred rows is smaller than that, so a starred row is a reasonable choice from the data, not a statistically established tie with the brute force. Two settings are clearly different only when their intervals do not overlap: the flat Choice and the tree walk on newsgroups (74.7% to 88.3% against 66.6% to 81.9%) overlap, so that comparison is suggestive, not established.

### 9.3 What would tighten this

- Save every item's answer in the result files, so differences between two settings on the same items can be tested as paired differences (a paired bootstrap), which is much sharper than comparing two intervals. The result files keep only aggregates, so this was not possible for the existing runs.
- Repeat the headline comparisons three to five times (the cost of a repeat is the cost of the run; most headline runs cost a few cents) and report the range, as in 9.1.
- Run on more samples per dataset rather than more repeats of one sample, since sample choice moved results more than model noise did (the two Jev `group` samples scored 0.57 and 0.69 under the plain question).
