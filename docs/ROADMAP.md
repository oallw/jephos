# Roadmap

## Measurement

- Check the fits on held-out data and on models other than Jev, and choose the default pack size per model.
- Failure-rate studies of the `filter`, `group` and `match` fits by resampling, as already done for `label`.
- Real data for `search` (a taxonomy with more than 255 leaves) and `minimize` (real failing inputs with a known minimal input), which are measured on simulations so far.
- A re-ranking set such as TREC-DL for `rank`.

## Features

- Cascade: a cheap first stage on every item, then a richer second stage (more options, smaller packs, votes) on the uncertain items only; `fit` picks the narrowest band that agrees with running the last stage on everything.
- Order-swap and selective voting: ask the options in both orders, and add votes only for items near the threshold.
- Cluster, then label the exemplars: label a few members per cluster and spread the label.
- A blocker diagnostic for `group` and `match`: where in the neighbour list the accepted partners sit.
- Criteria patterns for questions (near-miss false criteria, standalone score levels, scoping sentences) as documentation and small helpers.

## Completing what exists

- `plan="auto"` reuses the fit sample's answers instead of asking them again; the fit currently costs about 4.5 times the sample's judgments for `filter`.
- `rank`: send the candidate text once in the gate, and lift or document the limit of about 850 candidates in windowed ranking.
- Share journal lines between streams and `run` rounds, so a CLI journal can resume a one-liner's.
- Rate-limit feedback: slow down on 429 responses, once it is measured where they start.
- A `JsonChunker` for `minimize`, and refitting a stream after its warm-up (with a random instead of first-items warm-up sample).
