"""Paired bootstrap for the difference between two runs scored on the same items.

Two runs on the same items share their easy and hard cases, so the difference per item is far less noisy than comparing two
intervals. Items from one source are not independent: ten pairs of one SciFact claim, or the questions of one document, move
together, so `clusters` names the unit to resample (the claim, not the pair) and the interval widens to match.

    paired_difference(a, b, clusters=claim_ids)                 # mean of a - b per item
    paired_bootstrap(statistic, n, clusters=claim_ids)          # any statistic of an index sample, e.g. an AUROC difference
    exact_mcnemar_p(only_a_right, only_b_right)                 # for two runs scored right/wrong on the same items

Results report the interval, not a verdict: an interval that includes 0 is a difference these data cannot show.
"""

from __future__ import annotations

import math
import random
import statistics
from collections.abc import Callable, Hashable, Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Interval:
    estimate: float  # the statistic on the full sample
    low: float
    high: float
    n_items: int
    n_clusters: int

    @property
    def excludes_zero(self) -> bool:
        return self.low > 0 or self.high < 0

    def rounded(self, digits: int = 3) -> list[float]:
        return [round(self.estimate, digits), round(self.low, digits), round(self.high, digits)]


def paired_bootstrap(
    statistic: Callable[[Sequence[int]], float],
    n: int,
    *,
    clusters: Sequence[Hashable] | None = None,
    resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> Interval:
    """Percentile interval of `statistic(indices)` over resamples of the n items, drawing whole clusters with replacement.

    `statistic` receives the item indices of one resample (repeats allowed) and returns a number, so it can be a mean
    difference or a metric of the two runs such as AUROC or F1. Without `clusters` every item is its own cluster.
    """
    if n < 2:
        raise ValueError("a bootstrap needs at least two items")
    if clusters is not None and len(clusters) != n:
        raise ValueError("clusters must have one entry per item")
    members: dict[Hashable, list[int]] = {}
    for i in range(n):
        members.setdefault(i if clusters is None else clusters[i], []).append(i)
    groups = list(members.values())
    if len(groups) < 2:
        raise ValueError("a bootstrap needs at least two clusters")
    rng = random.Random(seed)
    draws = sorted(statistic([i for g in rng.choices(groups, k=len(groups)) for i in g]) for _ in range(resamples))
    tail = (1 - confidence) / 2
    low = draws[int(tail * resamples)]
    high = draws[min(resamples - 1, int((1 - tail) * resamples))]
    return Interval(statistic(range(n)), low, high, n, len(groups))


def paired_difference(
    a: Sequence[float],
    b: Sequence[float],
    *,
    clusters: Sequence[Hashable] | None = None,
    resamples: int = 2000,
    seed: int = 0,
    confidence: float = 0.95,
) -> Interval:
    """Mean of a - b over the items, with a cluster bootstrap interval. a and b are per-item scores in the same item order."""
    if len(a) != len(b):
        raise ValueError("a and b must score the same items")
    diff = [x - y for x, y in zip(a, b, strict=True)]
    return paired_bootstrap(
        lambda idx: statistics.fmean(diff[i] for i in idx),
        len(diff),
        clusters=clusters,
        resamples=resamples,
        seed=seed,
        confidence=confidence,
    )


def exact_mcnemar_p(only_a: int, only_b: int) -> float:
    """Two-sided exact binomial p-value for the discordant counts."""
    n = only_a + only_b
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(only_a, only_b) + 1)) / 2**n
    return min(1.0, 2 * tail)
