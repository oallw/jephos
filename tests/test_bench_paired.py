import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "lib"))

from paired import paired_bootstrap, paired_difference  # noqa: E402


def test_identical_runs_have_a_zero_interval() -> None:
    scores = [0.1 * (i % 7) for i in range(60)]
    interval = paired_difference(scores, scores)
    assert interval.rounded() == [0.0, 0.0, 0.0]
    assert not interval.excludes_zero


def test_a_consistent_gain_excludes_zero() -> None:
    base = [0.1 * (i % 7) for i in range(60)]
    interval = paired_difference([x + 0.05 for x in base], base)
    assert interval.estimate == pytest.approx(0.05)
    assert interval.low == pytest.approx(0.05) and interval.high == pytest.approx(0.05)
    assert interval.excludes_zero


def test_noisy_differences_include_zero() -> None:
    a = [1.0 if i % 2 else 0.0 for i in range(40)]
    b = [0.0 if i % 2 else 1.0 for i in range(40)]
    interval = paired_difference(a, b, seed=1)
    assert interval.estimate == 0.0
    assert interval.low < 0 < interval.high


def test_clusters_widen_the_interval() -> None:
    # Ten items per cluster share one difference: resampling pairs would call this tight, resampling claims must not.
    gains = [0.2, -0.1, 0.3, -0.2, 0.1, 0.0, 0.25, -0.15]
    a = [g for g in gains for _ in range(10)]
    b = [0.0] * len(a)
    clusters = [c for c in range(len(gains)) for _ in range(10)]
    by_item = paired_difference(a, b, seed=2)
    by_cluster = paired_difference(a, b, clusters=clusters, seed=2)
    assert by_cluster.n_clusters == 8
    assert by_cluster.high - by_cluster.low > 2 * (by_item.high - by_item.low)


def test_any_statistic_of_an_index_sample() -> None:
    values = [0, 1, 1, 1, 0, 1, 1, 0, 1, 1]
    interval = paired_bootstrap(lambda idx: sum(values[i] for i in idx) / len(idx), len(values), resamples=500)
    assert interval.estimate == pytest.approx(0.7)
    assert interval.low <= 0.7 <= interval.high


def test_rejects_misaligned_input() -> None:
    with pytest.raises(ValueError):
        paired_difference([1.0, 2.0], [1.0])
    with pytest.raises(ValueError):
        paired_bootstrap(lambda idx: 0.0, 5, clusters=[0, 0, 0, 0, 0])
