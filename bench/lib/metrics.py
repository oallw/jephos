"""Calibration metrics shared by the benchmarks: threshold fitting and risk-coverage."""

from __future__ import annotations

import random
import statistics
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Operating:
    threshold: float
    coverage: float  # fraction of items answered (not abstained)
    precision: float  # correct among answered; 1.0 when nothing is answered


def operating_point(confidences: Sequence[float], correct: Sequence[bool], threshold: float) -> Operating:
    """Answer an item when its confidence >= threshold; abstain otherwise."""
    answered = [ok for c, ok in zip(confidences, correct, strict=True) if c >= threshold]
    if not answered:
        return Operating(threshold, 0.0, 1.0)
    return Operating(threshold, len(answered) / len(confidences), sum(answered) / len(answered))


def fit_threshold(confidences: Sequence[float], correct: Sequence[bool], target_precision: float) -> float:
    """Lowest threshold whose precision on this sample reaches the target; above every confidence if none does."""
    candidates = sorted(set(confidences))
    for t in candidates:
        if operating_point(confidences, correct, t).precision >= target_precision:
            return t
    return (candidates[-1] if candidates else 0.0) + 1e-9


def risk_coverage(confidences: Sequence[float], correct: Sequence[bool], thresholds: Sequence[float]) -> list[Operating]:
    return [operating_point(confidences, correct, t) for t in thresholds]


def expected_calibration_error(confidences: Sequence[float], correct: Sequence[bool], bins: int = 10) -> float:
    n = len(confidences)
    total = 0.0
    for b in range(bins):
        lo, hi = b / bins, (b + 1) / bins
        idx = [i for i, c in enumerate(confidences) if lo <= c < hi or (b == bins - 1 and c == 1.0)]
        if idx:
            conf = sum(confidences[i] for i in idx) / len(idx)
            acc = sum(correct[i] for i in idx) / len(idx)
            total += len(idx) / n * abs(conf - acc)
    return total


def brier(confidences: Sequence[float], correct: Sequence[bool]) -> float:
    """Mean squared gap between confidence and correctness."""
    return sum((c - ok) ** 2 for c, ok in zip(confidences, correct, strict=True)) / len(confidences)


def calibration_sweep(
    cal: tuple[Sequence[float], Sequence[bool]],
    test: tuple[Sequence[float], Sequence[bool]],
    targets: Sequence[float],
    sizes: Sequence[int],
    rng: random.Random,
    repeats: int = 30,
) -> dict:
    """For each target precision: raw 0.5, the oracle threshold fitted on the test set, and thresholds fitted on random
    calibration subsets of each size. A size equal to the whole pool is fitted once."""
    cal_conf, cal_ok = cal
    test_conf, test_ok = test
    out: dict = {}
    for target in targets:
        oracle = operating_point(test_conf, test_ok, fit_threshold(test_conf, test_ok, target))
        rows: dict = {
            "raw_0.5": operating_point(test_conf, test_ok, 0.5).__dict__,
            "oracle_on_test": oracle.__dict__,
            "fitted": {},
        }
        for size in sizes:
            if size > len(cal_conf):
                continue
            reps = 1 if size == len(cal_conf) else repeats
            points = []
            for _ in range(reps):
                idx = rng.sample(range(len(cal_conf)), size)
                t = fit_threshold([cal_conf[i] for i in idx], [cal_ok[i] for i in idx], target)
                points.append(operating_point(test_conf, test_ok, t))
            precisions = [p.precision for p in points]
            rows["fitted"][str(size)] = {
                "threshold_mean": round(statistics.mean(p.threshold for p in points), 3),
                "threshold_sd": round(statistics.pstdev(p.threshold for p in points), 3),
                "precision_mean": round(statistics.mean(precisions), 4),
                "precision_min": round(min(precisions), 4),
                "share_meeting_target": round(sum(p >= target for p in precisions) / len(precisions), 2),
                "coverage_mean": round(statistics.mean(p.coverage for p in points), 3),
            }
        out[str(target)] = rows
    return out
