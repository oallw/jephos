"""Hooks for candidate generation. jephos ships no retrieval or embedding model; the caller supplies these when they have one.

With none supplied, the reshape that depends on it is unavailable and the reference shape runs. Hooks are called before any
request is sent and their results are handed to the algorithm as data, so a caller can also pass precomputed candidates.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any, TypeAlias

Shortlist: TypeAlias = Callable[[Any, int], Sequence[str]]
"""label: the `k` option names most worth showing for this item, best first."""

Blocker: TypeAlias = Callable[[Sequence[Any], int], Sequence[Sequence[int]]]
"""group: for each item position, up to `k` neighbour positions, nearest first. Pairs not offered are never judged."""

CrossBlocker: TypeAlias = Callable[[Sequence[Any], Sequence[Any], int], Sequence[Sequence[int]]]
"""match: for each left position, up to `k` right positions, nearest first. Pairs not offered are never judged."""
