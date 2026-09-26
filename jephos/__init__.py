"""jephos — patterns for building with TypeSafe's Jev decision model.

Core (this import) needs only anyio: no backend-specific SDK. `TypeSafeBackend`
resolves lazily and needs the `typesafe` extra; `ReplayBackend` and
`DirectHttpBackend` need nothing extra.

Each primitive's own `build_asks`/`route_answers` are not re-exported here:
label's and filter's share a name but not a signature, so import either from
its own module (`jephos.primitives.label`/`jephos.primitives.filter`).
"""

from jephos.backend.base import AskResult, Backend
from jephos.backend.replay import ReplayBackend
from jephos.orchestration.cache import Cache, InMemoryCache, cache_key
from jephos.orchestration.runner import Ask, RunResult, RunStats, run_judgments, run_judgments_async, stream_judgments
from jephos.primitives.filter import FilteredItem, FilteredItems, FilterResult, filter, filter_async, filter_stream
from jephos.primitives.label import LabeledItem, LabelResult, RoutedItems, label, label_async, label_stream, route
from jephos.primitives.rank import RankedItems, RankResult, rank, rank_async
from jephos.probe import Probe, choice, noul, score
from jephos.schema import (
    Answer,
    ChoiceA,
    ChoiceQ,
    JSONContent,
    Limits,
    NoulA,
    NoulCriteria,
    NoulQ,
    Question,
    ScoreA,
    ScoreQ,
)

__all__ = [
    "Answer",
    "Ask",
    "AskResult",
    "Backend",
    "Cache",
    "ChoiceA",
    "ChoiceQ",
    "DirectHttpBackend",
    "FilterResult",
    "FilteredItem",
    "FilteredItems",
    "InMemoryCache",
    "JSONContent",
    "LabelResult",
    "LabeledItem",
    "Limits",
    "NoulA",
    "NoulCriteria",
    "NoulQ",
    "Probe",
    "Question",
    "RankResult",
    "RankedItems",
    "ReplayBackend",
    "RoutedItems",
    "RunResult",
    "RunStats",
    "ScoreA",
    "ScoreQ",
    "TypeSafeBackend",
    "cache_key",
    "choice",
    "filter",
    "filter_async",
    "filter_stream",
    "label",
    "label_async",
    "label_stream",
    "noul",
    "rank",
    "rank_async",
    "route",
    "run_judgments",
    "run_judgments_async",
    "score",
    "stream_judgments",
]


def __getattr__(name: str) -> object:
    if name in ("TypeSafeBackend", "DirectHttpBackend"):
        from jephos import backend

        return getattr(backend, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
