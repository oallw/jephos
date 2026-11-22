"""jephos — patterns for building with decision models such as TypeSafe's Jev.

Core (this import) needs only anyio: no backend-specific SDK. `TypeSafeBackend`
resolves lazily and needs the `typesafe` extra; `ReplayBackend` and
`DirectHttpBackend` need nothing extra.

Each primitive's own `build_asks`/`route_answers` are not re-exported here:
label's, filter's and rank's share a name but not a signature, so import either
from its own module (`jephos.primitives.label`/`jephos.primitives.filter`/
`jephos.primitives.rank`).
"""

from jephos.backend.base import AskResult, Backend, BackendError, FatalBackendError, RetryableError
from jephos.backend.budget import CostCappedBackend
from jephos.backend.replay import ReplayBackend
from jephos.orchestration.runner import Ask, RunResult, RunStats, run_judgments, run_judgments_async, stream_judgments
from jephos.primitives.filter import FilteredItem, FilteredItems, FilterResult, filter, filter_async, filter_stream
from jephos.primitives.label import LabeledItem, LabelResult, RoutedItems, label, label_async, label_stream, route
from jephos.primitives.rank import RankedItems, RankResult, rank, rank_async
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
    choice,
    noul,
    score,
)

__all__ = [
    "Answer",
    "Ask",
    "AskResult",
    "Backend",
    "BackendError",
    "CostCappedBackend",
    "ChoiceA",
    "ChoiceQ",
    "DirectHttpBackend",
    "FatalBackendError",
    "FilterResult",
    "FilteredItem",
    "FilteredItems",
    "JSONContent",
    "LabelResult",
    "LabeledItem",
    "Limits",
    "NoulA",
    "NoulCriteria",
    "NoulQ",
    "Question",
    "RankResult",
    "RankedItems",
    "ReplayBackend",
    "RetryableError",
    "RoutedItems",
    "RunResult",
    "RunStats",
    "ScoreA",
    "ScoreQ",
    "TypeSafeBackend",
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
