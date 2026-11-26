"""jephos — patterns for building with decision models such as TypeSafe's Jev.

Core (this import) needs only anyio: no backend-specific SDK. `TypeSafeBackend`
resolves lazily and needs the `typesafe` extra; `ReplayBackend` and
`DirectHttpBackend` need nothing extra.

Each primitive's own `build_asks`/`route_answers` are not re-exported here:
they share a name but not a signature, so import them from the primitive's own
module (`jephos.primitives.label` and so on).
"""

from jephos.algorithm import (
    Algorithm,
    BackendExecutor,
    Executor,
    ExecutorLike,
    Request,
    Round,
    RoundResult,
    Usage,
    drive,
    drive_async,
    drive_with,
    drive_with_async,
    executor_for,
    gather,
    pack,
    unpack,
)
from jephos.backend.base import AskResult, Backend, BackendError, FatalBackendError, RetryableError
from jephos.backend.budget import CostCappedBackend
from jephos.backend.replay import ReplayBackend
from jephos.candidates import Blocker, CrossBlocker, Shortlist
from jephos.orchestration.runner import Ask, RunResult, RunStats, run_judgments, run_judgments_async, stream_judgments
from jephos.plan import DEFAULT_TOLERANCE, CandidateEstimate, Plan, PlanMismatchError
from jephos.primitives._common import ResultStream
from jephos.primitives.filter import Filter, FilteredItem, FilterResult, filter
from jephos.primitives.group import Group, GroupResult, group
from jephos.primitives.label import Label, LabeledItem, LabelResult, label, route
from jephos.primitives.match import Match, MatchResult, match
from jephos.primitives.minimize import Chunker, LineChunker, Minimize, MinimizeResult, minimize
from jephos.primitives.rank import Rank, RankResult, rank
from jephos.primitives.search import Search, SearchResult, Tree, search
from jephos.results import Result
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
    "Algorithm",
    "Answer",
    "Ask",
    "AskResult",
    "Backend",
    "BackendExecutor",
    "Blocker",
    "CandidateEstimate",
    "CrossBlocker",
    "DEFAULT_TOLERANCE",
    "Executor",
    "ExecutorLike",
    "Filter",
    "Group",
    "Label",
    "Match",
    "Minimize",
    "Plan",
    "PlanMismatchError",
    "Rank",
    "Request",
    "Result",
    "Round",
    "RoundResult",
    "Search",
    "Shortlist",
    "Usage",
    "drive",
    "drive_async",
    "drive_with",
    "drive_with_async",
    "executor_for",
    "gather",
    "pack",
    "unpack",
    "BackendError",
    "CostCappedBackend",
    "ChoiceA",
    "ChoiceQ",
    "Chunker",
    "DirectHttpBackend",
    "FatalBackendError",
    "FilterResult",
    "FilteredItem",
    "GroupResult",
    "JSONContent",
    "LabelResult",
    "LabeledItem",
    "Limits",
    "LineChunker",
    "MatchResult",
    "MinimizeResult",
    "NoulA",
    "NoulCriteria",
    "NoulQ",
    "Question",
    "RankResult",
    "ResultStream",
    "ReplayBackend",
    "RetryableError",
    "RunResult",
    "RunStats",
    "ScoreA",
    "ScoreQ",
    "SearchResult",
    "Tree",
    "TypeSafeBackend",
    "choice",
    "filter",
    "group",
    "label",
    "match",
    "minimize",
    "noul",
    "rank",
    "route",
    "run_judgments",
    "run_judgments_async",
    "score",
    "search",
    "stream_judgments",
]


def __getattr__(name: str) -> object:
    if name in ("TypeSafeBackend", "DirectHttpBackend"):
        from jephos import backend

        return getattr(backend, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
