"""jephos's algorithms: filter, label, rank, group, match, search and minimize.

Each primitive's own `build_asks`/`route_answers` are deliberately not re-exported here: they share a name but not a signature,
so a caller wanting one imports it from that primitive's own module (`jephos.primitives.label` and so on).
"""

from jephos.primitives.filter import Filter, FilteredItem, FilterResult, filter
from jephos.primitives.group import Group, GroupResult, group
from jephos.primitives.label import Label, LabeledItem, LabelResult, label, route
from jephos.primitives.match import Match, MatchResult, match
from jephos.primitives.minimize import Chunker, LineChunker, Minimize, MinimizeResult, minimize
from jephos.primitives.rank import Rank, RankResult, rank
from jephos.primitives.search import Search, SearchResult, Tree, search

__all__ = [
    "Chunker",
    "Filter",
    "FilterResult",
    "FilteredItem",
    "Group",
    "GroupResult",
    "Label",
    "LabelResult",
    "LabeledItem",
    "LineChunker",
    "Match",
    "MatchResult",
    "Minimize",
    "MinimizeResult",
    "Rank",
    "RankResult",
    "Search",
    "SearchResult",
    "Tree",
    "filter",
    "group",
    "label",
    "match",
    "minimize",
    "rank",
    "route",
    "search",
]
