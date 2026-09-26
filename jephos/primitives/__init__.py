"""jephos's algorithms: label, filter and rank today; group, match, minimize, search later.

Each primitive's own `build_asks`/`route_answers` are deliberately not
re-exported here: label's, filter's and rank's share a name but not a
signature, so a caller wanting one imports it from that primitive's own
module (`jephos.primitives.label`/`jephos.primitives.filter`/`jephos.primitives.rank`)
rather than from here.
"""

from jephos.primitives.filter import FilteredItem, FilteredItems, FilterResult, filter, filter_async, filter_stream
from jephos.primitives.label import LabeledItem, LabelResult, RoutedItems, label, label_async, label_stream, route
from jephos.primitives.rank import RankedItems, RankResult, rank, rank_async

__all__ = [
    "FilterResult",
    "FilteredItem",
    "FilteredItems",
    "LabelResult",
    "LabeledItem",
    "RankResult",
    "RankedItems",
    "RoutedItems",
    "filter",
    "filter_async",
    "filter_stream",
    "label",
    "label_async",
    "label_stream",
    "rank",
    "rank_async",
    "route",
]
