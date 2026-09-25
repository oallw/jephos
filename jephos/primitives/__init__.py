"""jephos's algorithms: label and filter today; rank, group, match, minimize, search later.

Each primitive's own `build_asks`/`route_answers` are deliberately not
re-exported here: label's and filter's share a name but not a signature, so
a caller wanting either imports it from that primitive's own module
(`jephos.primitives.label`/`jephos.primitives.filter`) rather than from here.
"""

from jephos.primitives.filter import FilteredItems, FilterResult, filter, filter_async
from jephos.primitives.label import LabelResult, RoutedItems, label, label_async, route

__all__ = [
    "FilterResult",
    "FilteredItems",
    "LabelResult",
    "RoutedItems",
    "filter",
    "filter_async",
    "label",
    "label_async",
    "route",
]
