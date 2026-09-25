"""Backend implementations: translate jephos questions to and from a Jev-compatible API.

- `TypeSafeBackend` (typesafe.py) wraps typesafe-sdk. Requires the
  `typesafe` extra; importing this package does not.
- `ReplayBackend` (replay.py) replays a committed JSONL fixture. No network,
  no SDK — the test suite's default path.
- `DirectHttpBackend` (direct_http.py) talks to the Jev API directly over
  HTTP. No SDK either; demonstrates that jephos.schema's question types are
  sufficient on their own.
"""

from jephos.backend.base import AskResult, Backend
from jephos.backend.replay import ReplayBackend

__all__ = ["AskResult", "Backend", "ReplayBackend", "TypeSafeBackend", "DirectHttpBackend"]


def __getattr__(name: str) -> object:
    # TypeSafeBackend needs typesafe-sdk installed; DirectHttpBackend needs
    # nothing extra but is kept alongside it rather than eagerly imported,
    # so `import jephos.backend` never has a side effect beyond stdlib +
    # anyio. Both resolve on first access, same as a normal import would.
    if name == "TypeSafeBackend":
        from jephos.backend.typesafe import TypeSafeBackend

        return TypeSafeBackend
    if name == "DirectHttpBackend":
        from jephos.backend.direct_http import DirectHttpBackend

        return DirectHttpBackend
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
