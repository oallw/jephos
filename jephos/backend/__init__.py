"""Backend implementations: translate jephos questions to and from a decision-model API.

- `TypeSafeBackend` (typesafe.py) wraps typesafe-sdk. Requires the
  `typesafe` extra; importing this package does not.
- `ReplayBackend` (replay.py) replays a committed JSONL fixture. No network,
  no SDK — the test suite's default path.
- `DirectHttpBackend` (direct_http.py) talks to any System One-format HTTP
  API directly (TypeSafe, OpenRouter, ... — see vendors.py). No SDK either.
- `CostCappedBackend` (budget.py) wraps any backend with a hard dollar cap.
"""

from jephos.backend.base import AskResult, Backend, BackendError, FatalBackendError, RetryableError
from jephos.backend.budget import CostCappedBackend
from jephos.backend.replay import ReplayBackend

__all__ = [
    "AskResult",
    "Backend",
    "BackendError",
    "CostCappedBackend",
    "DirectHttpBackend",
    "FatalBackendError",
    "ReplayBackend",
    "RetryableError",
    "TypeSafeBackend",
]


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
