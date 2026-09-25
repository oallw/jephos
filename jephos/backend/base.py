"""The Backend protocol every jephos primitive runs against, and its response envelope.

No SDK import here on purpose: a caller who writes their own Backend
(pointed at a different decision model, or a test double) never needs to
install typesafe-sdk to do it. jephos.backend.typesafe imports the SDK;
jephos.backend.replay and this module do not.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from jephos.schema import Answer, JSONContent, Limits, Question


@dataclass(frozen=True)
class AskResult:
    """One ask() call's answers plus the metadata the journal needs.

    `model` is the RESOLVED version, never an alias — deliberately the only
    place jephos learns it: a Backend.model_id property would need a value
    before any response exists, and "last call" state on a shared backend
    races once orchestration.runner fires packs concurrently.
    """

    answers: Mapping[str, Answer]
    model: str
    request_id: str | None
    input_tokens: int | None
    output_tokens: int | None


class Backend(Protocol):
    @property
    def limits(self) -> Limits: ...

    async def ask(self, state: JSONContent, questions: Mapping[str, Question]) -> AskResult: ...
