"""Wraps typesafe-sdk's AsyncTypeSafeClient as a Backend.

Requires the `typesafe` extra (`pip install jephos[typesafe]`): jephos's
core has no hard dependency on typesafe-sdk, so a caller using a different
backend never installs it. The SDK's Noul/Choice/Score classes stay behind
this module's private translation methods — jephos's own schema.py types
are what the rest of the library, and any other backend, actually use.

Not yet handled: the SDK's dict-form questions (NoulModel/ChoiceModel/
ScoreModel, tagged by a `type` key rather than a class).
"""

from __future__ import annotations

import logging
from collections.abc import Mapping

from jephos.backend.base import AskResult, Backend, FatalBackendError, Limits, RetryableError
from jephos.backend.vendors import VENDORS
from jephos.schema import Answer, ChoiceA, ChoiceQ, JSONContent, NoulA, NoulQ, Question, ScoreA

try:
    from typesafe_sdk import (
        AsyncTypeSafeClient,
        Choice,
        Noul,
        Score,
        TypeSafeAPIConnectionError,
        TypeSafeAuthenticationError,
        TypeSafeInternalServerError,
        TypeSafePermissionDeniedError,
        TypeSafeRateLimitError,
    )
    from typesafe_sdk import NoulCriteria as SdkNoulCriteria
except ImportError as error:
    raise ImportError(
        "TypeSafeBackend requires the 'typesafe-sdk' package. Install it with "
        "`pip install jephos[typesafe]` or `pip install typesafe-sdk`."
    ) from error

logger = logging.getLogger(__name__)

DEFAULT_MODEL = VENDORS["typesafe"].default_model


class TypeSafeBackend(Backend):
    """Defers HTTP retry entirely to the client's own RetryPolicy; this backend does not retry.

    `client` defaults to `AsyncTypeSafeClient(model=DEFAULT_MODEL)`, an exact
    version rather than the moving `jev-latest` alias, so judgments stay
    reproducible across model releases. Pass your own client to choose another.
    """

    def __init__(self, client: AsyncTypeSafeClient | None = None, *, limits: Limits | None = None) -> None:
        self._client = client or AsyncTypeSafeClient(model=DEFAULT_MODEL)
        self._limits = limits or Limits()

    @property
    def limits(self) -> Limits:
        return self._limits

    async def ask(self, state: JSONContent, questions: Mapping[str, Question]) -> AskResult:
        sdk_questions = {name: self._to_sdk_question(q) for name, q in questions.items()}
        logger.debug("jev request: state=%r questions=%r", state, sdk_questions)
        try:
            response = await self._client.system_one(state=state, questions=sdk_questions)
        except (TypeSafeRateLimitError, TypeSafeInternalServerError, TypeSafeAPIConnectionError) as error:
            raise RetryableError(str(error)) from error
        except (TypeSafeAuthenticationError, TypeSafePermissionDeniedError) as error:
            raise FatalBackendError(str(error)) from error
        logger.debug(
            "jev response: model=%r request_id=%r usage=%r answers=%r",
            response.model,
            response.request_id,
            response.usage,
            response.answers,
        )
        answers = {name: self._from_sdk_answer(answer) for name, answer in response.answers.items()}
        return AskResult(
            answers=answers,
            model=response.model,
            request_id=response.request_id,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
        )

    def _to_sdk_question(self, question: Question) -> Noul | Choice | Score:
        if isinstance(question, NoulQ):
            criteria = None
            if question.criteria is not None:
                criteria = SdkNoulCriteria(true=question.criteria.true, false=question.criteria.false)
            return Noul(instructions=question.instructions, criteria=criteria)
        if isinstance(question, ChoiceQ):
            return Choice(instructions=question.instructions, criteria=dict(question.criteria))
        return Score(instructions=question.instructions, criteria=list(question.criteria))

    def _from_sdk_answer(self, answer: object) -> Answer:
        if answer.type == "noul":
            return NoulA(noul=answer.noul)
        if answer.type == "choice":
            return ChoiceA(choice=answer.choice, confidence=answer.confidence, probabilities=dict(answer.probabilities))
        return ScoreA(score=answer.score, confidence=answer.confidence, probabilities=dict(answer.probabilities))
