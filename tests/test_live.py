"""Opt-in test against the real Jev API. Skipped unless TYPESAFE_API_KEY is set.

Asserts shape only — never model values, which are not ours to pin.
"""

import os

import anyio
import pytest

from jephos.backend import TypeSafeBackend
from jephos.types import ScoreA, ScoreQ

pytestmark = pytest.mark.skipif(not os.environ.get("TYPESAFE_API_KEY"), reason="TYPESAFE_API_KEY not set")


def test_typesafe_backend_returns_a_well_shaped_score_answer():
    from typesafe_sdk import AsyncTypeSafeClient

    async def run():
        async with AsyncTypeSafeClient(model="jev-1.13.0") as client:
            backend = TypeSafeBackend(client)
            return await backend.ask(
                "",
                {"era": ScoreQ(instructions="How old-sounding is the name 'Mildred'?", criteria=["young", "middle", "old"])},
            )

    result = anyio.run(run)

    assert result.model  # resolved version string; never asserted to equal anything specific
    assert result.request_id
    answer = result.answers["era"]
    assert isinstance(answer, ScoreA)
    assert 0 <= answer.score <= 2
    assert 0 <= answer.confidence <= 1
    assert set(answer.probabilities) == {0, 1, 2}
