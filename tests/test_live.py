"""Opt-in tests against the real Jev API. Skipped unless TYPESAFE_API_KEY is set.

Assert shape only — never model values, which are not ours to pin. Covers
both SDK-backed and SDK-free backends, so a real request also proves
DirectHttpBackend's hand-built wire format actually matches the API.

Run with request/response debug logging:
    TYPESAFE_API_KEY=... uv run pytest tests/test_live.py -v --log-cli-level=DEBUG
"""

import os

import anyio
import pytest

from jephos.schema import ScoreA, ScoreQ

pytestmark = pytest.mark.skipif(not os.environ.get("TYPESAFE_API_KEY"), reason="TYPESAFE_API_KEY not set")

QUESTION = {"era": ScoreQ(instructions="How old-sounding is the name 'Mildred'?", criteria=["young", "middle", "old"])}


def _assert_well_shaped(result):
    assert result.model  # resolved version string; never asserted to equal anything specific
    assert result.request_id
    answer = result.answers["era"]
    assert isinstance(answer, ScoreA)
    assert 0 <= answer.score <= 2
    assert 0 <= answer.confidence <= 1
    assert set(answer.probabilities) == {0, 1, 2}


def test_typesafe_backend_returns_a_well_shaped_score_answer():
    from typesafe_sdk import AsyncTypeSafeClient

    from jephos.backend.typesafe import TypeSafeBackend

    async def run():
        async with AsyncTypeSafeClient(model="jev-1.13.0") as client:
            return await TypeSafeBackend(client).ask("", QUESTION)

    _assert_well_shaped(anyio.run(run))


def test_direct_http_backend_returns_a_well_shaped_score_answer():
    from jephos.backend.direct_http import DirectHttpBackend

    backend = DirectHttpBackend(model="jev-1.13.0")
    _assert_well_shaped(anyio.run(lambda: backend.ask("", QUESTION)))
