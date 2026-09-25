import json

import anyio
import pytest

from jephos.backend.replay import ReplayBackend
from jephos.schema import ScoreA, ScoreQ, digest


def _write_fixture(path, records):
    with open(path, "w") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def test_replay_backend_returns_recorded_answers_and_counts_calls(tmp_path):
    q = ScoreQ(instructions="How urgent?", criteria=["low", "high"])
    fixture = tmp_path / "fixture.jsonl"
    _write_fixture(
        fixture,
        [
            {
                "question_digest": digest(q),
                "model": "jev-1.13.0",
                "request_id": "req-1",
                "answer": {"type": "score", "score": 1.0, "confidence": 0.9, "probabilities": {"0": 0.1, "1": 0.9}},
                "input_tokens": 42,
                "output_tokens": 7,
            }
        ],
    )
    backend = ReplayBackend(fixture)

    result = anyio.run(lambda: backend.ask("", {"only": q}))

    assert backend.calls == 1
    assert result.model == "jev-1.13.0"
    assert result.request_id == "req-1"
    assert result.input_tokens == 42
    assert result.output_tokens == 7
    assert isinstance(result.answers["only"], ScoreA)
    assert result.answers["only"].score == 1.0


def test_replay_backend_counts_pack_tokens_once_per_request_not_per_question(tmp_path):
    # The journal duplicates a pack's token total onto every judgment's line
    # (each line is self-contained). Replaying several judgments from the
    # same original pack in one ask() call must count that total once, by
    # request_id — not once per judgment, which would inflate it by the
    # pack size.
    q1 = ScoreQ(instructions="site one", criteria=["low", "high"])
    q2 = ScoreQ(instructions="site two", criteria=["low", "high"])
    fixture = tmp_path / "fixture.jsonl"
    _write_fixture(
        fixture,
        [
            {
                "question_digest": digest(q),
                "model": "jev-1.13.0",
                "request_id": "req-shared",
                "answer": {"type": "score", "score": 1.0, "confidence": 0.9, "probabilities": {"0": 0.1, "1": 0.9}},
                "input_tokens": 100,
                "output_tokens": 10,
            }
            for q in (q1, q2)
        ],
    )
    backend = ReplayBackend(fixture)

    result = anyio.run(lambda: backend.ask("", {"a": q1, "b": q2}))

    assert result.input_tokens == 100
    assert result.output_tokens == 10


def test_replay_backend_raises_on_unrecorded_question(tmp_path):
    fixture = tmp_path / "fixture.jsonl"
    _write_fixture(fixture, [])
    backend = ReplayBackend(fixture)

    with pytest.raises(KeyError):
        anyio.run(lambda: backend.ask("", {"only": ScoreQ(instructions="unseen", criteria=["a", "b"])}))
