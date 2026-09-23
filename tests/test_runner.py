import json
import math

from jephos.backend import ReplayBackend
from jephos.cache import InMemoryCache, cache_key
from jephos.probe import Probe, score
from jephos.runner import Judgment, run_judgments
from jephos.types import ScoreA, ScoreQ, answer_to_wire, digest

from support import DeterministicBackend

LEVELS = ["low", "medium", "high"]


def _probe(version: int = 1) -> Probe:
    return Probe(name="urgency", version=version, question=score("How urgent is this?", LEVELS))


def _judgments(n: int) -> list[Judgment]:
    return [Judgment(key=f"item-{i}", question=ScoreQ(instructions=f"item {i}", criteria=LEVELS)) for i in range(n)]


def test_packing_splits_n_items_into_ceil_n_over_pack_size_requests_with_correct_names():
    backend = DeterministicBackend()
    judgments = _judgments(23)

    result = run_judgments(judgments, _probe(), backend=backend, cache=InMemoryCache(), pack_size=10)

    assert result.judgments == 23
    assert result.requests == math.ceil(23 / 10)
    assert backend.calls == math.ceil(23 / 10)
    for questions in backend.received:
        assert list(questions.keys()) == [f"i{i}" for i in range(len(questions))]


def test_cache_hit_suppresses_a_second_request():
    fixture_records = []
    judgments = _judgments(5)
    for j in judgments:
        fixture_records.append(
            {
                "question_digest": digest(j.question),
                "model": "jev-1.13.0",
                "request_id": "req-fixture",
                "answer": answer_to_wire(ScoreA(score=1.0, confidence=0.9, probabilities={0: 0.1, 1: 0.8, 2: 0.1})),
                "input_tokens": 5,
                "output_tokens": 1,
            }
        )

    def _run(backend, cache):
        return run_judgments(judgments, _probe(), backend=backend, cache=cache, pack_size=10)

    import tempfile
    from pathlib import Path

    with tempfile.TemporaryDirectory() as tmp:
        fixture_path = Path(tmp) / "fixture.jsonl"
        with open(fixture_path, "w") as f:
            for record in fixture_records:
                f.write(json.dumps(record) + "\n")

        backend = ReplayBackend(fixture_path)
        cache = InMemoryCache()

        first = _run(backend, cache)
        assert first.requests == 1
        assert backend.calls == 1

        second = _run(backend, cache)
        assert second.cache_hits == 5
        assert backend.calls == 1  # no new request; every judgment was already cached


def test_cache_key_changes_when_probe_version_changes():
    a = cache_key("jev-1.13.0", _probe(version=1), "item-0")
    b = cache_key("jev-1.13.0", _probe(version=2), "item-0")
    assert a != b


def test_cache_key_changes_when_model_id_changes():
    probe = _probe()
    a = cache_key("jev-1.13.0", probe, "item-0")
    b = cache_key("jev-1.14.0", probe, "item-0")
    assert a != b


def test_journal_writes_one_line_per_judgment_and_replays_to_identical_results():
    import tempfile
    from pathlib import Path

    judgments = _judgments(7)
    backend = DeterministicBackend()

    with tempfile.TemporaryDirectory() as tmp:
        journal_path = Path(tmp) / "journal.jsonl"
        first = run_judgments(
            judgments, _probe(), backend=backend, cache=InMemoryCache(), pack_size=3, journal_path=journal_path
        )

        with open(journal_path) as f:
            lines = [json.loads(line) for line in f]
        assert len(lines) == 7

        replay = ReplayBackend(journal_path)
        second = run_judgments(judgments, _probe(), backend=replay, cache=InMemoryCache(), pack_size=3)

        assert second.answers == first.answers


def test_failing_pack_splits_retries_both_halves_and_keeps_the_successes():
    judgments = _judgments(4) + [Judgment(key="poison", question=ScoreQ(instructions="POISON item", criteria=LEVELS))]

    def fail_when(questions):
        return any("POISON" in str(q.instructions) for q in questions.values())

    backend = DeterministicBackend(fail_when=fail_when)

    result = run_judgments(judgments, _probe(), backend=backend, cache=InMemoryCache(), pack_size=10)

    assert result.failed == ("poison",)
    assert set(result.answers) == {f"item-{i}" for i in range(4)}


def test_integration_50_items_end_to_end_through_replay_backend_deterministic():
    import tempfile
    from pathlib import Path

    judgments = _judgments(50)
    with tempfile.TemporaryDirectory() as tmp:
        fixture_path = Path(tmp) / "fixture.jsonl"
        with open(fixture_path, "w") as f:
            for i, j in enumerate(judgments):
                record = {
                    "question_digest": digest(j.question),
                    "model": "jev-1.13.0",
                    "request_id": f"req-{i}",
                    "answer": answer_to_wire(ScoreA(score=float(i % 3), confidence=0.9, probabilities={0: 0.1, 1: 0.1, 2: 0.8})),
                    "input_tokens": 5,
                    "output_tokens": 1,
                }
                f.write(json.dumps(record) + "\n")

        first_backend = ReplayBackend(fixture_path)
        first = run_judgments(judgments, _probe(), backend=first_backend, cache=InMemoryCache(), pack_size=10)
        assert first.judgments == 50
        assert len(first.answers) == 50
        assert first.requests == 5

        second_backend = ReplayBackend(fixture_path)
        second = run_judgments(judgments, _probe(), backend=second_backend, cache=InMemoryCache(), pack_size=10)
        assert second.answers == first.answers
