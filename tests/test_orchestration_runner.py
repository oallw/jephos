import contextlib
import json
import math
import tempfile
from pathlib import Path

import anyio
import pytest
from support import DeterministicBackend, LatencyBackend

from jephos.backend.replay import ReplayBackend
from jephos.orchestration.cache import InMemoryCache, cache_key
from jephos.orchestration.runner import Ask, RunStats, _pack, run_judgments, stream_judgments
from jephos.probe import Probe, score
from jephos.schema import ScoreA, ScoreQ, answer_to_wire, digest

LEVELS = ["low", "medium", "high"]


def _probe(version: int = 1) -> Probe:
    return Probe(name="urgency", version=version, question=score("How urgent is this?", LEVELS))


def _asks(n: int) -> list[Ask]:
    return [Ask(key=f"item-{i}", question=ScoreQ(instructions=f"item {i}", criteria=LEVELS)) for i in range(n)]


def test_packing_splits_n_items_into_ceil_n_over_pack_size_requests_with_correct_names():
    backend = DeterministicBackend()
    asks = _asks(23)

    result = run_judgments(asks, _probe(), backend=backend, cache=InMemoryCache(), pack_size=10)

    assert result.judgments == 23
    assert result.requests == math.ceil(23 / 10)
    assert backend.calls == math.ceil(23 / 10)
    for _state, questions in backend.received:
        assert list(questions.keys()) == [f"i{i}" for i in range(len(questions))]


def test_run_result_reports_wall_time():
    backend = DeterministicBackend()
    result = run_judgments(_asks(5), _probe(), backend=backend, cache=InMemoryCache(), pack_size=10)
    assert result.wall_time > 0


def test_cache_hit_suppresses_a_second_request():
    asks = _asks(5)
    fixture_records = [
        {
            "question_digest": digest(ask.question),
            "model": "jev-1.13.0",
            "request_id": "req-fixture",
            "answer": answer_to_wire(ScoreA(score=1.0, confidence=0.9, probabilities={0: 0.1, 1: 0.8, 2: 0.1})),
            "input_tokens": 5,
            "output_tokens": 1,
        }
        for ask in asks
    ]

    def _run(backend, cache):
        return run_judgments(asks, _probe(), backend=backend, cache=cache, pack_size=10)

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


def test_rerun_of_mostly_cached_sequence_costs_one_request_not_one_per_pack():
    """Regression test for the up-front-lookup fix: a Sequence[Ask] input
    with an already-warm cache must do one cache.get_many for the whole
    input, sending only misses through the packer — not a lookup per pack
    that leaves scattered misses each costing their own pack's request.
    """
    asks = _asks(100)
    # Exclude one item per future pack-of-25 (indices 0, 25, 50, 75) so the
    # 4 misses land one per pack on the rerun below — this is what exposes
    # per-pack lookup costing 4 requests instead of 1.
    warm = [a for i, a in enumerate(asks) if i % 25 != 0]
    backend = DeterministicBackend()
    cache = InMemoryCache()

    run_judgments(warm, _probe(), backend=backend, cache=cache, pack_size=25)
    backend.calls = 0

    result = run_judgments(asks, _probe(), backend=backend, cache=cache, pack_size=25)

    assert result.cache_hits == 96
    assert result.judgments == 100
    assert result.requests == 1  # not ceil(4 misses spread across 4 packs) == 4
    assert backend.calls == 1


def test_up_front_cache_lookup_failure_leaves_no_journal_file_and_propagates(tmp_path):
    # The up-front cache.get_many (Fix 1) must run before the journal file
    # or any anyio streams are created — otherwise a raising/cancelled
    # get_many leaks an open journal handle. Regression test: a cache whose
    # get_many always raises must propagate the error and never create the
    # journal file.
    class _BrokenCache:
        model_id: str | None = "jev-test"

        async def get_many(self, keys):
            raise RuntimeError("cache backend unavailable")

        async def set_many(self, items):
            raise AssertionError("should never be called")

    journal_path = tmp_path / "journal.jsonl"
    with pytest.raises(RuntimeError, match="cache backend unavailable"):
        run_judgments(_asks(3), _probe(), backend=DeterministicBackend(), cache=_BrokenCache(), journal_path=journal_path)

    assert not journal_path.exists()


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
    asks = _asks(7)
    backend = DeterministicBackend()

    with tempfile.TemporaryDirectory() as tmp:
        journal_path = Path(tmp) / "journal.jsonl"
        first = run_judgments(asks, _probe(), backend=backend, cache=InMemoryCache(), pack_size=3, journal_path=journal_path)

        with open(journal_path) as f:
            lines = [json.loads(line) for line in f]
        assert len(lines) == 7

        replay = ReplayBackend(journal_path)
        second = run_judgments(asks, _probe(), backend=replay, cache=InMemoryCache(), pack_size=3)

        assert second.answers == first.answers


def test_failing_pack_splits_retries_both_halves_and_keeps_the_successes():
    asks = _asks(4) + [Ask(key="poison", question=ScoreQ(instructions="POISON item", criteria=LEVELS))]

    def fail_when(questions):
        return any("POISON" in str(q.instructions) for q in questions.values())

    backend = DeterministicBackend(fail_when=fail_when)

    result = run_judgments(asks, _probe(), backend=backend, cache=InMemoryCache(), pack_size=10)

    assert result.failed == ("poison",)
    assert set(result.answers) == {f"item-{i}" for i in range(4)}


def test_failing_pack_of_one_logs_a_warning_with_the_key_and_exception(caplog):
    asks = [Ask(key="poison", question=ScoreQ(instructions="POISON item", criteria=LEVELS))]

    def fail_when(questions):
        return any("POISON" in str(q.instructions) for q in questions.values())

    backend = DeterministicBackend(fail_when=fail_when)

    with caplog.at_level("WARNING", logger="jephos.orchestration.runner"):
        result = run_judgments(asks, _probe(), backend=backend, cache=InMemoryCache(), pack_size=10)

    assert result.failed == ("poison",)
    [record] = [r for r in caplog.records if "poison" in r.getMessage()]
    assert "RuntimeError" in record.getMessage() or "simulated failure" in record.getMessage()


def test_integration_50_items_end_to_end_through_replay_backend_deterministic():
    asks = _asks(50)
    with tempfile.TemporaryDirectory() as tmp:
        fixture_path = Path(tmp) / "fixture.jsonl"
        with open(fixture_path, "w") as f:
            for i, ask in enumerate(asks):
                record = {
                    "question_digest": digest(ask.question),
                    "model": "jev-1.13.0",
                    "request_id": f"req-{i}",
                    "answer": answer_to_wire(ScoreA(score=float(i % 3), confidence=0.9, probabilities={0: 0.1, 1: 0.1, 2: 0.8})),
                    "input_tokens": 5,
                    "output_tokens": 1,
                }
                f.write(json.dumps(record) + "\n")

        first_backend = ReplayBackend(fixture_path)
        first = run_judgments(asks, _probe(), backend=first_backend, cache=InMemoryCache(), pack_size=10)
        assert first.judgments == 50
        assert len(first.answers) == 50
        assert first.requests == 5

        second_backend = ReplayBackend(fixture_path)
        second = run_judgments(asks, _probe(), backend=second_backend, cache=InMemoryCache(), pack_size=10)
        assert second.answers == first.answers


@pytest.mark.anyio
async def test_anyio_marker_runs_under_asyncio():
    assert anyio.get_current_task().name is not None


def _mk_ask(i: int) -> Ask:
    return Ask(key=f"item-{i}", question=ScoreQ(instructions=f"item {i}", criteria=LEVELS))


@pytest.mark.anyio
async def test_pack_flushes_on_size():
    send, receive = anyio.create_memory_object_stream[Ask](10)
    for i in range(5):
        send.send_nowait(_mk_ask(i))
    send.close()

    packs = [pack async for pack in _pack(receive, pack_size=2, idle_timeout=1.0)]

    assert [len(p) for p in packs] == [2, 2, 1]
    assert [a.key for p in packs for a in p] == [f"item-{i}" for i in range(5)]


@pytest.mark.anyio
async def test_pack_flushes_on_eof_with_a_partial_pack():
    send, receive = anyio.create_memory_object_stream[Ask](10)
    for i in range(3):
        send.send_nowait(_mk_ask(i))
    send.close()

    packs = [pack async for pack in _pack(receive, pack_size=10, idle_timeout=1.0)]

    assert packs == [[_mk_ask(0), _mk_ask(1), _mk_ask(2)]]


@pytest.mark.anyio
async def test_pack_flushes_on_idle_timeout_with_items_pending():
    send, receive = anyio.create_memory_object_stream[Ask](10)

    async def feed() -> None:
        await send.send(_mk_ask(0))
        await send.send(_mk_ask(1))
        await anyio.sleep(0.2)  # >> idle_timeout below
        await send.send(_mk_ask(2))
        await send.aclose()

    packs: list[list[Ask]] = []
    async with anyio.create_task_group() as tg:
        tg.start_soon(feed)

        async def collect() -> None:
            async for pack in _pack(receive, pack_size=10, idle_timeout=0.02):
                packs.append(pack)

        tg.start_soon(collect)

    assert [len(p) for p in packs] == [2, 1]  # idle timeout flushed the first two early


@pytest.mark.anyio
async def test_pack_conserves_every_item_across_size_and_idle_flushes():
    send, receive = anyio.create_memory_object_stream[Ask](50)

    async def feed() -> None:
        for i in range(37):
            await send.send(_mk_ask(i))
            if i % 7 == 0:
                await anyio.sleep(0.03)  # occasionally exceeds idle_timeout below
        await send.aclose()

    packs: list[list[Ask]] = []
    async with anyio.create_task_group() as tg:
        tg.start_soon(feed)

        async def collect() -> None:
            async for pack in _pack(receive, pack_size=5, idle_timeout=0.02):
                packs.append(pack)

        tg.start_soon(collect)

    seen = [a.key for p in packs for a in p]
    assert seen == [f"item-{i}" for i in range(37)]  # every item exactly once, in order
    assert all(0 < len(p) <= 5 for p in packs)


@pytest.mark.anyio
async def test_pack_yields_nothing_for_an_empty_source():
    send, receive = anyio.create_memory_object_stream[Ask](1)
    send.close()

    packs = [pack async for pack in _pack(receive, pack_size=10, idle_timeout=1.0)]

    assert packs == []


def test_run_stats_freeze_builds_a_run_result_and_measures_wall_time():
    stats = RunStats(model="jev-test")
    stats.requests = 2
    stats.cache_hits = 1
    stats.judgments = 3
    stats.input_tokens = 40
    stats.output_tokens = 8
    stats.failed.append("bad-key")

    result = stats.freeze({"a": ScoreA(score=1.0, confidence=0.5, probabilities={0: 1.0})})

    assert result.answers == {"a": ScoreA(score=1.0, confidence=0.5, probabilities={0: 1.0})}
    assert (result.requests, result.cache_hits, result.judgments) == (2, 1, 3)
    assert (result.input_tokens, result.output_tokens) == (40, 8)
    assert result.failed == ("bad-key",)
    assert result.wall_time >= 0.0


@pytest.mark.anyio
async def test_stream_judgments_yields_every_answer_exactly_once():
    asks = _asks(12)
    backend = DeterministicBackend()

    seen: dict[str, ScoreA] = {}
    async with stream_judgments(asks, _probe(), backend=backend, cache=InMemoryCache(), pack_size=5) as (stats, results):
        async for key, answer in results:
            seen[key] = answer

    assert set(seen) == {a.key for a in asks}
    assert stats.judgments == 12
    assert stats.requests == math.ceil(12 / 5)


@pytest.mark.anyio
async def test_stream_judgments_yields_in_completion_order_not_input_order():
    asks = _asks(2) + [Ask(key="slow-item", question=ScoreQ(instructions="slow", criteria=LEVELS))]

    def delay(questions):
        return 0.05 if any("slow" in str(q.instructions) for q in questions.values()) else 0.0

    backend = LatencyBackend(delay)

    order: list[str] = []
    async with stream_judgments(asks, _probe(), backend=backend, cache=InMemoryCache(), pack_size=1) as (_stats, results):
        async for key, _answer in results:
            order.append(key)

    assert order[-1] == "slow-item"  # the deliberately slow pack finishes last


async def _as_async_iter(items):
    for item in items:
        yield item


@pytest.mark.anyio
async def test_stream_judgments_checks_cache_per_micro_batch():
    """asks_receive is fed as a genuine AsyncIterable (not a Sequence) here,
    matching what filter_stream/label_stream actually hand stream_judgments
    (a MemoryObjectReceiveStream) — this is what keeps the fix for the
    Sequence input case (one up-front cache.get_many) from applying here,
    so this test still exercises the original per-pack lookup path.
    """
    asks = _asks(5)
    fixture_records = [
        {
            "question_digest": digest(ask.question),
            "model": "jev-1.13.0",
            "request_id": "req-fixture",
            "answer": answer_to_wire(ScoreA(score=1.0, confidence=0.9, probabilities={0: 0.1, 1: 0.8, 2: 0.1})),
            "input_tokens": 5,
            "output_tokens": 1,
        }
        for ask in asks
    ]
    with tempfile.TemporaryDirectory() as tmp:
        fixture_path = Path(tmp) / "fixture.jsonl"
        with open(fixture_path, "w") as f:
            for record in fixture_records:
                f.write(json.dumps(record) + "\n")

        cache = InMemoryCache()
        backend = ReplayBackend(fixture_path)
        async with stream_judgments(
            _as_async_iter(asks), _probe(), backend=backend, cache=cache, pack_size=10
        ) as (stats, results):
            async for _key, _answer in results:
                pass
        assert stats.requests == 1

        # second stream, same cache, SMALLER pack_size so multiple packs each do
        # their own cache lookup: every item still comes from cache, no backend call
        second_backend = ReplayBackend(fixture_path)
        async with stream_judgments(
            _as_async_iter(asks), _probe(), backend=second_backend, cache=cache, pack_size=2
        ) as (stats2, results2):
            hits = [pair async for pair in results2]
        assert stats2.cache_hits == 5
        assert stats2.requests == 0
        assert len(hits) == 5


@pytest.mark.anyio
async def test_stream_judgments_split_on_failure_still_isolates_one_bad_item():
    asks = _asks(4) + [Ask(key="poison", question=ScoreQ(instructions="POISON item", criteria=LEVELS))]

    def fail_when(questions):
        return any("POISON" in str(q.instructions) for q in questions.values())

    backend = DeterministicBackend(fail_when=fail_when)

    seen: dict[str, ScoreA] = {}
    async with stream_judgments(asks, _probe(), backend=backend, cache=InMemoryCache(), pack_size=10) as (stats, results):
        async for key, answer in results:
            seen[key] = answer

    assert set(seen) == {f"item-{i}" for i in range(4)}
    assert stats.failed == ["poison"]


@pytest.mark.anyio
async def test_stream_judgments_writes_a_journal_line_per_judgment():
    asks = _asks(6)
    with tempfile.TemporaryDirectory() as tmp:
        journal_path = Path(tmp) / "journal.jsonl"
        async with stream_judgments(
            asks, _probe(), backend=DeterministicBackend(), cache=InMemoryCache(), pack_size=3, journal_path=journal_path
        ) as (_stats, results):
            async for _key, _answer in results:
                pass
        with open(journal_path) as f:
            lines = [json.loads(line) for line in f]
        assert len(lines) == 6


@pytest.mark.anyio
async def test_stream_judgments_closes_cleanly_on_an_early_break():
    asks = _asks(20)
    backend = LatencyBackend(0.02)  # slow enough that a second pack shouldn't finish before we break
    cache = InMemoryCache()

    with tempfile.TemporaryDirectory() as tmp:
        journal_path = Path(tmp) / "journal.jsonl"
        first_key = None
        async with stream_judgments(
            asks, _probe(), backend=backend, cache=cache, pack_size=1, journal_path=journal_path
        ) as (_stats, results), contextlib.aclosing(results):
            async for key, _answer in results:
                first_key = key
                break  # early exit while other packs are still in flight

        assert first_key is not None
        # cancellation stopped most of the remaining 19 single-item packs from ever completing
        assert backend.calls < 20
        with open(journal_path) as f:
            journal_lines_at_exit = sum(1 for _ in f)
        assert journal_lines_at_exit == backend.calls  # journal reflects exactly what actually ran, file is closed/flushed


@pytest.mark.anyio
async def test_stream_judgments_surfaces_a_caller_exception_unwrapped():
    asks = _asks(3)
    with pytest.raises(ValueError, match="boom"):
        async with stream_judgments(asks, _probe(), backend=DeterministicBackend(), cache=InMemoryCache()) as (_stats, results):
            async for _key, _answer in results:
                raise ValueError("boom")


@pytest.mark.anyio
async def test_stream_judgments_populates_an_externally_supplied_stats_object():
    # A caller that only has access to an AsyncIterator (filter_stream/
    # label_stream's own return shape, not the (stats, results) tuple
    # stream_judgments itself yields) still needs a way to read the final
    # counters -- passing in its own RunStats and having stream_judgments
    # mutate that instance in place is that way.
    asks = _asks(12)
    backend = DeterministicBackend()
    external_stats = RunStats()

    async with stream_judgments(
        asks, _probe(), backend=backend, cache=InMemoryCache(), pack_size=5, stats=external_stats
    ) as (stats, results):
        assert stats is external_stats
        async for _key, _answer in results:
            pass

    assert external_stats.judgments == 12
    assert external_stats.requests == math.ceil(12 / 5)
