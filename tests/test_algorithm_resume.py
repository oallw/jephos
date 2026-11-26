"""Resuming a run from its journal: what is answered from it, what is asked again, and what the journal looks like after."""

import json
import logging

import pytest

from jephos.algorithm import BackendExecutor, Round, Usage, drive
from jephos.backend.base import AskResult
from jephos.backend.replay import ReplayBackend
from jephos.orchestration.runner import Ask
from jephos.schema import Limits, NoulA, NoulQ


class Constant:
    """Answers every question with `value` and records each request's question texts, in the order they were sent."""

    def __init__(self, value, *, model="m-1"):
        self.limits = Limits(max_in_flight=1)
        self.value = value
        self.model = model
        self.requests: list[list[str]] = []

    async def ask(self, state, questions):
        self.requests.append([str(q.instructions) for q in questions.values()])
        answers = {n: NoulA(noul=self.value) for n in questions}
        return AskResult(answers=answers, model=self.model, request_id="r", input_tokens=10, output_tokens=1, cost=0.5)


def asks(*names, together=None, probe_name=None):
    return [Ask(key=n, question=NoulQ(instructions=n), together=together, probe_name=probe_name) for n in names]


def run_round(executor, round_):
    seen = []

    def algorithm():
        seen.append((yield round_))

    drive(algorithm(), executor)
    return seen[0]


def journal_lines(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def test_a_resumed_run_answers_what_the_journal_holds_and_asks_only_the_rest(tmp_path):
    path = tmp_path / "run.jsonl"
    run_round(BackendExecutor(Constant(0.25), journal_path=path), Round(asks("a", "b", "c"), name="triage"))

    later = Constant(0.75)
    result = run_round(BackendExecutor(later, journal_path=path, resume=True), Round(asks("a", "b", "c", "d"), name="triage"))

    assert later.requests == [["d"]]
    assert result.answers == {"a": NoulA(0.25), "b": NoulA(0.25), "c": NoulA(0.25), "d": NoulA(0.75)}
    assert result.failed == ()
    assert result.usage.judgments == 4
    assert result.usage.cached == 3
    assert result.usage.requests == 1
    assert result.usage.input_tokens == 10
    assert len(journal_lines(path)) == 4  # answers taken from the journal are not written to it again


def test_without_resume_the_journal_is_not_read(tmp_path):
    path = tmp_path / "run.jsonl"
    run_round(BackendExecutor(Constant(0.25), journal_path=path), Round(asks("a"), name="triage"))

    later = Constant(0.75)
    result = run_round(BackendExecutor(later, journal_path=path), Round(asks("a"), name="triage"))

    assert later.requests == [["a"]]
    assert result.answers == {"a": NoulA(0.75)}
    assert result.usage.cached == 0


def test_a_fully_resumed_round_sends_nothing_and_reports_the_journals_model(tmp_path):
    path = tmp_path / "run.jsonl"
    run_round(BackendExecutor(Constant(0.25, model="m-old"), journal_path=path), Round(asks("a", "b")))

    later = Constant(0.75, model="m-new")
    result = run_round(BackendExecutor(later, journal_path=path, resume=True), Round(asks("a", "b")))

    assert later.requests == []
    assert result.model == "m-old"
    assert result.usage == Usage(requests=0, judgments=2, cached=2, wall_time=result.usage.wall_time)


def test_a_fresh_round_is_asked_again_and_does_not_displace_earlier_answers(tmp_path):
    path = tmp_path / "run.jsonl"
    run_round(BackendExecutor(Constant(0.25), journal_path=path), Round(asks("a"), name="confirm"))

    confirming = Constant(0.5)
    fresh = run_round(BackendExecutor(confirming, journal_path=path, resume=True), Round(asks("a"), name="confirm", fresh=True))

    assert confirming.requests == [["a"]]
    assert fresh.answers == {"a": NoulA(0.5)}
    assert fresh.usage.cached == 0
    assert [line["fresh"] for line in journal_lines(path)] == [False, True]
    assert [line["answer"]["noul"] for line in journal_lines(path)] == [0.25, 0.5]

    resumed = run_round(BackendExecutor(Constant(0.75), journal_path=path, resume=True), Round(asks("a"), name="confirm"))

    assert resumed.answers == {"a": NoulA(0.25)}


def test_the_most_recent_matching_answer_wins(tmp_path):
    path = tmp_path / "run.jsonl"
    run_round(BackendExecutor(Constant(0.25), journal_path=path), Round(asks("a")))
    run_round(BackendExecutor(Constant(0.5), journal_path=path), Round(asks("a")))

    result = run_round(BackendExecutor(Constant(0.75), journal_path=path, resume=True), Round(asks("a")))

    assert result.answers == {"a": NoulA(0.5)}


def test_the_same_question_under_a_different_state_is_not_shared(tmp_path):
    path = tmp_path / "run.jsonl"
    run_round(BackendExecutor(Constant(0.25), journal_path=path), Round(asks("a"), name="rank", state={"query": "cats"}))

    later = Constant(0.75)
    executor = BackendExecutor(later, journal_path=path, resume=True)
    other_state = run_round(executor, Round(asks("a"), name="rank", state={"query": "dogs"}))
    same_state = run_round(executor, Round(asks("a"), name="rank", state={"query": "cats"}))

    assert later.requests == [["a"]]
    assert other_state.answers == {"a": NoulA(0.75)}
    assert same_state.answers == {"a": NoulA(0.25)}
    assert [line["state_digest"] == journal_lines(path)[0]["state_digest"] for line in journal_lines(path)] == [True, False]


def test_the_same_question_in_another_round_name_version_or_probe_is_not_shared(tmp_path):
    path = tmp_path / "run.jsonl"
    run_round(BackendExecutor(Constant(0.25), journal_path=path), Round(asks("a"), name="triage", version=1))

    later = Constant(0.75)
    executor = BackendExecutor(later, journal_path=path, resume=True)
    other_name = run_round(executor, Round(asks("a"), name="routing", version=1))
    other_version = run_round(executor, Round(asks("a"), name="triage", version=2))
    other_probe = run_round(executor, Round(asks("a", probe_name="gate"), name="triage", version=1))
    same = run_round(executor, Round(asks("a"), name="triage", version=1))

    assert later.requests == [["a"], ["a"], ["a"]]
    assert other_name.answers == {"a": NoulA(0.75)}
    assert other_version.answers == {"a": NoulA(0.75)}
    assert other_probe.answers == {"a": NoulA(0.75)}
    assert same.answers == {"a": NoulA(0.25)}


def test_a_together_group_is_resumed_only_when_the_journal_holds_all_of_it(tmp_path):
    path = tmp_path / "run.jsonl"
    run_round(BackendExecutor(Constant(0.25), journal_path=path), Round(asks("choice", "gate-1"), name="rank"))

    later = Constant(0.75)
    result = run_round(
        BackendExecutor(later, journal_path=path, resume=True),
        Round(asks("choice", "gate-1", "gate-2", together="final") + asks("gate-1-alone"), name="rank"),
    )

    assert later.requests == [["choice", "gate-1", "gate-2", "gate-1-alone"]]
    assert result.answers == {
        "choice": NoulA(0.75),
        "gate-1": NoulA(0.75),
        "gate-2": NoulA(0.75),
        "gate-1-alone": NoulA(0.75),
    }
    assert result.usage.cached == 0


def test_concurrent_rounds_resume_from_the_journal_as_it_was_when_the_executor_was_made(tmp_path):
    path = tmp_path / "run.jsonl"
    run_round(BackendExecutor(Constant(0.25), journal_path=path), Round(asks("a"), name="window"))

    later = Constant(0.75)
    executor = BackendExecutor(later, journal_path=path, resume=True)

    def algorithm():
        return (yield [Round(asks("a", "b"), name="window"), Round(asks("a", "b"), name="window")])

    first, second = drive(algorithm(), executor)
    following = run_round(executor, Round(asks("b"), name="window"))

    # "b" is asked by both rounds and again afterwards: this run's own answers never feed its later rounds.
    assert later.requests == [["b"], ["b"], ["b"]]
    assert first.answers == {"a": NoulA(0.25), "b": NoulA(0.75)}
    assert second.answers == {"a": NoulA(0.25), "b": NoulA(0.75)}
    assert following.answers == {"b": NoulA(0.75)}
    assert executor.totals().cached == 2
    assert executor.totals().judgments == 5


def test_a_truncated_last_line_is_skipped_with_a_warning_and_the_next_line_starts_fresh(tmp_path, caplog):
    path = tmp_path / "run.jsonl"
    run_round(BackendExecutor(Constant(0.25), journal_path=path), Round(asks("a")))
    with open(path, "a") as f:
        f.write('{"question_digest": "3f2a')  # the run was killed while writing this line

    later = Constant(0.75)
    with caplog.at_level(logging.WARNING, logger="jephos.orchestration.journal"):
        executor = BackendExecutor(later, journal_path=path, resume=True)
    result = run_round(executor, Round(asks("a", "b")))
    executor.close()

    assert "line 2 is unreadable" in caplog.text
    assert later.requests == [["b"]]
    assert result.answers == {"a": NoulA(0.25), "b": NoulA(0.75)}
    with open(path) as f:
        raw = f.read().splitlines()
    assert raw[1] == '{"question_digest": "3f2a'
    assert json.loads(raw[2])["answer"] == {"type": "noul", "noul": 0.75}

    again = run_round(BackendExecutor(Constant(0.5), journal_path=path, resume=True), Round(asks("a", "b")))

    assert again.answers == {"a": NoulA(0.25), "b": NoulA(0.75)}


def test_lines_from_an_older_journal_without_round_and_state_are_not_resumed(tmp_path):
    path = tmp_path / "old.jsonl"
    old_line = {
        "question_digest": "4839b31e07e2983150512f23798714c95ba28256bf42118a6c46a9ff4118c100",
        "probe_name": None,
        "probe_version": 0,
        "model": "m-old",
        "request_id": "r",
        "answer": {"type": "noul", "noul": 0.25},
        "timestamp": "2026-01-01T00:00:00+00:00",
        "latency": 0.1,
        "input_tokens": 10,
        "output_tokens": 1,
        "cost": None,
    }
    path.write_text(json.dumps(old_line) + "\n")
    assert run_round(BackendExecutor(ReplayBackend(path)), Round(asks("a"))).answers == {"a": NoulA(0.25)}

    later = Constant(0.75)
    result = run_round(BackendExecutor(later, journal_path=path, resume=True), Round(asks("a")))

    assert later.requests == [["a"]]
    assert result.answers == {"a": NoulA(0.75)}
    assert result.usage.cached == 0


def test_a_journal_written_with_resume_fields_still_replays_by_question(tmp_path):
    path = tmp_path / "run.jsonl"
    executor = BackendExecutor(Constant(0.25), journal_path=path)
    run_round(executor, Round(asks("a", "b"), name="triage", state={"doc": 1}))
    run_round(executor, Round(asks("c"), name="confirm", fresh=True))
    executor.close()

    replay = ReplayBackend(path)
    result = run_round(BackendExecutor(replay), Round(asks("a", "b", "c")))

    assert result.answers == {"a": NoulA(0.25), "b": NoulA(0.25), "c": NoulA(0.25)}
    assert sorted(journal_lines(path)[0]) == [
        "answer",
        "cost",
        "fresh",
        "input_tokens",
        "latency",
        "model",
        "output_tokens",
        "probe_name",
        "probe_version",
        "question_digest",
        "request_id",
        "round_name",
        "round_version",
        "state_digest",
        "timestamp",
    ]


def test_the_journal_file_is_created_only_when_a_judgment_is_written(tmp_path):
    path = tmp_path / "run.jsonl"
    executor = BackendExecutor(Constant(0.25), journal_path=path)

    run_round(executor, Round([]))

    assert not path.exists()

    run_round(executor, Round(asks("a")))
    executor.close()

    assert len(journal_lines(path)) == 1


def test_resuming_from_a_journal_that_does_not_exist_yet_asks_everything(tmp_path):
    path = tmp_path / "run.jsonl"
    later = Constant(0.75)

    result = run_round(BackendExecutor(later, journal_path=path, resume=True), Round(asks("a")))

    assert later.requests == [["a"]]
    assert result.answers == {"a": NoulA(0.75)}


def test_resume_needs_a_journal_path():
    with pytest.raises(ValueError, match="resume=True needs a journal_path"):
        BackendExecutor(Constant(0.25), resume=True)


def test_usage_adds_cached_counts():
    assert Usage(judgments=2, cached=1) + Usage(judgments=3, cached=2) == Usage(judgments=5, cached=3)
    assert Usage.parallel([Usage(cached=1), Usage(cached=4)]) == Usage(cached=5)
