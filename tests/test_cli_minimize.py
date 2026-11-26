import json

import pytest
from click.testing import CliRunner

from jephos.backend.base import AskResult, Limits
from jephos.cli.main import cli
from jephos.schema import NoulA

QUESTION = "does this log still show the failure?"
LOG = "start\nconnecting\nERROR: disk full\nretrying\ndone\n"


class ContainsBackend:
    """P(yes) is 0.95 for a text containing `needle` and 0.05 otherwise; a request containing `bad` raises."""

    def __init__(self, needle, bad=None):
        self.needle = needle
        self.bad = bad
        self.limits = Limits(max_in_flight=4)
        self.calls = 0
        self.received = []

    async def ask(self, state, questions):
        self.calls += 1
        self.received.append(questions)
        answers = {}
        for name, q in questions.items():
            text = q.instructions["item"]
            if self.bad is not None and self.bad in text:
                raise RuntimeError("simulated failure")
            answers[name] = NoulA(noul=0.95 if self.needle in text else 0.05)
        return AskResult(answers=answers, model="needle-model", request_id=f"req-{self.calls}", input_tokens=10, output_tokens=5)


@pytest.fixture
def backend(monkeypatch):
    fake = ContainsBackend("ERROR")
    monkeypatch.setattr("jephos.cli.main._build_backend", lambda opts: fake)
    return fake


def _run(args=(), text=LOG):
    return CliRunner().invoke(cli, ["minimize", QUESTION, *args], input=text)


def test_minimize_is_listed_in_the_top_level_help():
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "minimize" in result.output


def test_minimize_prints_the_minimal_text_on_stdout_and_a_json_summary_on_stderr(backend):
    result = _run()
    assert result.exit_code == 0, result.output
    assert result.stdout == "ERROR: disk full\n"
    summary = json.loads(result.stderr.splitlines()[0])
    assert summary == {"confirmed": True, "judgments": 5, "removed": 5, "rounds": 3}


def test_minimize_stdout_is_only_the_minimal_text(backend):
    result = _run()
    assert "rounds" not in result.stdout
    assert "request(s)" not in result.stdout


def test_minimize_reads_a_file_path(backend, tmp_path):
    path = tmp_path / "app.log"
    path.write_text("ok\nERROR: boom\nok\n")
    result = CliRunner().invoke(cli, ["minimize", QUESTION, str(path)])
    assert result.exit_code == 0, result.output
    assert result.stdout == "ERROR: boom\n"


def test_minimize_input_without_a_trailing_newline_still_ends_its_output_with_one(backend):
    result = _run(text="ok\nERROR: boom\nok")
    assert result.exit_code == 0, result.output
    assert result.stdout == "ERROR: boom\n"


def test_minimize_no_confirm_skips_the_confirmation_round(backend):
    confirmed = _run()
    skipped = _run(["--no-confirm"])
    assert skipped.stdout == "ERROR: disk full\n"
    assert json.loads(skipped.stderr.splitlines()[0]) == {"confirmed": False, "judgments": 4, "removed": 5, "rounds": 2}
    assert json.loads(confirmed.stderr.splitlines()[0])["rounds"] == 3


def test_minimize_max_rounds_stops_early_and_strict_then_fails_for_lack_of_confirmation(backend):
    result = _run(["--max-rounds", "1"])
    assert result.exit_code == 0, result.output
    assert result.stdout == "start\nconnecting\nERROR: disk full\n"
    assert json.loads(result.stderr.splitlines()[0]) == {"confirmed": False, "judgments": 6, "removed": 3, "rounds": 2}
    strict = _run(["--max-rounds", "1", "--strict"])
    assert strict.exit_code == 1


def test_minimize_strict_exits_zero_when_confirmed(backend):
    assert _run(["--strict"]).exit_code == 0


def test_minimize_strict_with_no_confirm_is_a_usage_error(backend):
    result = _run(["--strict", "--no-confirm"])
    assert result.exit_code == 2
    assert "--strict needs the confirmation round" in result.output


def test_minimize_accept_above_is_the_pass_bar(backend):
    result = _run(["--accept-above", "0.99"])
    assert result.exit_code == 0, result.output
    assert result.stdout == LOG
    assert json.loads(result.stderr.splitlines()[0])["removed"] == 0


def test_minimize_pack_size_splits_the_candidates_across_requests(backend):
    result = _run(["--pack-size", "1", "--no-confirm"])
    assert result.exit_code == 0, result.output
    assert backend.calls == 4  # two rounds of two candidates, one per request


def test_minimize_failed_judgments_count_as_not_misbehaving(monkeypatch):
    fake = ContainsBackend("ERROR", bad="retrying")
    monkeypatch.setattr("jephos.cli.main._build_backend", lambda opts: fake)
    result = _run(["--pack-size", "1"])
    assert result.exit_code == 0, result.output
    assert result.stdout == "ERROR: disk full\n"


def test_minimize_dry_run_prints_the_first_rounds_questions_and_makes_no_request(backend):
    result = _run(["--dry-run"])
    assert result.exit_code == 0, result.output
    lines = [json.loads(line) for line in result.stdout.splitlines()]
    assert [line["question"]["instructions"] for line in lines] == [
        {"item": "start\nconnecting\nERROR: disk full", "question": QUESTION},
        {"item": "retrying\ndone\n", "question": QUESTION},
    ]
    assert backend.calls == 0


def test_minimize_logs_a_usage_summary(backend, caplog):
    with caplog.at_level("INFO"):
        result = _run()
    assert result.exit_code == 0, result.output
    assert any(r.message.startswith("3 request(s), 5 judgment(s), 30 in / 15 out tokens") for r in caplog.records)


def test_minimize_empty_input_is_a_clean_error(backend):
    result = _run(text="\n\n")
    assert result.exit_code == 1
    assert "nothing to minimize" in result.output
    assert backend.calls == 0


def test_minimize_missing_file_is_a_usage_error(tmp_path):
    result = CliRunner().invoke(cli, ["minimize", QUESTION, str(tmp_path / "nope.log")])
    assert result.exit_code == 2


def test_minimize_usage_error_without_a_question():
    result = CliRunner().invoke(cli, ["minimize"])
    assert result.exit_code == 2


def test_minimize_chunk_accepts_only_lines():
    assert CliRunner().invoke(cli, ["minimize", QUESTION, "--chunk", "words"], input="a\n").exit_code == 2
