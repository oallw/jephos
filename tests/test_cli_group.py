import json

import pytest
from click.testing import CliRunner

from jephos.backend.base import AskResult, Limits
from jephos.cli.main import cli
from jephos.schema import NoulA

QUESTION = "do these two describe the same problem?"
ITEMS = ["login fails", "cannot log in", "refund late", "refund delayed", "site down"]
SAME = {frozenset(("login fails", "cannot log in")), frozenset(("refund late", "refund delayed"))}


class PairBackend:
    """P(same) is 0.9 for the pairs in `same` and 0.1 for every other pair; a request containing `bad` raises."""

    def __init__(self, same, bad=None):
        self.same = same
        self.bad = bad
        self.limits = Limits(max_in_flight=4)
        self.calls = 0
        self.received = []

    async def ask(self, state, questions):
        self.calls += 1
        self.received.append(questions)
        answers = {}
        for name, q in questions.items():
            a, b = q.instructions["a"], q.instructions["b"]
            if self.bad in (a, b):
                raise RuntimeError("simulated failure")
            answers[name] = NoulA(noul=0.9 if frozenset((a, b)) in self.same else 0.1)
        return AskResult(answers=answers, model="pair-model", request_id=f"req-{self.calls}", input_tokens=10, output_tokens=5)


@pytest.fixture
def backend(monkeypatch):
    fake = PairBackend(SAME)
    monkeypatch.setattr("jephos.cli.main._build_backend", lambda opts: fake)
    return fake


def _run(args, text="\n".join(ITEMS) + "\n"):
    return CliRunner().invoke(cli, ["group", QUESTION, *args], input=text)


def test_group_is_listed_in_the_top_level_help():
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "group" in result.output


def test_group_help_says_every_pair_is_judged():
    result = CliRunner().invoke(cli, ["group", "--help"])
    assert result.exit_code == 0
    assert "--max-pairs" in result.output
    assert "every pair is judged" in " ".join(result.output.split())


def test_group_prints_one_line_per_cluster_largest_first_then_a_summary(backend):
    result = _run([])
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        '{"cluster": 0, "items": ["login fails", "cannot log in"], "size": 2}',
        '{"cluster": 1, "items": ["refund late", "refund delayed"], "size": 2}',
        '{"cluster": 2, "items": ["site down"], "size": 1}',
        '{"unjudged_pairs": 0, "violations": 0}',
    ]
    assert backend.calls == 1


def test_group_reads_a_file_path(backend, tmp_path):
    path = tmp_path / "items.txt"
    path.write_text("\n".join(ITEMS) + "\n")
    result = CliRunner().invoke(cli, ["group", QUESTION, str(path)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout.splitlines()[0]) == {"cluster": 0, "items": ["login fails", "cannot log in"], "size": 2}


def test_group_same_above_raises_the_bar_for_an_edge(backend):
    result = _run(["--same-above", "0.95"])
    assert result.exit_code == 0, result.output
    sizes = [json.loads(line).get("size") for line in result.stdout.splitlines()[:-1]]
    assert sizes == [1, 1, 1, 1, 1]


def test_group_pack_size_splits_the_pair_judgments_across_requests(backend):
    result = _run(["--pack-size", "4"])
    assert result.exit_code == 0, result.output
    assert backend.calls == 3  # 10 pairs, 4 per request


def test_group_json_input_is_judged_as_stable_json_text_and_printed_as_the_original_lines(backend):
    backend.same = {frozenset(('{"id": 1}', '{"id": 2}'))}
    result = _run(["--json"], text='{"id":1}\n{"id": 2}\n{"id":3}\n')
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout.splitlines()[0]) == {"cluster": 0, "items": ['{"id":1}', '{"id": 2}'], "size": 2}


def test_group_malformed_json_is_a_clean_error(backend):
    result = _run(["--json"], text="{not json\n")
    assert result.exit_code == 1
    assert "invalid JSON on line 1" in result.output
    assert "Traceback" not in result.output
    assert backend.calls == 0


def test_group_text_format_separates_clusters_with_blank_lines(backend):
    result = _run(["--format", "text"])
    assert result.exit_code == 0, result.output
    assert result.stdout == (
        "login fails\ncannot log in\n\nrefund late\nrefund delayed\n\nsite down\n\nviolations=0, unjudged_pairs=0\n"
    )


def test_group_tsv_format_puts_a_cluster_on_one_line(backend):
    result = _run(["--format", "tsv"])
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "0\t2\tlogin fails\tcannot log in",
        "1\t2\trefund late\trefund delayed",
        "2\t1\tsite down",
        "0\t0",
    ]


def test_group_dry_run_prints_every_pair_and_makes_no_request(backend, caplog):
    with caplog.at_level("INFO"):
        result = _run(["--dry-run"])
    assert result.exit_code == 0, result.output
    lines = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(lines) == 10
    assert sorted(lines[0]) == ["key", "question"]
    assert lines[0]["question"]["instructions"] == {"a": "cannot log in", "b": "login fails", "question": QUESTION}
    assert "5 item(s), 10 pair(s) to judge" in [r.message for r in caplog.records]
    assert backend.calls == 0


def test_group_refuses_more_pairs_than_max_pairs_and_names_the_count(backend):
    result = _run(["--max-pairs", "9"])
    assert result.exit_code == 1
    assert "5 items make 10 pairs to judge, more than --max-pairs 9" in result.output
    assert backend.calls == 0


def test_group_refusal_applies_to_a_dry_run_too(backend):
    result = _run(["--max-pairs", "9", "--dry-run"])
    assert result.exit_code == 1
    assert "10 pairs" in result.output
    assert result.stdout == ""


def test_group_runs_when_max_pairs_is_raised_to_the_pair_count(backend):
    assert _run(["--max-pairs", "10"]).exit_code == 0


def test_group_default_max_pairs_is_5000_pairs():
    result = CliRunner().invoke(cli, ["group", QUESTION], input="\n".join(f"item {i}" for i in range(101)) + "\n")
    assert result.exit_code == 1
    assert "101 items make 5050 pairs to judge, more than --max-pairs 5000" in result.output


def test_group_failed_pairs_are_unjudged_and_strict_exits_nonzero(backend):
    backend.bad = "site down"
    result = _run(["--strict"])
    assert result.exit_code == 1
    assert json.loads(result.stdout.splitlines()[-1]) == {"unjudged_pairs": 4, "violations": 0}


def test_group_without_strict_exits_zero_when_pairs_are_unjudged(backend):
    backend.bad = "site down"
    result = _run([])
    assert result.exit_code == 0
    assert json.loads(result.stdout.splitlines()[-1]) == {"unjudged_pairs": 4, "violations": 0}


def test_group_logs_a_usage_summary(backend, caplog):
    with caplog.at_level("INFO"):
        result = _run([])
    assert result.exit_code == 0, result.output
    messages = [r.message for r in caplog.records]
    assert any(m.startswith("1 request(s), 10 judgment(s), 10 in / 5 out tokens") for m in messages)


def test_group_single_item_makes_no_request(backend):
    result = _run([], text="only one\n")
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        '{"cluster": 0, "items": ["only one"], "size": 1}',
        '{"unjudged_pairs": 0, "violations": 0}',
    ]
    assert backend.calls == 0


def test_group_usage_error_without_a_question():
    result = CliRunner().invoke(cli, ["group"])
    assert result.exit_code == 2
