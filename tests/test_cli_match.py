import json

import pytest
from click.testing import CliRunner

from jephos.backend.base import AskResult, Limits
from jephos.cli.main import cli
from jephos.schema import NoulA

QUESTION = "do these two describe the same problem?"
LEFT = ["login fails", "refund late", "site down"]
RIGHT = ["cannot log in", "printer jam", "refund delayed"]
SAME = {("login fails", "cannot log in"): 0.9, ("refund late", "refund delayed"): 0.8}


class PairBackend:
    """P(match) comes from `table` by (left, right), 0.1 for any other pair; a request containing `bad` raises."""

    def __init__(self, table, bad=None):
        self.table = table
        self.bad = bad
        self.limits = Limits(max_in_flight=4)
        self.calls = 0
        self.received = []

    async def ask(self, state, questions):
        self.calls += 1
        self.received.append(questions)
        answers = {}
        for name, q in questions.items():
            left, right = q.instructions["left"], q.instructions["right"]
            if self.bad in (left, right):
                raise RuntimeError("simulated failure")
            answers[name] = NoulA(noul=self.table.get((left, right), 0.1))
        return AskResult(answers=answers, model="pair-model", request_id=f"req-{self.calls}", input_tokens=10, output_tokens=5)


@pytest.fixture
def backend(monkeypatch):
    fake = PairBackend(dict(SAME))
    monkeypatch.setattr("jephos.cli.main._build_backend", lambda opts: fake)
    return fake


@pytest.fixture
def files(tmp_path):
    def write(left=LEFT, right=RIGHT):
        left_path, right_path = tmp_path / "left.txt", tmp_path / "right.txt"
        left_path.write_text("\n".join(left) + "\n")
        right_path.write_text("\n".join(right) + "\n")
        return str(left_path), str(right_path)

    return write


def _run(paths, args=()):
    return CliRunner().invoke(cli, ["match", QUESTION, *paths, *args])


def test_match_is_listed_in_the_top_level_help():
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "match" in result.output


def test_match_help_says_every_pair_is_judged_and_blocking_is_python_only():
    result = CliRunner().invoke(cli, ["match", "--help"])
    assert result.exit_code == 0
    text = " ".join(result.output.split())
    assert "QUESTION LEFT_PATH RIGHT_PATH" in text
    assert "every left x right pair is judged" in text
    assert "available only from Python" in text
    assert "stdin is not read" in text


def test_match_prints_one_line_per_left_item_in_order_then_a_summary(backend, files):
    result = _run(files())
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        '{"left": "login fails", "p_match": 0.9, "right": "cannot log in"}',
        '{"left": "refund late", "p_match": 0.8, "right": "refund delayed"}',
        '{"left": "site down", "p_match": null, "right": null}',
        '{"unjudged_pairs": 0, "unmatched_right": ["printer jam"]}',
    ]
    assert backend.calls == 1


def test_match_sends_the_left_and_right_items_in_their_roles(backend, files):
    result = _run(files(left=["site down"], right=["printer jam"]))
    assert result.exit_code == 0, result.output
    [questions] = backend.received
    [q] = questions.values()
    assert q.instructions == {"question": QUESTION, "left": "site down", "right": "printer jam"}


def test_match_above_raises_the_bar_for_a_pair(backend, files):
    result = _run(files(), ["--match-above", "0.85"])
    assert result.exit_code == 0, result.output
    assert [json.loads(line)["right"] for line in result.stdout.splitlines()[:-1]] == ["cannot log in", None, None]
    assert json.loads(result.stdout.splitlines()[-1]) == {
        "unjudged_pairs": 0,
        "unmatched_right": ["printer jam", "refund delayed"],
    }


def test_match_many_to_one_lets_left_items_share_a_right_item(backend, files):
    backend.table[("site down", "cannot log in")] = 0.9
    one_to_one = _run(files())
    many_to_one = _run(files(), ["--many-to-one"])
    assert one_to_one.exit_code == 0, one_to_one.output
    assert many_to_one.exit_code == 0, many_to_one.output
    assert [json.loads(line)["right"] for line in one_to_one.stdout.splitlines()[:-1]] == [
        "cannot log in",
        "refund delayed",
        None,
    ]
    assert [json.loads(line)["right"] for line in many_to_one.stdout.splitlines()[:-1]] == [
        "cannot log in",
        "refund delayed",
        "cannot log in",
    ]


def test_match_greedy_assignment_can_strand_a_left_item_that_optimal_pairs(backend, files):
    backend.table = {("a0", "b0"): 0.9, ("a0", "b1"): 0.8, ("a1", "b0"): 0.85}
    paths = files(left=["a0", "a1"], right=["b0", "b1"])
    optimal = _run(paths)
    greedy = _run(paths, ["--assignment", "greedy"])
    assert optimal.stdout.splitlines()[:2] == [
        '{"left": "a0", "p_match": 0.8, "right": "b1"}',
        '{"left": "a1", "p_match": 0.85, "right": "b0"}',
    ]
    assert greedy.stdout.splitlines() == [
        '{"left": "a0", "p_match": 0.9, "right": "b0"}',
        '{"left": "a1", "p_match": null, "right": null}',
        '{"unjudged_pairs": 0, "unmatched_right": ["b1"]}',
    ]


def test_match_pack_size_splits_the_pair_judgments_across_requests(backend, files):
    result = _run(files(), ["--pack-size", "4"])
    assert result.exit_code == 0, result.output
    assert backend.calls == 3  # 9 pairs, 4 per request


def test_match_json_input_is_judged_as_stable_json_text_and_printed_as_the_original_lines(backend, tmp_path):
    backend.table = {('{"id": 1}', '{"sku": 1}'): 0.9}
    left_path, right_path = tmp_path / "left.ndjson", tmp_path / "right.ndjson"
    left_path.write_text('{"id":1}\n{"id": 2}\n')
    right_path.write_text('{"sku":1}\n')
    result = _run([str(left_path), str(right_path)], ["--json"])
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        '{"left": "{\\"id\\":1}", "p_match": 0.9, "right": "{\\"sku\\":1}"}',
        '{"left": "{\\"id\\": 2}", "p_match": null, "right": null}',
        '{"unjudged_pairs": 0, "unmatched_right": []}',
    ]


def test_match_malformed_json_is_a_clean_error(backend, files):
    paths = files(right=["{not json"])
    result = _run(paths, ["--json"])
    assert result.exit_code == 1
    assert "invalid JSON on line 1" in result.output
    assert "Traceback" not in result.output
    assert backend.calls == 0


def test_match_text_format(backend, files):
    result = _run(files(), ["--format", "text"])
    assert result.exit_code == 0, result.output
    assert result.stdout == (
        "login fails  ->  cannot log in  (p_match=0.9)\n"
        "refund late  ->  refund delayed  (p_match=0.8)\n"
        "site down  ->  (no match)\n"
        'unjudged_pairs=0, unmatched_right=["printer jam"]\n'
    )


def test_match_tsv_format(backend, files):
    result = _run(files(), ["--format", "tsv"])
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "login fails\tcannot log in\t0.9",
        "refund late\trefund delayed\t0.8",
        "site down\t\t",
        "0\tprinter jam",
    ]


def test_match_dry_run_prints_every_pair_and_makes_no_request(backend, files, caplog):
    with caplog.at_level("INFO"):
        result = _run(files(), ["--dry-run"])
    assert result.exit_code == 0, result.output
    lines = [json.loads(line) for line in result.stdout.splitlines()]
    assert len(lines) == 9
    assert sorted(lines[0]) == ["key", "question"]
    assert lines[0]["question"]["instructions"] == {"left": "login fails", "question": QUESTION, "right": "cannot log in"}
    assert "3 left and 3 right item(s), 9 pair(s) to judge" in [r.message for r in caplog.records]
    assert backend.calls == 0


def test_match_refuses_more_pairs_than_max_pairs_and_names_the_count(backend, files):
    result = _run(files(), ["--max-pairs", "8"])
    assert result.exit_code == 1
    assert "3 left and 3 right items make 9 pairs to judge, more than --max-pairs 8" in result.output
    assert backend.calls == 0


def test_match_refusal_applies_to_a_dry_run_too(backend, files):
    result = _run(files(), ["--max-pairs", "8", "--dry-run"])
    assert result.exit_code == 1
    assert "9 pairs" in result.output
    assert result.stdout == ""


def test_match_runs_when_max_pairs_is_raised_to_the_pair_count(backend, files):
    assert _run(files(), ["--max-pairs", "9"]).exit_code == 0


def test_match_default_max_pairs_is_5000_pairs(files):
    paths = files(left=[f"left {i}" for i in range(71)], right=[f"right {i}" for i in range(71)])
    result = _run(paths)
    assert result.exit_code == 1
    assert "71 left and 71 right items make 5041 pairs to judge, more than --max-pairs 5000" in result.output


def test_match_a_left_item_whose_pairs_all_failed_makes_strict_exit_nonzero(backend, files):
    backend.bad = "site down"
    result = _run(files(), ["--strict"])
    assert result.exit_code == 1
    assert result.stdout.splitlines()[2] == '{"left": "site down", "p_match": null, "right": null}'
    assert json.loads(result.stdout.splitlines()[-1]) == {"unjudged_pairs": 3, "unmatched_right": ["printer jam"]}


def test_match_without_strict_exits_zero_when_a_left_item_failed(backend, files, caplog):
    backend.bad = "site down"
    with caplog.at_level("WARNING"):
        result = _run(files())
    assert result.exit_code == 0
    assert "1 of 3 left item(s) had every pair judgment fail (use --strict to exit nonzero)" in [
        r.message for r in caplog.records
    ]


def test_match_strict_passes_when_only_some_of_a_left_items_pairs_failed(backend, files):
    backend.bad = "printer jam"
    result = _run(files(), ["--strict"])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout.splitlines()[-1]) == {"unjudged_pairs": 3, "unmatched_right": ["printer jam"]}


def test_match_logs_a_usage_summary(backend, files, caplog):
    with caplog.at_level("INFO"):
        result = _run(files())
    assert result.exit_code == 0, result.output
    messages = [r.message for r in caplog.records]
    assert any(m.startswith("1 request(s), 9 judgment(s), 10 in / 5 out tokens") for m in messages)


def test_match_does_not_read_stdin_for_either_side(backend, files):
    left_path, right_path = files()
    for paths in (["-", right_path], [left_path, "-"]):
        result = CliRunner().invoke(cli, ["match", QUESTION, *paths], input="login fails\n")
        assert result.exit_code == 2
    assert backend.calls == 0


def test_match_usage_error_without_both_paths(files):
    left_path, _ = files()
    assert CliRunner().invoke(cli, ["match", QUESTION, left_path]).exit_code == 2
    assert CliRunner().invoke(cli, ["match"]).exit_code == 2
