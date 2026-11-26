"""The CLI's --resume flag on every command with --journal, and filter's --warmup/--warmup-timeout."""

import json

import pytest
from click.testing import CliRunner

from jephos.backend.base import AskResult, Limits
from jephos.cli.main import cli
from jephos.schema import NoulA

RESUME_HELP = "Reuse answers already in the --journal file instead of asking again."


class ItemBackend:
    """P(yes) 0.9 for an item (or a pair's first item) ending in an even digit, 0.1 otherwise. Every request's size is kept
    in `sizes`, so a test can assert none was sent."""

    def __init__(self):
        self.limits = Limits(max_in_flight=4)
        self.sizes = []

    async def ask(self, state, questions):
        self.sizes.append(len(questions))
        answers = {}
        for name, q in questions.items():
            text = q.instructions.get("item", q.instructions.get("a"))
            answers[name] = NoulA(noul=0.9 if int(text[-1]) % 2 == 0 else 0.1)
        return AskResult(answers=answers, model="m-1", request_id="r", input_tokens=10, output_tokens=0)


def use_backend(monkeypatch, backend):
    monkeypatch.setattr("jephos.cli.main._build_backend", lambda opts: backend)
    return backend


def lines(count):
    return "".join(f"item-{i}\n" for i in range(count))


@pytest.mark.parametrize("command", ["filter", "label", "rank", "group", "search", "minimize"])
def test_every_command_with_a_journal_offers_resume(command):
    result = CliRunner().invoke(cli, [command, "--help"], terminal_width=1000)
    assert result.exit_code == 0
    assert "--journal" in result.output
    assert RESUME_HELP in result.output


@pytest.mark.parametrize(
    "args",
    [
        ["filter", "is it?"],
        ["label", "which?", "--outcome", "a", "--outcome", "b"],
        ["rank", "best?"],
        ["group", "same?"],
        ["minimize", "still failing?"],
    ],
)
def test_resume_without_a_journal_is_a_usage_error(args):
    result = CliRunner().invoke(cli, [*args, "--resume"], input="x\n")
    assert result.exit_code == 2
    assert "--resume needs --journal" in result.output


def test_search_resume_without_a_journal_is_a_usage_error(tmp_path):
    tree = tmp_path / "tree.json"
    tree.write_text(json.dumps({"name": "root", "children": [{"name": "a"}, {"name": "b"}]}))
    result = CliRunner().invoke(cli, ["search", "where?", "--tree", str(tree), "--resume"], input="x\n")
    assert result.exit_code == 2
    assert "--resume needs --journal" in result.output


def test_filter_resumed_from_its_journal_prints_the_same_lines_without_asking(monkeypatch, tmp_path):
    journal = str(tmp_path / "j.jsonl")
    use_backend(monkeypatch, ItemBackend())
    first = CliRunner().invoke(cli, ["filter", "is it?", "--journal", journal], input=lines(3))
    assert first.exit_code == 0, first.output

    resumed = use_backend(monkeypatch, ItemBackend())
    again = CliRunner().invoke(cli, ["filter", "is it?", "--journal", journal, "--resume"], input=lines(3))

    assert again.exit_code == 0, again.output
    assert resumed.sizes == []
    assert sorted((json.loads(line) for line in again.stdout.splitlines()), key=lambda r: r["item"]) == [
        {"item": "item-0", "kept": True, "noul": 0.9},
        {"item": "item-1", "kept": False, "noul": 0.1},
        {"item": "item-2", "kept": True, "noul": 0.9},
    ]


def test_group_resumed_from_its_journal_asks_nothing(monkeypatch, tmp_path):
    journal = str(tmp_path / "j.jsonl")
    use_backend(monkeypatch, ItemBackend())
    first = CliRunner().invoke(cli, ["group", "same?", "--journal", journal], input="item-0\nitem-2\nitem-4\n")
    assert first.exit_code == 0, first.output

    resumed = use_backend(monkeypatch, ItemBackend())
    again = CliRunner().invoke(cli, ["group", "same?", "--journal", journal, "--resume"], input="item-0\nitem-2\nitem-4\n")

    assert again.exit_code == 0, again.output
    assert resumed.sizes == []
    assert again.stdout.splitlines() == [
        '{"cluster": 0, "items": ["item-0", "item-2", "item-4"], "size": 3}',
        '{"unjudged_pairs": 0, "violations": 0}',
    ]


def test_filter_warmup_prints_the_warmup_items_first_in_input_order_then_the_rest_at_the_fitted_pack_size(monkeypatch, caplog):
    backend = use_backend(monkeypatch, ItemBackend())

    with caplog.at_level("INFO"):
        result = CliRunner().invoke(cli, ["filter", "is it?", "--warmup", "20"], input=lines(30))

    assert result.exit_code == 0, result.output
    items = [json.loads(line)["item"] for line in result.stdout.splitlines()]
    assert items[:20] == [
        "item-0",
        "item-1",
        "item-2",
        "item-3",
        "item-4",
        "item-5",
        "item-6",
        "item-7",
        "item-8",
        "item-9",
        "item-10",
        "item-11",
        "item-12",
        "item-13",
        "item-14",
        "item-15",
        "item-16",
        "item-17",
        "item-18",
        "item-19",
    ]
    assert sorted(items[20:]) == [
        "item-20",
        "item-21",
        "item-22",
        "item-23",
        "item-24",
        "item-25",
        "item-26",
        "item-27",
        "item-28",
        "item-29",
    ]
    assert backend.sizes[-1] == 10  # the 10 later items share one request under the fitted pack size of 20
    assert "warm-up fit on 20 item(s): pack size 20 (decision credit kept 1.000, lower bound 1.000)" in caplog.text


def test_filter_grep_with_warmup_logs_nothing(monkeypatch, caplog):
    use_backend(monkeypatch, ItemBackend())

    with caplog.at_level("INFO"):
        result = CliRunner().invoke(cli, ["filter", "is it?", "--grep", "--warmup", "20"], input=lines(25))

    assert result.exit_code == 0, result.output
    assert sorted(result.stdout.splitlines()) == sorted(
        ["item-0", "item-2", "item-4", "item-6", "item-8", "item-10", "item-12", "item-14", "item-16", "item-18"]
        + ["item-20", "item-22", "item-24"]
    )
    assert [r for r in caplog.records if r.levelname == "INFO"] == []


def test_filter_warmup_malformed_json_is_a_clean_error(monkeypatch):
    use_backend(monkeypatch, ItemBackend())

    result = CliRunner().invoke(cli, ["filter", "is it?", "--json", "--warmup", "20"], input='"item-0"\n{not json\n')

    assert result.exit_code == 1
    assert "Traceback" not in result.output
    assert "Error:" in result.output


def test_filter_warmup_below_twenty_is_a_usage_error():
    result = CliRunner().invoke(cli, ["filter", "is it?", "--warmup", "5"], input=lines(3))
    assert result.exit_code == 2
    assert "--warmup" in result.output


def test_filter_warmup_timeout_without_warmup_is_a_usage_error():
    result = CliRunner().invoke(cli, ["filter", "is it?", "--warmup-timeout", "1"], input=lines(3))
    assert result.exit_code == 2
    assert "--warmup-timeout applies only with --warmup" in result.output


def test_filter_warmup_on_too_short_an_input_streams_at_the_given_pack_size(monkeypatch, caplog):
    backend = use_backend(monkeypatch, ItemBackend())

    with caplog.at_level("WARNING"):
        result = CliRunner().invoke(cli, ["filter", "is it?", "--warmup", "20", "--pack-size", "2"], input=lines(5))

    assert result.exit_code == 0, result.output
    assert len(result.stdout.splitlines()) == 5
    assert max(backend.sizes) == 2
    assert "5 of 20 warm-up item(s) arrived, fewer than the 20 a fit needs; streaming on defaults" in caplog.text


def test_label_has_no_warmup_flag_since_it_takes_no_shortlist_from_the_command_line():
    result = CliRunner().invoke(cli, ["label", "--help"])
    assert result.exit_code == 0
    assert "--warmup" not in result.output
