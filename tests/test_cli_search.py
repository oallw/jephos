import json

import pytest
from click.testing import CliRunner

from jephos.backend.base import AskResult, Limits
from jephos.cli.main import cli
from jephos.schema import ChoiceA

QUESTION = "where does this issue belong?"
TREE = {
    "name": "root",
    "children": [
        {
            "name": "billing",
            "description": "payments and invoices",
            "children": [{"name": "refunds", "description": "money back"}, {"name": "invoices"}],
        },
        {"name": "tech", "children": [{"name": "outage"}]},
    ],
}
# item -> probability each option name gets, wherever it appears in the tree
PROBABILITIES = {
    "refund my order": {"billing": 0.9, "tech": 0.1, "refunds": 0.8, "invoices": 0.2, "outage": 1.0},
    "site is down": {"billing": 0.1, "tech": 0.9, "refunds": 0.5, "invoices": 0.5, "outage": 1.0},
    '{"id": 7}': {"billing": 0.1, "tech": 0.9, "refunds": 0.5, "invoices": 0.5, "outage": 1.0},
    "ambiguous": {"billing": 0.6, "tech": 0.4, "refunds": 0.4, "invoices": 0.6, "outage": 1.0},
}


class TreeBackend:
    """Answers each Choice from `PROBABILITIES[item]`, keyed by the option's name (the text before ":"); an item not in the
    table raises, so split-on-failure isolates it."""

    def __init__(self):
        self.limits = Limits(max_in_flight=4)
        self.calls = 0
        self.received = []

    async def ask(self, state, questions):
        self.calls += 1
        self.received.append(questions)
        answers = {}
        for name, q in questions.items():
            table = PROBABILITIES.get(q.instructions["item"])
            if table is None:
                raise RuntimeError("simulated failure")
            probabilities = {option: table[text.split(":")[0]] for option, text in q.criteria.items()}
            best = max(probabilities, key=lambda option: probabilities[option])
            answers[name] = ChoiceA(choice=best, confidence=probabilities[best], probabilities=probabilities)
        return AskResult(answers=answers, model="tree-model", request_id=f"req-{self.calls}", input_tokens=10, output_tokens=5)


@pytest.fixture
def backend(monkeypatch):
    fake = TreeBackend()
    monkeypatch.setattr("jephos.cli.main._build_backend", lambda opts: fake)
    return fake


@pytest.fixture
def tree_path(tmp_path):
    path = tmp_path / "tree.json"
    path.write_text(json.dumps(TREE))
    return path


def _run(tree_path, args=(), text="refund my order\nsite is down\n"):
    return CliRunner().invoke(cli, ["search", "--tree", str(tree_path), QUESTION, *args], input=text)


def test_search_is_listed_in_the_top_level_help():
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "search" in result.output


def test_search_prints_one_line_per_item_in_input_order(backend, tree_path):
    result = _run(tree_path)
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        '{"confidences": [0.9, 0.8], "item": "refund my order", "leaf": "billing/refunds", "path": ["billing", "refunds"]}',
        '{"confidences": [0.9, 1.0], "item": "site is down", "leaf": "tech/outage", "path": ["tech", "outage"]}',
    ]


def test_search_descends_one_round_per_level_with_option_descriptions(backend, tree_path):
    result = _run(tree_path, ["--dry-run"])
    assert result.exit_code == 0, result.output
    lines = [json.loads(line) for line in result.stdout.splitlines()]
    assert [line["question"]["criteria"] for line in lines] == [
        {"c0": "billing: payments and invoices", "c1": "tech"},
        {"c0": "billing: payments and invoices", "c1": "tech"},
    ]
    assert [line["question"]["instructions"] for line in lines] == [
        {"item": "refund my order", "question": QUESTION},
        {"item": "site is down", "question": QUESTION},
    ]
    assert backend.calls == 0


def test_search_packs_every_levels_questions_into_one_request(backend, tree_path):
    result = _run(tree_path)
    assert result.exit_code == 0, result.output
    assert backend.calls == 2  # two levels, both items' questions packed in each
    assert [len(q) for q in backend.received] == [2, 2]


def test_search_beam_keeps_the_runner_up_path_alive(backend, tree_path):
    narrow = _run(tree_path, [], text="ambiguous\n")
    wide = _run(tree_path, ["--beam", "2"], text="ambiguous\n")
    assert json.loads(narrow.stdout) == {
        "confidences": [0.6, 0.6],
        "item": "ambiguous",
        "leaf": "billing/invoices",
        "path": ["billing", "invoices"],
    }
    assert json.loads(wide.stdout) == {
        "confidences": [0.4, 1.0],
        "item": "ambiguous",
        "leaf": "tech/outage",
        "path": ["tech", "outage"],
    }


def test_search_beam_below_one_is_a_clean_error(backend, tree_path):
    result = _run(tree_path, ["--beam", "0"])
    assert result.exit_code == 1
    assert "beam must be at least 1" in result.output
    assert "Traceback" not in result.output


def test_search_reads_a_file_path(backend, tree_path, tmp_path):
    items = tmp_path / "items.txt"
    items.write_text("site is down\n")
    result = CliRunner().invoke(cli, ["search", "--tree", str(tree_path), QUESTION, str(items)])
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout)["leaf"] == "tech/outage"


def test_search_failed_item_has_a_null_leaf_and_strict_exits_nonzero(backend, tree_path):
    text = "refund my order\nunknown thing\n"
    lenient = _run(tree_path, [], text=text)
    strict = _run(tree_path, ["--strict"], text=text)
    assert lenient.exit_code == 0
    assert strict.exit_code == 1
    assert lenient.stdout.splitlines() == [
        '{"confidences": [0.9, 0.8], "item": "refund my order", "leaf": "billing/refunds", "path": ["billing", "refunds"]}',
        '{"confidences": null, "item": "unknown thing", "leaf": null, "path": null}',
    ]


def test_search_text_format(backend, tree_path):
    result = _run(tree_path, ["--format", "text"])
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == [
        "refund my order  (leaf=billing/refunds, path=['billing', 'refunds'], confidences=[0.9, 0.8])",
        "site is down  (leaf=tech/outage, path=['tech', 'outage'], confidences=[0.9, 1.0])",
    ]


def test_search_tsv_format(backend, tree_path):
    result = _run(tree_path, ["--format", "tsv"], text="site is down\n")
    assert result.stdout.splitlines() == ["site is down\ttech/outage\t['tech', 'outage']\t[0.9, 1.0]"]


def test_search_json_input_is_shown_as_stable_json_text(backend, tree_path):
    result = _run(tree_path, ["--json"], text='{"id":7}\n')
    assert result.exit_code == 0, result.output
    assert json.loads(result.stdout) == {
        "confidences": [0.9, 1.0],
        "item": '{"id":7}',
        "leaf": "tech/outage",
        "path": ["tech", "outage"],
    }


def test_search_logs_a_usage_summary(backend, tree_path, caplog):
    with caplog.at_level("INFO"):
        result = _run(tree_path)
    assert result.exit_code == 0, result.output
    assert any(r.message.startswith("2 request(s), 4 judgment(s), 20 in / 10 out tokens") for r in caplog.records)


def test_search_requires_a_tree():
    result = CliRunner().invoke(cli, ["search", QUESTION], input="a\n")
    assert result.exit_code == 2
    assert "--tree" in result.output


def test_search_missing_tree_file_is_a_usage_error(tmp_path):
    result = CliRunner().invoke(cli, ["search", "--tree", str(tmp_path / "nope.json"), QUESTION], input="a\n")
    assert result.exit_code == 2


def _bad_tree(tmp_path, content):
    path = tmp_path / "bad.json"
    path.write_text(content if isinstance(content, str) else json.dumps(content))
    return path


@pytest.mark.parametrize(
    ("content", "message"),
    [
        ("{not json", "invalid JSON"),
        ([], "the root must be a JSON object, not list"),
        ({"name": "root"}, "the tree has no children"),
        ({"name": "root", "children": []}, "the tree has no children"),
        ({"name": "root", "children": "billing"}, '"children" must be a list'),
        ({"children": [{"description": "x"}]}, 'child 0 of the root needs a non-empty string "name"'),
        ({"children": ["billing"]}, "child 0 of the root must be a JSON object, not str"),
        ({"children": [{"name": "a", "description": 3}]}, '"description" must be a string'),
        ({"children": [{"name": "a"}, {"name": "a"}]}, "duplicate sibling name 'a'"),
        (
            {"children": [{"name": "a", "children": [{"name": "b"}, {"name": ""}]}]},
            "child 1 of 'a' needs a non-empty string \"name\"",
        ),
    ],
)
def test_search_invalid_tree_is_a_clean_error(backend, tmp_path, content, message):
    result = _run(_bad_tree(tmp_path, content))
    assert result.exit_code == 1
    assert message in result.output
    assert "Traceback" not in result.output
    assert backend.calls == 0


def test_search_tree_with_too_many_children_for_one_choice_is_a_clean_error(backend, tmp_path):
    wide = {"children": [{"name": f"n{i}"} for i in range(300)]}
    result = _run(_bad_tree(tmp_path, wide), ["--dry-run"])
    assert result.exit_code == 1
    assert "has 300 children" in result.output
