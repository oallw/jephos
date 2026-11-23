"""Each example replays offline from its committed fixture and prints what its docstring's "Expected output" shows (the
docstring's wall time comes from a live run, so only that number differs)."""

import importlib
import re

import pytest

EXAMPLES = ["feature_flag_score", "feature_flag_choice", "dependency_fixes"]


def _expected(docstring: str) -> str:
    block = docstring.split("Expected output:\n", 1)[1]
    return "\n".join(line[4:] if line.startswith("    ") else line for line in block.rstrip("\n").split("\n"))


@pytest.mark.parametrize("name", EXAMPLES)
def test_example_replays_offline_and_matches_its_documented_output(name, monkeypatch, capsys):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    module = importlib.import_module(f"examples.{name}")

    module.main()

    printed = capsys.readouterr().out.rstrip("\n")
    wall_time = r"\d+\.\d\ds"
    assert re.sub(wall_time, "T", printed, count=1) == re.sub(wall_time, "T", _expected(module.__doc__), count=1)
