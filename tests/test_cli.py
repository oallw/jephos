import json

import click
import pytest
from click.testing import CliRunner

from jephos.cli.main import cli


def _write_probe(tmp_path, content):
    path = tmp_path / "probe.json"
    path.write_text(json.dumps(content))
    return path


def _noul_probe_file(tmp_path):
    return _write_probe(
        tmp_path,
        {
            "name": "is_safe",
            "version": 1,
            "type": "noul",
            "instructions": "Is this safe?",
        },
    )


def _noul_fixture(tmp_path, probe, items_with_noul):
    from jephos.schema import NoulA, answer_to_wire, digest

    fixture_path = tmp_path / "fixture.jsonl"
    with open(fixture_path, "w") as f:
        for i, (item, noul_value) in enumerate(items_with_noul):
            item_question = probe.question.__class__(
                instructions={"question": probe.question.instructions, "item": item}, criteria=None
            )
            f.write(
                json.dumps(
                    {
                        "question_digest": digest(item_question),
                        "model": "jev-test",
                        "request_id": f"req-{i}",
                        "answer": answer_to_wire(NoulA(noul=noul_value)),
                        "input_tokens": 5,
                        "output_tokens": 1,
                    }
                )
                + "\n"
            )
    return fixture_path


def test_cli_help():
    result = CliRunner().invoke(cli, ["--help"])
    assert result.exit_code == 0
    assert "filter" in result.output
    assert "label" in result.output
    assert "rank" in result.output


def test_cli_version():
    result = CliRunner().invoke(cli, ["--version"])
    assert result.exit_code == 0


def test_cli_help_alias_dash_h():
    result = CliRunner().invoke(cli, ["-h"])
    assert result.exit_code == 0
    assert "filter" in result.output


def test_filter_help_alias_dash_h():
    result = CliRunner().invoke(cli, ["filter", "-h"])
    assert result.exit_code == 0


def test_label_help_alias_dash_h():
    result = CliRunner().invoke(cli, ["label", "-h"])
    assert result.exit_code == 0


def test_filter_help_does_not_document_replay_backend():
    # --backend replay is a testing-only escape hatch, not a user-facing
    # feature -- it stays fully functional (see test_filter_replay_backend_end_to_end)
    # but shouldn't show up as an advertised choice.
    result = CliRunner().invoke(cli, ["filter", "--help"])
    assert "replay" not in result.output
    assert "--replay-fixture" not in result.output


def test_filter_backend_replay_still_works_even_though_hidden(tmp_path):
    from jephos.probe_io import Probe
    from jephos.schema import NoulA, answer_to_wire, digest, noul

    probe_path = _noul_probe_file(tmp_path)
    probe = Probe(name="is_safe", version=1, question=noul("Is this safe?"))
    item_question = probe.question.__class__(
        instructions={"question": probe.question.instructions, "item": "fix one"}, criteria=None
    )
    fixture_path = tmp_path / "fixture.jsonl"
    with open(fixture_path, "w") as f:
        f.write(
            json.dumps(
                {
                    "question_digest": digest(item_question),
                    "model": "jev-test",
                    "request_id": "req-1",
                    "answer": answer_to_wire(NoulA(noul=0.9)),
                    "input_tokens": 5,
                    "output_tokens": 1,
                }
            )
            + "\n"
        )

    result = CliRunner().invoke(
        cli,
        ["filter", "--probe", str(probe_path), "--backend", "replay", "--replay-fixture", str(fixture_path)],
        input="fix one\n",
    )
    assert result.exit_code == 0, result.output


def test_filter_help_omits_caching_language():
    result = CliRunner().invoke(cli, ["filter", "--help"])
    assert "in-memory" not in result.output.lower()
    assert "cache" not in result.output.lower()
    assert "between separate invocations" not in result.output.lower()


def test_filter_help_reads_like_grep():
    result = CliRunner().invoke(cli, ["filter", "--help"])
    assert "grep" in result.output.lower()


def test_filter_help_lists_threshold_before_generic_options():
    result = CliRunner().invoke(cli, ["filter", "--help"])
    assert result.output.index("--threshold") < result.output.index("--max-in-flight")


def test_label_help_lists_outcome_before_generic_options():
    result = CliRunner().invoke(cli, ["label", "--help"])
    assert result.output.index("--outcome") < result.output.index("--max-in-flight")


def test_filter_json_flag_parses_structured_items(tmp_path):
    probe_path = _noul_probe_file(tmp_path)
    result = CliRunner().invoke(cli, ["filter", "--probe", str(probe_path), "--json", "--dry-run"], input='"fix one"\n')
    assert result.exit_code == 0, result.output


def test_filter_old_ndjson_flag_name_no_longer_exists(tmp_path):
    probe_path = _noul_probe_file(tmp_path)
    result = CliRunner().invoke(cli, ["filter", "--probe", str(probe_path), "--ndjson", "--dry-run"], input='"fix one"\n')
    assert result.exit_code == 2


def test_filter_dry_run_prints_compiled_asks_without_a_backend(tmp_path):
    probe_path = _noul_probe_file(tmp_path)
    result = CliRunner().invoke(cli, ["filter", "--probe", str(probe_path), "--dry-run"], input="fix one\nfix two\n")
    assert result.exit_code == 0
    lines = [json.loads(line) for line in result.stdout.strip().splitlines()]
    assert len(lines) == 2
    assert all("question" in line for line in lines)


def test_filter_replay_backend_end_to_end(tmp_path):
    from jephos.probe_io import Probe
    from jephos.schema import NoulA, answer_to_wire, digest, noul

    probe = Probe(name="is_safe", version=1, question=noul("Is this safe?"))
    probe_path = _write_probe(
        tmp_path,
        {
            "name": "is_safe",
            "version": 1,
            "type": "noul",
            "instructions": "Is this safe?",
        },
    )

    item_question = probe.question.__class__(
        instructions={"question": probe.question.instructions, "item": "fix one"}, criteria=None
    )
    fixture_path = tmp_path / "fixture.jsonl"
    with open(fixture_path, "w") as f:
        f.write(
            json.dumps(
                {
                    "question_digest": digest(item_question),
                    "model": "jev-test",
                    "request_id": "req-1",
                    "answer": answer_to_wire(NoulA(noul=0.9)),
                    "input_tokens": 5,
                    "output_tokens": 1,
                }
            )
            + "\n"
        )

    result = CliRunner().invoke(
        cli,
        ["filter", "--probe", str(probe_path), "--backend", "replay", "--replay-fixture", str(fixture_path)],
        input="fix one\n",
    )
    assert result.exit_code == 0, result.output
    (line,) = [json.loads(line_text) for line_text in result.stdout.strip().splitlines()]
    assert line["kept"] is True
    assert line["noul"] == 0.9


def test_filter_grep_outputs_only_the_kept_items_raw_text(tmp_path):
    from jephos.probe_io import Probe
    from jephos.schema import noul

    probe = Probe(name="is_safe", version=1, question=noul("Is this safe?"))
    probe_path = _noul_probe_file(tmp_path)
    fixture_path = _noul_fixture(tmp_path, probe, [("fix one", 0.9), ("fix two", 0.1)])

    result = CliRunner().invoke(
        cli,
        ["filter", "--probe", str(probe_path), "--backend", "replay", "--replay-fixture", str(fixture_path), "--grep"],
        input="fix one\nfix two\n",
    )
    assert result.exit_code == 0, result.output
    assert result.stdout.splitlines() == ["fix one"]  # only the kept item, no JSON, no discarded item


def test_filter_grep_ignores_format(tmp_path):
    # --grep is its own raw-text output mode; --format (ndjson/text/tsv)
    # only applies to the JSON-shaped default output, not this one.
    from jephos.probe_io import Probe
    from jephos.schema import noul

    probe = Probe(name="is_safe", version=1, question=noul("Is this safe?"))
    probe_path = _noul_probe_file(tmp_path)
    fixture_path = _noul_fixture(tmp_path, probe, [("fix one", 0.9)])

    result = CliRunner().invoke(
        cli,
        [
            "filter",
            "--probe",
            str(probe_path),
            "--backend",
            "replay",
            "--replay-fixture",
            str(fixture_path),
            "--grep",
            "--format",
            "tsv",
        ],
        input="fix one\n",
    )
    assert result.exit_code == 0, result.output
    assert result.stdout.strip() == "fix one"


def test_filter_logs_a_run_summary_by_default(tmp_path, caplog):
    from jephos.probe_io import Probe
    from jephos.schema import noul

    probe = Probe(name="is_safe", version=1, question=noul("Is this safe?"))
    probe_path = _noul_probe_file(tmp_path)
    fixture_path = _noul_fixture(tmp_path, probe, [("fix one", 0.9)])

    with caplog.at_level("INFO"):
        result = CliRunner().invoke(
            cli,
            ["filter", "--probe", str(probe_path), "--backend", "replay", "--replay-fixture", str(fixture_path)],
            input="fix one\n",
        )
    assert result.exit_code == 0, result.output
    messages = [r.message for r in caplog.records]
    assert any("1 request" in m and "1 judgment" in m for m in messages)


def test_filter_grep_does_not_log_a_run_summary(tmp_path, caplog):
    # Grep mode is meant to behave like grep: only matched lines, nothing
    # else -- no summary noise even on stderr.
    from jephos.probe_io import Probe
    from jephos.schema import noul

    probe = Probe(name="is_safe", version=1, question=noul("Is this safe?"))
    probe_path = _noul_probe_file(tmp_path)
    fixture_path = _noul_fixture(tmp_path, probe, [("fix one", 0.9)])

    with caplog.at_level("INFO"):
        result = CliRunner().invoke(
            cli,
            [
                "filter",
                "--probe",
                str(probe_path),
                "--backend",
                "replay",
                "--replay-fixture",
                str(fixture_path),
                "--grep",
            ],
            input="fix one\n",
        )
    assert result.exit_code == 0, result.output
    messages = [r.message for r in caplog.records]
    assert not any("request" in m for m in messages)


def test_label_logs_a_run_summary_by_default(tmp_path, caplog):
    from jephos.probe_io import Probe
    from jephos.schema import ScoreA, answer_to_wire, digest, score

    probe = Probe(name="era", version=1, question=score("How old?", ["young", "old"]))
    probe_path = _write_probe(
        tmp_path,
        {
            "name": "era",
            "version": 1,
            "type": "score",
            "instructions": "How old?",
            "criteria": ["young", "old"],
            "outcomes": ["is_young", "is_old"],
        },
    )
    item_question = probe.question.__class__(
        instructions={"question": probe.question.instructions, "item": "Al"}, criteria=["young", "old"]
    )
    fixture_path = tmp_path / "fixture.jsonl"
    with open(fixture_path, "w") as f:
        f.write(
            json.dumps(
                {
                    "question_digest": digest(item_question),
                    "model": "jev-test",
                    "request_id": "req-1",
                    "answer": answer_to_wire(ScoreA(score=0.0, confidence=0.9, probabilities={0: 0.9, 1: 0.1})),
                    "input_tokens": 5,
                    "output_tokens": 1,
                }
            )
            + "\n"
        )

    with caplog.at_level("INFO"):
        result = CliRunner().invoke(
            cli,
            ["label", "--probe", str(probe_path), "--backend", "replay", "--replay-fixture", str(fixture_path)],
            input="Al\n",
        )
    assert result.exit_code == 0, result.output
    messages = [r.message for r in caplog.records]
    assert any("1 request" in m and "1 judgment" in m for m in messages)


def test_filter_usage_error_when_neither_question_nor_probe_given():
    result = CliRunner().invoke(cli, ["filter"], input="x\n")
    assert result.exit_code == 2


def test_filter_strict_flag_exits_nonzero_when_a_judgment_is_missing_from_the_fixture(tmp_path):
    # An empty fixture means every judgment fails (ReplayBackend has no
    # matching entry) — split-on-failure isolates it, the stream reports it as failed and the CLI drops
    # it silently, and --strict is what should surface that as a nonzero
    # exit instead of a quiet, shorter-than-input output.
    probe_path = _noul_probe_file(tmp_path)
    empty_fixture = tmp_path / "empty.jsonl"
    empty_fixture.write_text("")

    result = CliRunner().invoke(
        cli,
        ["filter", "--probe", str(probe_path), "--backend", "replay", "--replay-fixture", str(empty_fixture), "--strict"],
        input="fix one\n",
    )
    assert result.exit_code == 1
    assert result.stdout.strip() == ""  # nothing kept or discarded — the one judgment failed


def test_filter_without_strict_exits_zero_even_when_a_judgment_fails(tmp_path):
    probe_path = _noul_probe_file(tmp_path)
    empty_fixture = tmp_path / "empty.jsonl"
    empty_fixture.write_text("")

    result = CliRunner().invoke(
        cli,
        ["filter", "--probe", str(probe_path), "--backend", "replay", "--replay-fixture", str(empty_fixture)],
        input="fix one\n",
    )
    assert result.exit_code == 0


def test_filter_reports_failure_count_when_judgments_fail(tmp_path, caplog):
    # An empty fixture means every judgment fails. Previously this produced
    # empty stdout and exit 0 -- nothing told the user their requests were
    # failing. Now a failure count is logged at WARNING, the CLI's default
    # level. Checked via caplog, not result.stderr: logging.basicConfig()
    # is a no-op once a handler is already attached to the root logger,
    # which pytest's own logging plugin does before this runs, so nothing
    # reaches CliRunner's captured stderr stream in-process (a real
    # `jephos` invocation is its own process with no such pre-existing
    # handler, and does see this on its real stderr -- verified separately
    # in test_cli_subprocess.py's style of real-process test).
    probe_path = _noul_probe_file(tmp_path)
    empty_fixture = tmp_path / "empty.jsonl"
    empty_fixture.write_text("")

    with caplog.at_level("WARNING"):
        result = CliRunner().invoke(
            cli,
            ["filter", "--probe", str(probe_path), "--backend", "replay", "--replay-fixture", str(empty_fixture)],
            input="fix one\nfix two\nfix three\n",
        )
    assert result.exit_code == 0  # no --strict, so still exit 0
    messages = [r.message for r in caplog.records]
    assert any("3 of 3 item(s) failed" in m and "--strict" in m for m in messages)


def test_label_replay_backend_reports_outcome(tmp_path):
    from jephos.probe_io import Probe
    from jephos.schema import ScoreA, answer_to_wire, digest, score

    probe = Probe(name="era", version=1, question=score("How old?", ["young", "old"]))
    probe_path = _write_probe(
        tmp_path,
        {
            "name": "era",
            "version": 1,
            "type": "score",
            "instructions": "How old?",
            "criteria": ["young", "old"],
            "outcomes": ["is_young", "is_old"],
        },
    )

    item_question = probe.question.__class__(
        instructions={"question": probe.question.instructions, "item": "a name"}, criteria=probe.question.criteria
    )
    fixture_path = tmp_path / "fixture.jsonl"
    with open(fixture_path, "w") as f:
        f.write(
            json.dumps(
                {
                    "question_digest": digest(item_question),
                    "model": "jev-test",
                    "request_id": "req-1",
                    "answer": answer_to_wire(ScoreA(score=1.0, confidence=0.8, probabilities={0: 0.1, 1: 0.9})),
                    "input_tokens": 5,
                    "output_tokens": 1,
                }
            )
            + "\n"
        )

    result = CliRunner().invoke(
        cli,
        ["label", "--probe", str(probe_path), "--backend", "replay", "--replay-fixture", str(fixture_path)],
        input="a name\n",
    )
    assert result.exit_code == 0, result.output
    (line,) = [json.loads(line_text) for line_text in result.stdout.strip().splitlines()]
    assert line["outcome"] == "is_old"


def test_filter_ndjson_malformed_json_is_a_clean_error_not_a_traceback(tmp_path):
    probe_path = _noul_probe_file(tmp_path)
    empty_fixture = tmp_path / "empty.jsonl"
    empty_fixture.write_text("")

    result = CliRunner().invoke(
        cli,
        ["filter", "--probe", str(probe_path), "--json", "--backend", "replay", "--replay-fixture", str(empty_fixture)],
        input="not json\n",
    )
    assert result.exit_code != 0
    assert "Traceback" not in result.output
    assert "ExceptionGroup" not in result.output
    assert "Error" in result.stderr


def test_filter_ndjson_missing_key_field_is_a_clean_error_not_a_traceback(tmp_path):
    probe_path = _noul_probe_file(tmp_path)
    empty_fixture = tmp_path / "empty.jsonl"
    empty_fixture.write_text("")

    result = CliRunner().invoke(
        cli,
        [
            "filter",
            "--probe",
            str(probe_path),
            "--json",
            "--key-field",
            "id",
            "--backend",
            "replay",
            "--replay-fixture",
            str(empty_fixture),
        ],
        input=json.dumps({"item": "fix one"}) + "\n",  # no "id" field
    )
    assert result.exit_code != 0
    assert "Traceback" not in result.output
    assert "ExceptionGroup" not in result.output
    assert "Error" in result.stderr


def test_filter_wrong_probe_type_is_a_clean_error_not_a_traceback(tmp_path):
    # filter requires a Noul probe; passing a Score probe should be a clean
    # click error, not a raw TypeError traceback.
    probe_path = _write_probe(
        tmp_path,
        {
            "name": "era",
            "version": 1,
            "type": "score",
            "instructions": "How old?",
            "criteria": ["young", "old"],
        },
    )
    empty_fixture = tmp_path / "empty.jsonl"
    empty_fixture.write_text("")

    result = CliRunner().invoke(
        cli,
        ["filter", "--probe", str(probe_path), "--backend", "replay", "--replay-fixture", str(empty_fixture)],
        input="fix one\n",
    )
    assert result.exit_code != 0
    assert "Traceback" not in result.output
    assert "ExceptionGroup" not in result.output
    assert "Error" in result.stderr


def test_filter_dry_run_dedup_matches_the_real_run_ndjson_key_field(tmp_path):
    # Two structurally-different NDJSON lines sharing the same --key-field
    # value must compile to ONE Ask in --dry-run (the keys come from content_key()).
    # A dry-run that used str()/repr() of the whole item as its render/key
    # instead would see the lines as distinct and wrongly emit two Asks.
    probe_path = _noul_probe_file(tmp_path)
    input_lines = (
        "\n".join(
            [
                json.dumps({"id": "shared", "extra": "one"}),
                json.dumps({"id": "shared", "extra": "two"}),
            ]
        )
        + "\n"
    )

    result = CliRunner().invoke(
        cli,
        ["filter", "--probe", str(probe_path), "--dry-run", "--json", "--key-field", "id"],
        input=input_lines,
    )
    assert result.exit_code == 0, result.output
    asks = [json.loads(line) for line in result.stdout.strip().splitlines()]
    assert len(asks) == 1


def test_filter_duplicate_lines_produce_one_result_per_input_line(tmp_path):
    from jephos.probe_io import Probe
    from jephos.schema import NoulA, answer_to_wire, digest, noul

    probe = Probe(name="is_safe", version=1, question=noul("Is this safe?"))
    probe_path = _noul_probe_file(tmp_path)

    fixture_path = tmp_path / "fixture.jsonl"
    with open(fixture_path, "w") as f:
        for item_text in ("fix one", "fix two"):
            item_question = probe.question.__class__(
                instructions={"question": probe.question.instructions, "item": item_text}, criteria=None
            )
            f.write(
                json.dumps(
                    {
                        "question_digest": digest(item_question),
                        "model": "jev-test",
                        "request_id": f"req-{item_text}",
                        "answer": answer_to_wire(NoulA(noul=0.9)),
                        "input_tokens": 5,
                        "output_tokens": 1,
                    }
                )
                + "\n"
            )

    result = CliRunner().invoke(
        cli,
        ["filter", "--probe", str(probe_path), "--backend", "replay", "--replay-fixture", str(fixture_path), "--strict"],
        input="fix one\nfix one\nfix one\nfix two\n",
    )
    assert result.exit_code == 0, result.output
    lines = result.stdout.strip().splitlines()
    assert len(lines) == 4  # one output line per input line — duplicates are not collapsed in the output


def test_resolve_positional_args_with_probe_and_no_extra_args_defaults_to_stdin():
    from jephos.cli.main import _resolve_positional_args

    assert _resolve_positional_args("probe.json", ()) == (None, "-")


def test_resolve_positional_args_with_probe_and_one_extra_arg_is_input_path():
    from jephos.cli.main import _resolve_positional_args

    assert _resolve_positional_args("probe.json", ("file.txt",)) == (None, "file.txt")


def test_resolve_positional_args_with_probe_and_two_extra_args_is_usage_error():
    from jephos.cli.main import _resolve_positional_args

    with pytest.raises(click.UsageError):
        _resolve_positional_args("probe.json", ("a", "b"))


def test_resolve_positional_args_without_probe_requires_at_least_one_arg():
    from jephos.cli.main import _resolve_positional_args

    with pytest.raises(click.UsageError):
        _resolve_positional_args(None, ())


def test_resolve_positional_args_without_probe_one_arg_is_question_defaults_to_stdin():
    from jephos.cli.main import _resolve_positional_args

    assert _resolve_positional_args(None, ("is this safe?",)) == ("is this safe?", "-")


def test_resolve_positional_args_without_probe_two_args_is_question_and_input_path():
    from jephos.cli.main import _resolve_positional_args

    assert _resolve_positional_args(None, ("is this safe?", "file.txt")) == ("is this safe?", "file.txt")


def test_resolve_positional_args_without_probe_three_args_is_usage_error():
    from jephos.cli.main import _resolve_positional_args

    with pytest.raises(click.UsageError):
        _resolve_positional_args(None, ("a", "b", "c"))


def test_build_inline_probe_filter_with_no_criteria():
    from jephos.cli.main import _build_inline_probe
    from jephos.schema import NoulQ

    question = _build_inline_probe("filter", "is this safe?", {"true": None, "false": None})
    assert isinstance(question, NoulQ)
    assert question.instructions == "is this safe?"
    assert question.criteria is None


def test_build_inline_probe_filter_with_true_false_criteria():
    from jephos.cli.main import _build_inline_probe

    question = _build_inline_probe("filter", "is this safe?", {"true": "a clean rename", "false": "changes behavior"})
    assert (question.criteria.true, question.criteria.false) == ("a clean rename", "changes behavior")


def test_build_inline_probe_label_with_two_outcomes():
    from jephos.cli.main import _build_inline_probe
    from jephos.schema import ChoiceQ

    question = _build_inline_probe("label", "which team?", {"outcome": ("billing=payment issues", "technical=bugs or errors")})
    assert isinstance(question, ChoiceQ)
    assert dict(question.criteria) == {"billing": "payment issues", "technical": "bugs or errors"}


def test_build_inline_probe_label_rejects_fewer_than_two_outcomes():
    from jephos.cli.main import _build_inline_probe

    with pytest.raises(click.UsageError):
        _build_inline_probe("label", "which team?", {"outcome": ("billing=payment issues",)})


def test_build_inline_probe_label_allows_an_outcome_with_no_description():
    # --outcome NAME (no "=DESCRIPTION") is valid: the outcome name alone
    # is often self-explanatory, and ChoiceQ's criteria values are already
    # `JSONContent | None` for exactly this case.
    from jephos.cli.main import _build_inline_probe

    question = _build_inline_probe("label", "which team?", {"outcome": ("billing", "technical=bugs")})
    assert dict(question.criteria) == {"billing": None, "technical": "bugs"}


def test_filter_inline_question_no_probe_file_needed(tmp_path):
    from jephos.probe_io import Probe
    from jephos.schema import NoulA, answer_to_wire, digest, noul

    probe = Probe(name="inline", version=0, question=noul("is this safe?"))
    item_question = probe.question.__class__(
        instructions={"question": probe.question.instructions, "item": "fix one"}, criteria=None
    )
    fixture_path = tmp_path / "fixture.jsonl"
    with open(fixture_path, "w") as f:
        f.write(
            json.dumps(
                {
                    "question_digest": digest(item_question),
                    "model": "jev-test",
                    "request_id": "req-1",
                    "answer": answer_to_wire(NoulA(noul=0.9)),
                    "input_tokens": 5,
                    "output_tokens": 1,
                }
            )
            + "\n"
        )

    result = CliRunner().invoke(
        cli,
        ["filter", "--backend", "replay", "--replay-fixture", str(fixture_path), "is this safe?"],
        input="fix one\n",
    )
    assert result.exit_code == 0, result.output
    (line,) = [json.loads(line_text) for line_text in result.stdout.strip().splitlines()]
    assert line["kept"] is True


def test_filter_with_probe_treats_the_lone_positional_as_input_path_not_a_question(tmp_path):
    # With --probe given, an extra positional is always INPUT_PATH -- never
    # sniffed as a question, even when it reads like one. No ambiguity to
    # resolve: --probe already supplies the question.
    from jephos.probe_io import Probe
    from jephos.schema import NoulA, answer_to_wire, digest, noul

    probe_path = _noul_probe_file(tmp_path)
    probe = Probe(name="is_safe", version=1, question=noul("Is this safe?"))
    item_question = probe.question.__class__(
        instructions={"question": probe.question.instructions, "item": "fix one"}, criteria=None
    )
    fixture_path = tmp_path / "fixture.jsonl"
    with open(fixture_path, "w") as f:
        f.write(
            json.dumps(
                {
                    "question_digest": digest(item_question),
                    "model": "jev-test",
                    "request_id": "req-1",
                    "answer": answer_to_wire(NoulA(noul=0.9)),
                    "input_tokens": 5,
                    "output_tokens": 1,
                }
            )
            + "\n"
        )
    input_path = tmp_path / "is this safe.txt"  # a file whose name reads like a question
    input_path.write_text("fix one\n")

    result = CliRunner().invoke(
        cli,
        ["filter", "--probe", str(probe_path), "--backend", "replay", "--replay-fixture", str(fixture_path), str(input_path)],
    )
    assert result.exit_code == 0, result.output
    (line,) = [json.loads(line_text) for line_text in result.stdout.strip().splitlines()]
    assert line["kept"] is True


def test_filter_true_false_ignored_error_when_given_with_probe(tmp_path):
    probe_path = _noul_probe_file(tmp_path)
    result = CliRunner().invoke(cli, ["filter", "--probe", str(probe_path), "--true", "a rename"], input="x\n")
    assert result.exit_code == 2


def test_label_inline_question_with_outcomes_no_probe_file(tmp_path):
    from jephos.probe_io import Probe
    from jephos.schema import ChoiceA, answer_to_wire, choice, digest

    probe = Probe(
        name="inline",
        version=0,
        question=choice("which team?", {"billing": "payment issues", "technical": "bugs or errors"}),
    )
    item_question = probe.question.__class__(
        instructions={"question": probe.question.instructions, "item": "my invoice is wrong"},
        criteria=probe.question.criteria,
    )
    fixture_path = tmp_path / "fixture.jsonl"
    with open(fixture_path, "w") as f:
        f.write(
            json.dumps(
                {
                    "question_digest": digest(item_question),
                    "model": "jev-test",
                    "request_id": "req-1",
                    "answer": answer_to_wire(
                        ChoiceA(choice="billing", confidence=0.9, probabilities={"billing": 0.9, "technical": 0.1})
                    ),
                    "input_tokens": 5,
                    "output_tokens": 1,
                }
            )
            + "\n"
        )

    result = CliRunner().invoke(
        cli,
        [
            "label",
            "--backend",
            "replay",
            "--replay-fixture",
            str(fixture_path),
            "--outcome",
            "billing=payment issues",
            "--outcome",
            "technical=bugs or errors",
            "which team?",
        ],
        input="my invoice is wrong\n",
    )
    assert result.exit_code == 0, result.output
    (line,) = [json.loads(line_text) for line_text in result.stdout.strip().splitlines()]
    assert line["outcome"] == "billing"


def test_label_errors_with_fewer_than_two_outcomes():
    result = CliRunner().invoke(cli, ["label", "--outcome", "billing=payment issues", "which team?"], input="x\n")
    assert result.exit_code == 2


# --- rank ---


def _rank_fixture(tmp_path, choice_q, choice_answer, gate_records=()):
    """gate_records: list of (NoulQ, NoulA) pairs, one journal line each,
    all sharing choice_answer's request_id so token accounting matches a
    real one-physical-request choice+gate call.
    """
    from jephos.schema import answer_to_wire, digest

    fixture_path = tmp_path / "fixture.jsonl"
    with open(fixture_path, "w") as f:
        f.write(
            json.dumps(
                {
                    "question_digest": digest(choice_q),
                    "model": "jev-test",
                    "request_id": "req-1",
                    "answer": answer_to_wire(choice_answer),
                    "input_tokens": 100,
                    "output_tokens": 20,
                }
            )
            + "\n"
        )
        for gate_q, gate_a in gate_records:
            f.write(
                json.dumps(
                    {
                        "question_digest": digest(gate_q),
                        "model": "jev-test",
                        "request_id": "req-1",
                        "answer": answer_to_wire(gate_a),
                        "input_tokens": 100,
                        "output_tokens": 20,
                    }
                )
                + "\n"
            )
    return fixture_path


def test_rank_help_alias_dash_h():
    result = CliRunner().invoke(cli, ["rank", "-h"])
    assert result.exit_code == 0


def test_rank_usage_error_when_neither_question_nor_probe_given():
    result = CliRunner().invoke(cli, ["rank"], input="a\nb\n")
    assert result.exit_code == 2


def test_rank_dry_run_prints_compiled_asks_without_a_backend(tmp_path):
    result = CliRunner().invoke(
        cli,
        ["rank", "which is best?", "--gate", "is any of these valid?", "--dry-run"],
        input="fix one\nfix two\n",
    )
    assert result.exit_code == 0, result.output
    lines = [json.loads(line) for line in result.stdout.strip().splitlines()]
    assert lines[0]["key"] == "choice"
    assert lines[1]["key"] == "gate:gate_0"
    assert lines[0]["question"]["criteria"] == {"c0": "fix one", "c1": "fix two"}


def test_rank_replay_backend_orders_candidates_by_probability(tmp_path):
    from jephos.schema import ChoiceA, ChoiceQ

    candidates = ["the cache is stale", "a dependency was bumped", "the test is flaky"]
    keys = {c: f"c{i}" for i, c in enumerate(candidates)}
    choice_q = ChoiceQ(instructions="which cause is most likely?", criteria={keys[c]: c for c in candidates})
    probabilities = {keys["the cache is stale"]: 0.29, keys["a dependency was bumped"]: 0.62, keys["the test is flaky"]: 0.09}
    fixture_path = _rank_fixture(
        tmp_path, choice_q, ChoiceA(choice=keys["a dependency was bumped"], confidence=0.7, probabilities=probabilities)
    )

    result = CliRunner().invoke(
        cli,
        ["rank", "which cause is most likely?", "--backend", "replay", "--replay-fixture", str(fixture_path)],
        input="\n".join(candidates) + "\n",
    )
    assert result.exit_code == 0, result.output
    lines = [json.loads(line) for line in result.stdout.strip().splitlines()]
    *ranked, summary = lines
    assert [line["item"] for line in ranked] == ["a dependency was bumped", "the cache is stale", "the test is flaky"]
    assert ranked[0]["probability"] == 0.62
    assert "item" not in summary
    assert summary["separation"] == pytest.approx(0.62 / 0.29)
    assert summary["gate"] == {}


def test_rank_top_limits_the_printed_candidates_and_a_zero_runner_up_prints_null_separation(tmp_path):
    from jephos.schema import ChoiceA, ChoiceQ

    choice_q = ChoiceQ(instructions="which is best?", criteria={"c0": "a", "c1": "b", "c2": "c"})
    fixture_path = _rank_fixture(
        tmp_path,
        choice_q,
        ChoiceA(choice="c1", confidence=0.9, probabilities={"c0": 0.0, "c1": 1.0, "c2": 0.0}),
    )

    result = CliRunner().invoke(
        cli,
        ["rank", "which is best?", "--top", "1", "--backend", "replay", "--replay-fixture", str(fixture_path)],
        input="a\nb\nc\n",
    )
    assert result.exit_code == 0, result.output
    lines = [json.loads(line) for line in result.stdout.strip().splitlines()]
    assert lines == [{"item": "b", "probability": 1.0}, {"gate": {}, "separation": None}]


def test_rank_gate_reports_alongside_separation(tmp_path):
    from jephos.schema import ChoiceA, ChoiceQ, NoulA, NoulQ

    candidates = ["a", "b"]
    keys = {c: f"c{i}" for i, c in enumerate(candidates)}
    choice_q = ChoiceQ(instructions="which is best?", criteria={keys[c]: c for c in candidates})
    gate_q = NoulQ(instructions="is any of these valid?")
    fixture_path = _rank_fixture(
        tmp_path,
        choice_q,
        ChoiceA(choice=keys["a"], confidence=0.6, probabilities={keys["a"]: 0.6, keys["b"]: 0.4}),
        gate_records=[(gate_q, NoulA(noul=0.88))],
    )

    result = CliRunner().invoke(
        cli,
        [
            "rank",
            "which is best?",
            "--gate",
            "is any of these valid?",
            "--backend",
            "replay",
            "--replay-fixture",
            str(fixture_path),
        ],
        input="a\nb\n",
    )
    assert result.exit_code == 0, result.output
    *_ranked, summary = [json.loads(line) for line in result.stdout.strip().splitlines()]
    assert summary["gate"] == {"gate_0": 0.88}


def test_rank_logs_a_run_summary_by_default(tmp_path, caplog):
    from jephos.schema import ChoiceA, ChoiceQ

    candidates = ["a", "b"]
    keys = {c: f"c{i}" for i, c in enumerate(candidates)}
    choice_q = ChoiceQ(instructions="which is best?", criteria={keys[c]: c for c in candidates})
    fixture_path = _rank_fixture(
        tmp_path, choice_q, ChoiceA(choice=keys["a"], confidence=0.6, probabilities={keys["a"]: 0.6, keys["b"]: 0.4})
    )

    with caplog.at_level("INFO"):
        result = CliRunner().invoke(
            cli, ["rank", "which is best?", "--backend", "replay", "--replay-fixture", str(fixture_path)], input="a\nb\n"
        )
    assert result.exit_code == 0, result.output
    assert any("1 request(s)" in r.message for r in caplog.records)


def test_rank_strict_flag_exits_nonzero_when_the_choice_judgment_fails(tmp_path):
    empty_fixture = tmp_path / "empty.jsonl"
    empty_fixture.write_text("")

    result = CliRunner().invoke(
        cli,
        ["rank", "which is best?", "--backend", "replay", "--replay-fixture", str(empty_fixture), "--strict"],
        input="a\nb\n",
    )
    assert result.exit_code == 1


def test_rank_without_strict_exits_zero_even_when_the_choice_judgment_fails(tmp_path):
    empty_fixture = tmp_path / "empty.jsonl"
    empty_fixture.write_text("")

    result = CliRunner().invoke(
        cli, ["rank", "which is best?", "--backend", "replay", "--replay-fixture", str(empty_fixture)], input="a\nb\n"
    )
    assert result.exit_code == 0
    # The choice failed, so no candidate lines -- only the gate/separation summary (both empty/None here).
    (summary,) = [json.loads(line) for line in result.stdout.strip().splitlines()]
    assert summary == {"gate": {}, "separation": None}


def test_rank_wrong_probe_type_is_a_clean_error_not_a_traceback(tmp_path):
    # --backend replay (with an empty fixture, never consulted since the
    # type check raises first) keeps this hermetic -- the default backend,
    # direct-http, would need a real API key just to construct, before this
    # test's own validation ever gets a chance to run.
    probe_path = _noul_probe_file(tmp_path)  # a Noul probe, not a Choice one
    empty_fixture = tmp_path / "empty.jsonl"
    empty_fixture.write_text("")
    result = CliRunner().invoke(
        cli,
        ["rank", "--probe", str(probe_path), "--backend", "replay", "--replay-fixture", str(empty_fixture)],
        input="a\nb\n",
    )
    assert result.exit_code == 1
    assert "Choice question" in result.output
    assert "Traceback" not in result.output


def test_rank_probe_with_non_empty_criteria_is_a_clean_error_not_a_traceback(tmp_path):
    probe_path = _write_probe(
        tmp_path,
        {
            "name": "bad",
            "version": 1,
            "type": "choice",
            "instructions": "which is best?",
            "criteria": {"a": "desc"},
        },
    )
    empty_fixture = tmp_path / "empty.jsonl"
    empty_fixture.write_text("")
    result = CliRunner().invoke(
        cli,
        ["rank", "--probe", str(probe_path), "--backend", "replay", "--replay-fixture", str(empty_fixture)],
        input="a\nb\n",
    )
    assert result.exit_code == 1
    assert "criteria" in result.output
    assert "Traceback" not in result.output


def test_build_inline_rank_probe_has_empty_criteria():
    from jephos.cli.main import _build_inline_rank_probe
    from jephos.schema import ChoiceQ

    question = _build_inline_rank_probe("which is best?")
    assert isinstance(question, ChoiceQ)
    assert dict(question.criteria) == {}
    assert question.instructions == "which is best?"


def test_build_inline_gate_probes_builds_one_noul_probe_per_text():
    from jephos.cli.main import _build_inline_gate_probes
    from jephos.schema import NoulQ

    gates = _build_inline_gate_probes(("is this valid?", "does this need review?"))
    assert list(gates) == ["gate_0", "gate_1"]
    assert [q.instructions for q in gates.values()] == ["is this valid?", "does this need review?"]
    assert all(isinstance(q, NoulQ) for q in gates.values())
