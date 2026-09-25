import json

import pytest

from jephos.cli.io import Line, content_key, write_result


def _async_lines(text: str):
    return read_lines_from_text(text)


async def read_lines_from_text(text: str, *, ndjson: bool = False, key_field: str | None = None):
    # read_lines() takes a path; for unit tests we feed it an in-memory
    # text stream directly via its lower-level parsing helper instead of
    # writing a temp file for every case.
    from jephos.cli.io import _parse_lines

    index = 0
    async for line in _parse_lines(_alines(text), ndjson=ndjson, key_field=key_field):
        yield line
        index += 1


async def _alines(text: str):
    for raw in text.splitlines():
        yield raw


@pytest.mark.anyio
async def test_read_lines_plain_text():
    lines = [line async for line in read_lines_from_text("alpha\nbeta\n")]
    assert [line.raw for line in lines] == ["alpha", "beta"]
    assert [line.parsed for line in lines] == ["alpha", "beta"]
    assert [line.index for line in lines] == [0, 1]


@pytest.mark.anyio
async def test_read_lines_skips_blank_lines():
    lines = [line async for line in read_lines_from_text("alpha\n\nbeta\n")]
    assert [line.raw for line in lines] == ["alpha", "beta"]


@pytest.mark.anyio
async def test_read_lines_ndjson_parses_each_line_as_json():
    lines = [line async for line in read_lines_from_text('{"a": 1}\n{"a": 2}\n', ndjson=True)]
    assert [line.parsed for line in lines] == [{"a": 1}, {"a": 2}]


@pytest.mark.anyio
async def test_read_lines_ndjson_raises_a_clear_error_on_malformed_json():
    with pytest.raises(ValueError, match="line 2"):
        async for _ in read_lines_from_text('{"a": 1}\nnot json\n', ndjson=True):
            pass


@pytest.mark.anyio
async def test_read_lines_ndjson_raises_a_clear_error_when_key_field_is_missing():
    with pytest.raises(ValueError, match="key-field"):
        async for line in read_lines_from_text('{"a": 1}\n', ndjson=True, key_field="missing"):
            content_key(line.parsed, "missing")


def test_content_key_is_stable_for_identical_structured_content():
    a = content_key({"a": 1, "b": 2}, None)
    b = content_key({"b": 2, "a": 1}, None)  # key order shouldn't matter
    assert a == b


def test_content_key_differs_for_different_content():
    assert content_key("alpha", None) != content_key("beta", None)


def test_content_key_uses_key_field_when_given():
    assert content_key({"id": "x1", "text": "..."}, "id") == content_key({"id": "x1", "text": "other"}, "id")
    assert content_key({"id": "x1"}, "id") != content_key({"id": "x2"}, "id")


def test_line_is_hashable_by_index_even_with_unhashable_content():
    a = Line(index=0, raw="{}", parsed={"a": 1})
    b = Line(index=0, raw="{}", parsed={"a": 1})
    c = Line(index=1, raw="{}", parsed={"a": 1})
    assert a == b
    assert hash(a) == hash(b)
    assert a != c


def test_write_result_ndjson_flushes_and_is_one_json_object_per_line(capsys):
    line = Line(index=0, raw="alpha", parsed="alpha")
    write_result(line, {"item": "alpha", "kept": True, "noul": 0.9}, format="ndjson")
    out = capsys.readouterr().out
    assert json.loads(out.strip()) == {"item": "alpha", "kept": True, "noul": 0.9}


def test_write_result_text_format(capsys):
    line = Line(index=0, raw="alpha", parsed="alpha")
    write_result(line, {"item": "alpha", "kept": True, "noul": 0.9}, format="text")
    out = capsys.readouterr().out
    assert "alpha" in out
    assert "\t" not in out  # text format is human-oriented, tsv is the machine-column one


def test_write_result_tsv_format_is_tab_separated(capsys):
    line = Line(index=0, raw="alpha", parsed="alpha")
    write_result(line, {"item": "alpha", "kept": True, "noul": 0.9}, format="tsv")
    out = capsys.readouterr().out.strip()
    assert out.split("\t") == ["alpha", "True", "0.9"]
