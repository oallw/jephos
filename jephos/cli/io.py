"""Reading CLI input (stdin or a file, plain text or NDJSON) and writing CLI output.

Kept out of core (jephos/probe_io.py is the one CLI-motivated module that
isn't) because it's CLI-shaped I/O, not a reusable library primitive.
"""

from __future__ import annotations

import hashlib
import json
import sys
from collections.abc import AsyncIterator, Mapping
from pathlib import Path
from typing import Any

import anyio

from jephos.schema import JSONContent


class Line:
    """One input line, identified by its position — hashable by index alone
    so that two lines with identical content (a real, expected case: the
    whole point of streaming duplicate lines through unchanged) remain
    distinct items all the way through filter_stream/label_stream. `raw`
    is the original text; `parsed` is what's fed to render() — the same
    string in plain-text mode, or the parsed JSON value in --json mode.
    """

    __slots__ = ("index", "raw", "parsed")

    def __init__(self, index: int, raw: str, parsed: JSONContent) -> None:
        self.index = index
        self.raw = raw
        self.parsed = parsed

    def __hash__(self) -> int:
        return hash(self.index)

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Line) and self.index == other.index

    def __repr__(self) -> str:
        return f"Line(index={self.index!r}, raw={self.raw!r})"


async def _raw_lines(path: str | Path | None) -> AsyncIterator[str]:
    if path is None or path == "-":
        stdin = anyio.wrap_file(sys.stdin)
        async for raw in stdin:
            yield raw.rstrip("\n")
        return
    async with await anyio.open_file(path) as f:
        async for raw in f:
            yield raw.rstrip("\n")


async def _parse_lines(
    raw_lines: AsyncIterator[str], *, ndjson: bool, key_field: str | None
) -> AsyncIterator[Line]:
    index = 0
    line_number = 0
    async for raw in raw_lines:
        line_number += 1
        if raw == "":
            continue
        if ndjson:
            try:
                parsed: JSONContent = json.loads(raw)
            except json.JSONDecodeError as error:
                raise ValueError(f"invalid JSON on line {line_number}: {error}") from error
            if key_field is not None and not (isinstance(parsed, Mapping) and key_field in parsed):
                raise ValueError(f"--key-field {key_field!r} not found on line {line_number}")
        else:
            parsed = raw
        yield Line(index=index, raw=raw, parsed=parsed)
        index += 1


async def read_lines(path: str | Path | None, *, ndjson: bool, key_field: str | None) -> AsyncIterator[Line]:
    """Yields one Line per non-blank input line, from stdin (path is None or "-") or a file."""
    async for line in _parse_lines(_raw_lines(path), ndjson=ndjson, key_field=key_field):
        yield line


def content_key(parsed: JSONContent, key_field: str | None) -> str:
    """A stable dedup/cache key for one item's parsed content."""
    if key_field is not None:
        value = parsed[key_field]  # type: ignore[index] - callers only pass key_field for Mapping-shaped parsed
        return hashlib.sha256(str(value).encode("utf-8")).hexdigest()
    if isinstance(parsed, str):
        return hashlib.sha256(parsed.encode("utf-8")).hexdigest()
    payload = json.dumps(parsed, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def write_result(line: Line, fields: Mapping[str, Any], *, format: str) -> None:
    """One result to stdout, flushed immediately so a downstream pipe sees it right away."""
    if format == "ndjson":
        print(json.dumps(fields, sort_keys=True), flush=True)
    elif format == "tsv":
        print("\t".join(str(v) for v in fields.values()), flush=True)
    elif format == "text":
        summary = ", ".join(f"{k}={v}" for k, v in fields.items() if k != "item")
        print(f"{fields.get('item', line.raw)}  ({summary})", flush=True)
    else:
        raise ValueError(f"unknown output format {format!r}")
