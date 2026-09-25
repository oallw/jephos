"""Probe file format: a Probe stored as plain JSON, loaded back into the same value type.

Resolves how probes are stored for a caller who can't hand jephos a Python
object — the CLI (jephos/cli) needs this, but it lives in core rather than
behind the `[cli]` extra: a probe reviewable and diffable as a small JSON
file is useful to any caller, CLI or not. JSON rather than a friendlier
format like YAML specifically because core has no dependency beyond
`anyio` — a probe loader that needed PyYAML would either become a new core
dependency or a loader gated behind `[cli]`, and the whole point is that
it isn't either.

File shape: {"name": str, "version": int, "type": "noul"|"choice"|"score",
"instructions": <str, object, or array>, "criteria": ...}. `criteria`'s
shape follows the question type: {"true": ..., "false": ...} or omitted
for noul; a name -> description mapping for choice; an ordered list of
level descriptions for score. A score probe may also set "outcomes" — see
probe_outcomes() below; load_probe() itself only returns the Probe, since
Probe has no outcomes field of its own.
"""

from __future__ import annotations

import json
from pathlib import Path

from jephos.probe import Probe
from jephos.schema import ChoiceQ, JSONContent, NoulCriteria, NoulQ, Question, ScoreQ


def load_probe(path: str | Path) -> Probe:
    """Load a Probe from a JSON file."""
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return Probe(name=_field(raw, "name", path), version=_field(raw, "version", path), question=_question_from_raw(raw, path))


def probe_outcomes(path: str | Path) -> list[str] | None:
    """The file's own "outcomes" field, or None if absent.

    A Score probe's outcome names have nowhere else to live in the file
    format: Probe carries no outcomes field, so a caller resolving a
    probe file for label() needs this alongside load_probe().
    """
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    outcomes = raw.get("outcomes")
    if outcomes is None:
        return None
    if not isinstance(outcomes, list):
        raise ValueError(f"probe file {path}: \"outcomes\" must be a list, got {type(outcomes).__name__}")
    return list(outcomes)


def _field(raw: dict[str, object], name: str, path: str | Path) -> object:
    try:
        return raw[name]
    except KeyError as error:
        raise ValueError(f"probe file {path}: missing required field {name!r}") from error


def _question_from_raw(raw: dict[str, object], path: str | Path) -> Question:
    kind = _field(raw, "type", path)
    instructions: JSONContent = _field(raw, "instructions", path)
    if kind == "noul":
        criteria = raw.get("criteria")
        if criteria is None:
            return NoulQ(instructions=instructions)
        return NoulQ(instructions=instructions, criteria=NoulCriteria(true=criteria.get("true"), false=criteria.get("false")))
    if kind == "choice":
        return ChoiceQ(instructions=instructions, criteria=_field(raw, "criteria", path))
    if kind == "score":
        return ScoreQ(instructions=instructions, criteria=_field(raw, "criteria", path))
    raise ValueError(f"unknown probe question type {kind!r} in probe file")
