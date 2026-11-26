"""Append-only JSONL journal: one line per judgment, for resume, calibration, and ReplayBackend."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import TextIO, TypeAlias

from jephos.backend.base import AskResult
from jephos.schema import Answer, JSONContent, Question, answer_from_wire, answer_to_wire, digest, state_digest

logger = logging.getLogger(__name__)

JudgmentKey: TypeAlias = tuple[str | None, int, str | None, int, str, str]
"""(round name, round version, probe name, probe version, state digest, question digest): what makes two judgments the same."""


@dataclass(frozen=True)
class JournalEntry:
    answer: Answer
    model: str | None


class Journal:
    """Opens its file on the first write and keeps it for the life of the object (one open per judgment would be
    wasteful), so `open()` is not inside a `with`. Nothing is created until there is something to write.
    """

    def __init__(self, path: str | Path | None) -> None:
        self._path = Path(path) if path is not None else None
        self._file: TextIO | None = None

    @property
    def path(self) -> Path | None:
        return self._path

    def _open(self) -> TextIO:
        assert self._path is not None
        # A run killed mid-write leaves a last line without its newline; start on a fresh line so the next record
        # is not glued onto the broken one.
        unterminated = False
        if self._path.exists() and self._path.stat().st_size > 0:
            with open(self._path, "rb") as existing:
                existing.seek(-1, 2)
                unterminated = existing.read(1) != b"\n"
        self._file = open(self._path, "a")  # noqa: SIM115 - held open; see class docstring
        if unterminated:
            self._file.write("\n")
        return self._file

    def write(
        self,
        question: Question,
        name: str | None,
        version: int,
        answer: Answer,
        result: AskResult,
        latency: float,
        *,
        round_name: str | None = None,
        round_version: int = 0,
        state: JSONContent = "",
        fresh: bool = False,
    ) -> None:
        """`name`/`version` are the judgment's own probe (the ask's override or the round's); `round_name`/`round_version`
        are the round's, kept separately so asks that override their probe still resume only within their round."""
        if self._path is None:
            return
        file = self._file or self._open()
        line = {
            "question_digest": digest(question),
            "state_digest": state_digest(state),
            "probe_name": name,
            "probe_version": version,
            "round_name": round_name,
            "round_version": round_version,
            "fresh": fresh,
            "model": result.model,
            "request_id": result.request_id,
            "answer": answer_to_wire(answer),
            "timestamp": datetime.now(UTC).isoformat(),
            "latency": latency,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "cost": result.cost,
        }
        file.write(json.dumps(line, sort_keys=True) + "\n")
        file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
            self._file = None


_KEY_FIELDS = ("round_name", "round_version", "probe_name", "probe_version", "state_digest", "question_digest")


def load_answers(path: str | Path) -> dict[JudgmentKey, JournalEntry]:
    """Every judgment a journal holds, by key, the latest line winning. Lines from fresh rounds, lines from journals
    written before judgments were keyed by round and state, and lines that do not parse (a run killed mid-write) are
    skipped; a missing file holds nothing."""
    path = Path(path)
    entries: dict[JudgmentKey, JournalEntry] = {}
    if not path.exists():
        return entries
    with open(path) as journal_file:
        for number, raw in enumerate(journal_file, start=1):
            raw = raw.strip()
            if not raw:
                continue
            try:
                record = json.loads(raw)
                if record.get("fresh") or any(field not in record for field in _KEY_FIELDS):
                    continue
                key: JudgmentKey = tuple(record[field] for field in _KEY_FIELDS)  # type: ignore[assignment]
                entries[key] = JournalEntry(answer_from_wire(record["answer"]), record.get("model"))
            except (ValueError, KeyError, TypeError, AttributeError) as exc:
                logger.warning("journal %s line %d is unreadable and was skipped: %r", path, number, exc)
    return entries
