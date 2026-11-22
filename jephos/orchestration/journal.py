"""Append-only JSONL journal: one line per judgment, for resume, calibration, and ReplayBackend."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

from jephos.backend.base import AskResult
from jephos.schema import Answer, Question, answer_to_wire, digest


class Journal:
    """Opens its file once and keeps it for the life of the object (one call
    per judgment would be wasteful), so `open()` is not inside a `with`.
    """

    def __init__(self, path: str | Path | None) -> None:
        self._file = open(path, "a") if path is not None else None  # noqa: SIM115 - held open; see class docstring

    def write(
        self, question: Question, name: str | None, version: int, answer: Answer, result: AskResult, latency: float
    ) -> None:
        if self._file is None:
            return
        line = {
            "question_digest": digest(question),
            "probe_name": name,
            "probe_version": version,
            "model": result.model,
            "request_id": result.request_id,
            "answer": answer_to_wire(answer),
            "timestamp": datetime.now(UTC).isoformat(),
            "latency": latency,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
            "cost": result.cost,
        }
        self._file.write(json.dumps(line, sort_keys=True) + "\n")
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
