"""Append-only JSONL journal: one line per judgment, for resume, calibration, and ReplayBackend."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from jephos.backend import AskResult
from jephos.cache import cache_key
from jephos.probe import Probe
from jephos.types import Answer, Question, answer_to_wire, digest


class Journal:
    def __init__(self, path: str | Path | None) -> None:
        self._file = open(path, "a") if path is not None else None

    def write(self, key: str, question: Question, probe: Probe, answer: Answer, result: AskResult, latency: float) -> None:
        if self._file is None:
            return
        line = {
            "key": cache_key(result.model, probe, key),
            "question_digest": digest(question),
            "probe_name": probe.name,
            "probe_version": probe.version,
            "model": result.model,
            "request_id": result.request_id,
            "answer": answer_to_wire(answer),
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "latency": latency,
            "input_tokens": result.input_tokens,
            "output_tokens": result.output_tokens,
        }
        self._file.write(json.dumps(line, sort_keys=True) + "\n")
        self._file.flush()

    def close(self) -> None:
        if self._file is not None:
            self._file.close()
