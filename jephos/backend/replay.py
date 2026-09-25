"""Replays a committed JSONL fixture instead of calling the network. No SDK dependency."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path

from jephos.backend.base import AskResult, Limits
from jephos.schema import Answer, JSONContent, Question, answer_from_wire, digest


class ReplayBackend:
    """Deterministic and free. Each line is matched by a content digest over
    its question's wire form (jephos.schema.digest) — the digest
    orchestration.journal records per judgment, so a live-run journal
    doubles as a fixture.
    """

    def __init__(self, path: str | Path, *, limits: Limits | None = None) -> None:
        self._limits = limits or Limits()
        self.calls = 0
        self._fixture: dict[str, dict] = {}
        with open(path) as fixture_file:
            for line in fixture_file:
                line = line.strip()
                if not line:
                    continue
                record = json.loads(line)
                self._fixture[record["question_digest"]] = record

    @property
    def limits(self) -> Limits:
        return self._limits

    async def ask(self, state: JSONContent, questions: Mapping[str, Question]) -> AskResult:
        self.calls += 1
        answers: dict[str, Answer] = {}
        model = ""
        request_id = None
        input_tokens = 0
        output_tokens = 0
        # The journal records the whole pack's token total on every judgment's
        # line (by design: each line is self-contained). Replaying several
        # judgments from the same original pack must therefore count that
        # total once per request_id, not once per judgment, or it inflates
        # by the pack size.
        counted_requests: set[str | None] = set()
        for name, question in questions.items():
            key = digest(question)
            if key not in self._fixture:
                raise KeyError(f"ReplayBackend fixture has no entry for question {name!r} (digest {key})")
            record = self._fixture[key]
            answers[name] = answer_from_wire(record["answer"])
            model = record["model"]
            request_id = record.get("request_id")
            if request_id not in counted_requests:
                counted_requests.add(request_id)
                input_tokens += record.get("input_tokens") or 0
                output_tokens += record.get("output_tokens") or 0
        return AskResult(
            answers=answers, model=model, request_id=request_id, input_tokens=input_tokens, output_tokens=output_tokens
        )
