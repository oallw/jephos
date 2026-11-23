"""Resumable, spend-capped judgment runs shared by the benchmark scripts."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from jephos import CostCappedBackend, FatalBackendError, run_judgments_async
from jephos.backend.direct_http import DirectHttpBackend
from jephos.orchestration.runner import Ask
from jephos.schema import Answer, ChoiceQ, answer_from_wire, digest

CACHE = Path(__file__).parent / ".cache"
JEV_PRICE_PER_MTOK = 0.042


@dataclass(frozen=True)
class RunReport:
    answers: dict[str, Answer]  # ask key -> answer, for every ask answered now or in an earlier run
    reused: int  # answers read back from the journal
    asked: int  # answers obtained live in this run
    spent_usd: float  # journal total across all runs, estimated from input tokens
    stopped: str | None  # why the run ended early, if it did


def read_journal(path: Path) -> tuple[dict[str, Answer], float]:
    """Digest -> answer for every journaled judgment, and the input tokens spent (each request counted once)."""
    answers: dict[str, Answer] = {}
    tokens: dict[str | None, int] = {}
    if path.exists():
        for line in path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                answers[record["question_digest"]] = answer_from_wire(record["answer"])
                tokens[record.get("request_id")] = record.get("input_tokens") or 0
    return answers, sum(tokens.values()) * JEV_PRICE_PER_MTOK / 1e6


async def resumable_run(
    asks: Sequence[Ask], *, journal: Path, name: str, pack_size: int, max_usd: float, chunk: int = 500
) -> RunReport:
    """Answer every ask, skipping those already journaled. The cap covers spend across all runs of this journal.

    Asks are sent in chunks, in order, so stopping at the cap leaves a prefix of the list answered.
    """
    CACHE.mkdir(exist_ok=True)
    journaled, spent = read_journal(journal)
    answers = {a.key: journaled[digest(a.question)] for a in asks if digest(a.question) in journaled}
    reused, asked, stopped = len(answers), 0, None
    todo = [a for a in asks if a.key not in answers]
    for start in range(0, len(todo), chunk):
        remaining = max_usd - spent
        if remaining <= 0:
            stopped = f"spend cap ${max_usd:.2f} reached"
            break
        backend = CostCappedBackend(DirectHttpBackend(), max_usd=remaining, price_per_mtok=JEV_PRICE_PER_MTOK)
        try:
            result = await run_judgments_async(
                todo[start : start + chunk], backend=backend, name=name, pack_size=pack_size, journal_path=journal
            )
            answers.update(result.answers)
            asked += len(result.answers)
        except FatalBackendError as exc:
            stopped = str(exc)
        _, spent = read_journal(journal)
        if stopped:
            break
    journaled, spent = read_journal(journal)
    for a in asks:  # judgments that landed before a cap error
        if a.key not in answers and digest(a.question) in journaled:
            answers[a.key] = journaled[digest(a.question)]
            asked += 1
    return RunReport(answers=answers, reused=reused, asked=asked, spent_usd=round(spent, 4), stopped=stopped)


def choice_asks(texts: Sequence[str], question: ChoiceQ) -> tuple[list[Ask], dict[str, list[str]]]:
    """One Choice ask per distinct text (the item goes in the question), and the key -> texts groups."""
    groups: dict[str, list[str]] = {}
    for text in texts:
        groups.setdefault(hashlib.sha256(text.encode("utf-8")).hexdigest(), []).append(text)
    asks = [
        Ask(
            key=k,
            question=ChoiceQ(
                instructions={"question": question.instructions, "item": members[0]}, criteria=dict(question.criteria)
            ),
        )
        for k, members in groups.items()
    ]
    return asks, groups
