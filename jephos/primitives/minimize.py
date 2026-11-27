"""minimize: reduction. Shrink an input that misbehaves to the part that actually decides it.

Typical uses: cutting a failing log or config to the lines that matter, shrinking a diff to the hunk that breaks a build,
trimming a prompt to the span that triggers a behavior. (Keeping every *item* that matches a question is `filter`, not
`minimize`: minimize keeps the smallest part of one input that still answers yes.)

One form: delta debugging with a yes/no Noul question as the oracle, where P(yes) at or above `accept_above` means "still
misbehaves". The current input is cut into `n` pieces (starting at two), and every candidate reduction (each piece alone, and
the input without each piece) is judged in one round. The passing reduction with the highest P(yes) is kept (ties: a piece
alone before a complement, then the earlier piece), and the granularity moves as in classic delta debugging: a piece passing
restarts at two pieces, a complement passing keeps one fewer piece, and nothing passing doubles the pieces until the chunker
cannot cut any finer, where the reduction stops. Because the oracle is noisy, `confirm` asks one more round: the minimal input
again, and the minimal input without each of its finest pieces. `confirmed` is true only when the first still passes and none
of the others does (no single piece can be removed).

One flipped verdict sends the search down a wrong branch it never returns from, so `votes` asks every judgment (reductions
and confirmation alike) that many times as separate questions and compares the mean P(yes) of the answered votes with
`accept_above`; an odd count avoids ties. Votes cost `votes` times the judgments in the same number of rounds. A resumed run
asks voted rounds again rather than answering them from the journal, which would return the same answer for every vote.

Naive approach: sequential delta debugging, one request per candidate reduction, waiting for each answer before trying the next.
`Minimize` instead:

- judges every candidate of a step together, packed into one round, so the run takes one round per step, not per candidate
  (steps grow with the input: about log2(n) when one small part decides it, up to O(n) when many pieces matter, and because every
  candidate is asked the judgments can then exceed sequential delta debugging's);
- never asks the same reduction twice within a run (beyond its `votes`; confirmation re-asks on purpose);
- isolates a failing judgment through split-on-failure and treats it as "does not misbehave" rather than losing the run.

`candidates` and `step` are one step's transformations (current pieces to candidate reductions, answers to the next state), kept
as their own functions: a caller with their own scheduling can reuse them without a backend. Neither does I/O.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Generic, Literal, NamedTuple, Protocol, TypeVar

from jephos.algorithm import Algorithm, ExecutorLike, Round, Usage, drive_async
from jephos.orchestration.runner import Ask
from jephos.primitives._common import executor_for_call, run_blocking
from jephos.results import Result
from jephos.schema import Answer, NoulQ

T = TypeVar("T")


class Chunker(Protocol[T]):
    """How an input is cut into pieces and put back together. `split` returns at most `parts` non-overlapping pieces whose
    `join` is the input; returning as many pieces for `2 * parts` as for `parts` means the input cannot be cut finer."""

    def split(self, value: T, parts: int) -> Sequence[T]: ...

    def join(self, pieces: Sequence[T]) -> T: ...


class LineChunker:
    """Cuts text into contiguous runs of lines, as even in length as possible; a line is the finest piece. Lines are split on
    and joined with "\\n", so `join(split(text, n)) == text`, a trailing newline included (as an empty last line)."""

    def split(self, value: str, parts: int) -> list[str]:
        lines = value.split("\n")
        parts = max(1, min(parts, len(lines)))
        size, extra = divmod(len(lines), parts)
        pieces: list[str] = []
        start = 0
        for n in range(parts):
            end = start + size + (n < extra)
            pieces.append("\n".join(lines[start:end]))
            start = end
        return pieces

    def join(self, pieces: Sequence[str]) -> str:
        return "\n".join(pieces)


@dataclass(frozen=True)
class MinimizeResult(Result[T]):
    minimal: T
    removed: Sequence[T]  # pieces removed, in the order they were removed
    rounds: int  # rounds sent, the confirmation round included; a step whose candidates were all asked before sends none
    confirmed: bool  # False when `confirm` was off


class Candidate(NamedTuple, Generic[T]):
    kind: Literal["piece", "complement"]
    index: int  # which piece is kept alone, or left out
    value: T
    text: str  # rendered, as the oracle sees it


def candidates(pieces: Sequence[T], chunker: Chunker[T], render: Callable[[T], str]) -> list[Candidate[T]]:
    """Every reduction of the current pieces: each piece alone, then the input without each piece. With two pieces the
    complements are the pieces themselves and are left out."""
    out = [Candidate("piece", n, piece, render(piece)) for n, piece in enumerate(pieces)]
    if len(pieces) > 2:
        for n in range(len(pieces)):
            rest = chunker.join([p for m, p in enumerate(pieces) if m != n])
            out.append(Candidate("complement", n, rest, render(rest)))
    return out


def step(
    pieces: Sequence[T], options: Sequence[Candidate[T]], p_yes: Mapping[str, float], accept_above: float
) -> tuple[Candidate[T] | None, list[T], int | None]:
    """The reduction kept (None when nothing passed), the pieces it removes, and the next piece count (None: cut finer)."""
    passing = [c for c in options if c.text in p_yes and p_yes[c.text] >= accept_above]
    if not passing:
        return None, [], None
    best = max(passing, key=lambda c: p_yes[c.text])  # max keeps the first of equals: pieces before complements
    if best.kind == "piece":
        return best, [p for n, p in enumerate(pieces) if n != best.index], 2
    return best, [pieces[best.index]], max(len(pieces) - 1, 2)


def _key(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _vote_key(key: str, vote: int) -> str:
    return key if vote == 0 else f"{key}:vote{vote}"


def finest(value: T, chunker: Chunker[T]) -> Sequence[T]:
    """The input cut as finely as the chunker allows."""
    n = 2
    pieces = chunker.split(value, n)
    while True:
        finer = chunker.split(value, 2 * n)
        if len(finer) <= len(pieces):
            return pieces
        n, pieces = 2 * n, finer


class Minimize(Generic[T]):
    """No plan: there is no cheaper reshape of a reduction to compare it with."""

    def __init__(
        self,
        question: NoulQ,
        chunker: Chunker[T],
        *,
        accept_above: float = 0.5,
        confirm: bool = True,
        votes: int = 1,
        max_rounds: int | None = None,
        pack_size: int = 25,
        render: Callable[[T], str] | None = None,
        name: str | None = None,
        version: int = 0,
    ) -> None:
        """`max_rounds` caps the reduction rounds (the confirmation round is extra); the input reached by then is returned."""
        if not isinstance(question, NoulQ):
            raise TypeError("Minimize requires a Noul question")
        if votes < 1:
            raise ValueError(f"votes must be at least 1, not {votes}")
        self.question = question
        self.chunker = chunker
        self.accept_above = accept_above
        self.confirm = confirm
        self.votes = votes
        self.max_rounds = max_rounds
        self.pack_size = pack_size
        self._render = render
        self.name = name
        self.version = version

    def run(self, source: T, executor: ExecutorLike) -> MinimizeResult[T]:
        return run_blocking(lambda: self.run_async(source, executor))

    async def run_async(self, source: T, executor: ExecutorLike) -> MinimizeResult[T]:
        return await drive_async(self.run_steps(source), executor)

    def _ask(self, key: str, text: str) -> Ask:
        payload = {"question": self.question.instructions, "item": text}
        return Ask(key=key, question=NoulQ(instructions=payload, criteria=self.question.criteria))

    def _round(self, texts: Mapping[str, str], *, fresh: bool = False) -> Round:
        """Every vote of every (key, text), vote by vote, so a round larger than a pack spreads one text's votes apart.

        A round is fresh (never answered from a journal on resume) when it holds repeated votes, which a journal could not
        tell apart, or when it re-asks a question on purpose, as the confirmation does."""
        asks = [self._ask(_vote_key(key, v), text) for v in range(self.votes) for key, text in texts.items()]
        return Round(asks, self.name, self.version, pack_size=self.pack_size, fresh=fresh or self.votes > 1)

    def _mean(self, key: str, answers: Mapping[str, Answer]) -> float | None:
        """Mean P(yes) over the answered votes; None when every vote failed."""
        got = [a.noul for v in range(self.votes) if (a := answers.get(_vote_key(key, v))) is not None]
        return sum(got) / len(got) if got else None

    def run_steps(self, source: T) -> Algorithm[MinimizeResult[T]]:
        """The algorithm with no I/O: one round per reduction step that has anything new to ask, then one to confirm."""
        render = self._render or str
        p_yes: dict[str, float] = {}  # rendered candidate -> P(yes), for this run only
        usage = Usage()
        model: str | None = None
        rounds = 0
        current = source
        removed: list[T] = []
        n = 2
        while self.max_rounds is None or rounds < self.max_rounds:
            pieces = self.chunker.split(current, n)
            if len(pieces) < 2:
                break
            options = candidates(pieces, self.chunker, render)
            new = list(dict.fromkeys(c.text for c in options if c.text not in p_yes))
            if new:
                result = yield self._round({_key(t): t for t in new})
                rounds += 1
                model, usage = model or result.model, usage + result.usage
                for t in new:
                    mean = self._mean(_key(t), result.answers)
                    if mean is not None:
                        p_yes[t] = mean
            kept, gone, next_n = step(pieces, options, p_yes, self.accept_above)
            if kept is not None:
                current, n = kept.value, next_n or 2
                removed.extend(gone)
                continue
            if len(self.chunker.split(current, 2 * len(pieces))) <= len(pieces):
                break
            n = 2 * len(pieces)

        confirmed = False
        if self.confirm:
            atoms = finest(current, self.chunker) if len(self.chunker.split(current, 2)) >= 2 else []
            texts = [render(current)]
            for n_atom in range(len(atoms)):
                texts.append(render(self.chunker.join([a for m, a in enumerate(atoms) if m != n_atom])))
            keys = ["minimal"] + [f"without:{i}" for i in range(len(texts) - 1)]
            result = yield self._round(dict(zip(keys, texts, strict=True)), fresh=True)
            rounds += 1
            model, usage = model or result.model, usage + result.usage
            got = [self._mean(key, result.answers) for key in keys]
            confirmed = (
                all(p is not None for p in got)
                and got[0] >= self.accept_above  # type: ignore[operator]
                and all(p < self.accept_above for p in got[1:])  # type: ignore[operator]
            )
        return MinimizeResult(
            items=[source],
            model=model,
            failed=(),
            plan=None,
            run=usage,
            minimal=current,
            removed=removed,
            rounds=rounds,
            confirmed=confirmed,
        )


def minimize(
    source: T,
    question: NoulQ,
    chunker: Chunker[T],
    *,
    backend: ExecutorLike,
    accept_above: float = 0.5,
    confirm: bool = True,
    votes: int = 1,
    max_rounds: int | None = None,
    pack_size: int = 25,
    render: Callable[[T], str] | None = None,
    name: str | None = None,
    version: int = 0,
    journal_path: str | Path | None = None,
    resume: bool = False,
) -> MinimizeResult[T]:
    """One-liner over `Minimize`. A `journal_path` gives the call its own executor (and its own concurrency limiter);
    `resume=True` answers from that journal what it already holds instead of asking again (the confirmation round is
    always asked anew)."""
    runner = executor_for_call(backend, journal_path, resume, pack_size)
    try:
        return Minimize(
            question,
            chunker,
            accept_above=accept_above,
            confirm=confirm,
            votes=votes,
            max_rounds=max_rounds,
            pack_size=pack_size,
            render=render,
            name=name,
            version=version,
        ).run(source, runner)
    finally:
        if journal_path is not None:
            runner.close()  # type: ignore[union-attr]


__all__ = ["Candidate", "Chunker", "LineChunker", "Minimize", "MinimizeResult", "candidates", "finest", "minimize", "step"]
