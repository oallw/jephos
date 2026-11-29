"""Run judgments over text from a shell pipeline: filter, label, rank, group, match, search, minimize."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import signal
import sys
from collections.abc import AsyncIterator, Awaitable, Callable
from pathlib import Path
from typing import Any

import anyio
import click

import jephos
from jephos.algorithm import BackendExecutor, Round, Usage
from jephos.backend.base import Backend
from jephos.backend.vendors import VENDORS
from jephos.cli.io import Line, content_key, read_lines, write_result
from jephos.cli.tree import load_tree
from jephos.primitives._common import keyed
from jephos.primitives.filter import Filter
from jephos.primitives.group import Group
from jephos.primitives.label import Label
from jephos.primitives.minimize import LineChunker, Minimize
from jephos.primitives.rank import Rank, RankResult
from jephos.primitives.search import Search, SearchPath
from jephos.primitives.search import build_asks as search_build_asks
from jephos.probe_io import load_probe, probe_outcomes
from jephos.schema import ChoiceQ, Limits, NoulQ, Question, ScoreQ, to_wire

logger = logging.getLogger(__name__)

CONTEXT_SETTINGS = {"help_option_names": ["-h", "--help"]}


def _common_options(f: Callable[..., Any]) -> Callable[..., Any]:
    # Ordered most-to-least relevant to someone running a one-off command;
    # a primitive's own options (--threshold, --true/--false, --outcome)
    # are added on top of this list, appearing before all of it.
    options = [
        click.option(
            "--probe",
            "probe_path",
            default=None,
            type=click.Path(exists=True),
            help="Read the question from a JSON file instead of QUESTION.",
        ),
        click.argument("args", nargs=-1, metavar="[QUESTION] [INPUT_PATH]"),
        click.option("--pack-size", default=25, show_default=True, help="Judgments per request."),
        click.option("--json", "ndjson", is_flag=True, help="Read one JSON value per line instead of plain text."),
        click.option("--key-field", default=None, help="With --json, identify an item by this field when deduplicating."),
        click.option(
            "--format",
            "output_format",
            type=click.Choice(["ndjson", "text", "tsv"]),
            default="ndjson",
            show_default=True,
            help="Output line format.",
        ),
        click.option("--dry-run", is_flag=True, help="Print the compiled questions; make no requests."),
        click.option("--strict", is_flag=True, help="Exit nonzero if any judgment failed after split-on-failure."),
        click.option("--model", default=None, help="Model name (default: the vendor's pinned default)."),
        click.option(
            "--vendor",
            type=click.Choice(sorted(VENDORS)),
            default="typesafe",
            show_default=True,
            help="Which service's preset (URL, route, key variable) the direct-http backend uses.",
        ),
        click.option("--base-url", default=None, help="Override the vendor preset's base URL."),
        click.option("--api-key-env", default=None, help="Environment variable holding the API key."),
        click.option("--max-usd", default=None, type=float, help="Stop before spending more than this many dollars."),
        click.option("--max-in-flight", default=8, show_default=True, help="Concurrent in-flight requests."),
        click.option("--journal", "journal_path", default=None, type=click.Path(), help="Append a JSONL journal here."),
        click.option("--resume", is_flag=True, help="Reuse answers already in the --journal file instead of asking again."),
        click.option(
            "--backend",
            type=click.Choice(["typesafe", "direct-http", "replay"]),
            default="direct-http",
            show_default=True,
            metavar="[typesafe|direct-http]",
            help="Which service to send requests to.",
        ),
        click.option("--replay-fixture", default=None, type=click.Path(exists=True), hidden=True),
        click.option("-v", "--verbose", is_flag=True, help="Debug logging."),
    ]
    for option in reversed(options):
        f = option(f)
    return f


def _rank_options(f: Callable[..., Any]) -> Callable[..., Any]:
    """`rank`'s own option list, not `_common_options`: rank has no
    streaming form, so `--pack-size` doesn't apply, and it has none of
    filter's/label's own inline-question flags (`--threshold`,
    `--true`/`--false`, `--outcome`, `--grep`) either. The overlap with
    `_common_options` (backend selection, --probe, --json, --format, ...)
    is real but small enough that a shared decorator isn't worth it yet.
    """
    options = [
        click.option(
            "--probe",
            "probe_path",
            default=None,
            type=click.Path(exists=True),
            help="Read the question from a JSON file instead of QUESTION.",
        ),
        click.argument("args", nargs=-1, metavar="[QUESTION] [INPUT_PATH]"),
        click.option("--top", default=10, show_default=True, help="How many of the best candidates to print, best first."),
        click.option("--json", "ndjson", is_flag=True, help="Read one JSON value per line instead of plain text."),
        click.option("--key-field", default=None, help="With --json, identify an item by this field when deduplicating."),
        click.option(
            "--format",
            "output_format",
            type=click.Choice(["ndjson", "text", "tsv"]),
            default="ndjson",
            show_default=True,
            help="Output line format.",
        ),
        click.option("--dry-run", is_flag=True, help="Print the compiled questions; make no requests."),
        click.option("--strict", is_flag=True, help="Exit nonzero if the ranking or any gate judgment failed."),
        click.option("--model", default=None, help="Model name (default: the vendor's pinned default)."),
        click.option(
            "--vendor",
            type=click.Choice(sorted(VENDORS)),
            default="typesafe",
            show_default=True,
            help="Which service's preset (URL, route, key variable) the direct-http backend uses.",
        ),
        click.option("--base-url", default=None, help="Override the vendor preset's base URL."),
        click.option("--api-key-env", default=None, help="Environment variable holding the API key."),
        click.option("--max-usd", default=None, type=float, help="Stop before spending more than this many dollars."),
        click.option("--max-in-flight", default=8, show_default=True, help="Concurrent in-flight requests."),
        click.option("--journal", "journal_path", default=None, type=click.Path(), help="Append a JSONL journal here."),
        click.option("--resume", is_flag=True, help="Reuse answers already in the --journal file instead of asking again."),
        click.option(
            "--backend",
            type=click.Choice(["typesafe", "direct-http", "replay"]),
            default="direct-http",
            show_default=True,
            metavar="[typesafe|direct-http]",
            help="Which service to send requests to.",
        ),
        click.option("--replay-fixture", default=None, type=click.Path(exists=True), hidden=True),
        click.option("-v", "--verbose", is_flag=True, help="Debug logging."),
    ]
    for option in reversed(options):
        f = option(f)
    return f


def _resolve_positional_args(probe_path: str | None, args: tuple[str, ...]) -> tuple[str | None, str]:
    """(question, input_path) from the trailing positional args.

    `--probe FILE` given: args is an optional single INPUT_PATH (stdin by
    default). No `--probe`: args is QUESTION, then an optional INPUT_PATH —
    grep's `PATTERN [FILE...]` shape, with `--probe` as the escape hatch
    for a question worth naming, versioning, and reviewing separately.
    """
    if probe_path is not None:
        if len(args) > 1:
            raise click.UsageError("too many arguments: only an optional INPUT_PATH is expected alongside --probe")
        return None, (args[0] if args else "-")
    if not args:
        raise click.UsageError("provide a QUESTION argument, or --probe FILE")
    if len(args) > 2:
        raise click.UsageError("too many arguments: expected QUESTION [INPUT_PATH]")
    return args[0], (args[1] if len(args) > 1 else "-")


def _build_inline_probe(kind: str, question: str, opts: dict[str, Any]) -> Question:
    """An inline Question built from the command line alone — no `--probe` file needed.

    `noul`/`choice` are imported locally, not at module level: this file
    also uses `noul` as a per-item output field name further down, and
    keeping the constructor out of this module's top-level namespace avoids
    that name meaning two different things depending on where you're reading.
    """
    from jephos.schema import choice, noul

    if kind == "filter":
        return noul(question, true=opts.get("true"), false=opts.get("false"))
    criteria: dict[str, str | None] = {}
    for raw in opts["outcome"]:
        name, has_description, description = raw.partition("=")
        criteria[name] = description if has_description else None
    if len(criteria) < 2:
        raise click.UsageError("label needs at least two --outcome NAME=DESCRIPTION flags, or --probe FILE")
    return choice(question, criteria)


def _build_inline_rank_probe(question: str) -> ChoiceQ:
    """A rank question built from the command line alone: empty criteria,
    since rank() builds the real criteria from the candidate set itself.
    """
    from jephos.schema import choice

    return choice(question, {})


def _build_inline_gate_probes(gate_texts: tuple[str, ...]) -> dict[str, NoulQ]:
    """Each --gate TEXT becomes its own inline Noul question, named by
    position. No --gate-probe FILE escape hatch yet for a gate worth
    naming and versioning — deferred until a caller actually needs one.
    """
    from jephos.schema import noul

    return {f"gate_{i}": noul(text) for i, text in enumerate(gate_texts)}


@click.group(help=__doc__, context_settings=CONTEXT_SETTINGS)
@click.version_option(package_name="jephos")
def cli() -> None:
    pass


def _build_backend(opts: dict[str, Any]) -> Backend:
    limits = Limits(max_in_flight=opts["max_in_flight"])
    backend_name, model = opts["backend"], opts["model"]
    if backend_name == "replay":
        if not opts["replay_fixture"]:
            raise click.UsageError("--backend replay requires --replay-fixture")
        backend: Backend = jephos.ReplayBackend(opts["replay_fixture"], limits=limits)
    elif backend_name == "direct-http":
        try:
            backend = jephos.DirectHttpBackend(
                vendor=opts["vendor"],
                model=model,
                base_url=opts["base_url"],
                api_key_env=opts["api_key_env"],
                limits=limits,
            )
        except ValueError as error:
            raise click.UsageError(str(error)) from error
    else:
        from typesafe_sdk import AsyncTypeSafeClient

        from jephos import TypeSafeBackend

        backend = TypeSafeBackend(AsyncTypeSafeClient(model=model or VENDORS["typesafe"].default_model), limits=limits)
    if opts["max_usd"] is not None:
        backend = jephos.CostCappedBackend(backend, max_usd=opts["max_usd"])
    return backend


async def _run_stream(kind: str, opts: dict[str, Any]) -> bool:
    """Returns True if every judgment succeeded (relevant to --strict).

    Wraps _run_stream_unwrapped to turn a malformed-input or wrong-probe-type
    failure into a clean, one-line click.ClickException (exit 1, no
    traceback) instead of an unhandled error — see the ExceptionGroup
    handling below for why.
    """
    try:
        return await _run_stream_unwrapped(kind, opts)
    except (ValueError, TypeError) as exc:
        raise click.ClickException(str(exc)) from exc
    except ExceptionGroup as exc:
        # The real (non-dry-run) path's ValueError (malformed --json, or a
        # line missing --key-field) is raised from *inside* the stream's
        # own internal task group (input parsing happens in its feeding
        # child task) -- so anyio has
        # already wrapped it in a single-exception ExceptionGroup by the
        # time it reaches us. Unwrap it so this failure looks the same,
        # clean way regardless of dry-run vs. a real run.
        inner: BaseException = exc
        while isinstance(inner, ExceptionGroup) and len(inner.exceptions) == 1:
            inner = inner.exceptions[0]
        if isinstance(inner, (ValueError, TypeError)):
            raise click.ClickException(str(inner)) from inner
        raise


async def _run_stream_unwrapped(kind: str, opts: dict[str, Any]) -> bool:
    if opts["probe_path"] is not None:
        loaded = load_probe(opts["probe_path"])
        question, probe_name, probe_version = loaded.question, loaded.name, loaded.version
        outcomes = probe_outcomes(opts["probe_path"]) if kind == "label" else None
    else:
        question = _build_inline_probe(kind, opts["question"], opts)
        probe_name, probe_version = None, 0
        outcomes = None  # a Choice probe's own criteria dict keys already name the outcomes
    input_path = None if opts["input_path"] == "-" else opts["input_path"]

    key_field = opts["key_field"]
    render = lambda line: line.parsed  # noqa: E731 - JSONContent identity, matches the parsed value directly
    key = lambda line: content_key(line.parsed, key_field)  # noqa: E731

    if opts["dry_run"]:
        from jephos.primitives.filter import build_asks as filter_build_asks
        from jephos.primitives.label import build_asks as label_build_asks

        lines = [line async for line in read_lines(input_path, ndjson=opts["ndjson"], key_field=opts["key_field"])]
        # Same render/key as the real (non-dry-run) path below, so --dry-run's
        # compiled Asks (and their dedup) match what a real run would send.
        keys, rendered = keyed(lines, render, key)
        if kind == "filter":
            assert isinstance(question, NoulQ)
            asks = filter_build_asks(keys, rendered, question)
        else:
            assert isinstance(question, ChoiceQ | ScoreQ)
            asks = label_build_asks(keys, rendered, question)
        for ask in asks:
            print(json.dumps({"key": ask.key, "question": to_wire(ask.question)}, sort_keys=True), flush=True)
        return True

    executor = BackendExecutor(
        _build_backend(opts), pack_size=opts["pack_size"], journal_path=opts["journal_path"], resume=opts["resume"]
    )
    failed = 0
    input_count = 0

    async def _counted(source: AsyncIterator[Line]) -> AsyncIterator[Line]:
        nonlocal input_count
        async for line in source:
            input_count += 1
            yield line

    lines = _counted(read_lines(input_path, ndjson=opts["ndjson"], key_field=key_field))
    grep = opts.get("grep", False)
    plan = None
    try:
        if kind == "filter":
            if not isinstance(question, NoulQ):
                raise TypeError("filter requires a Noul question")
            filtering: Filter[Line] = Filter(
                question,
                threshold=opts["threshold"],
                pack_size=opts["pack_size"],
                render=render,
                key=key,
                name=probe_name,
                version=probe_version,
            )
            stream = filtering.stream(lines, executor, warmup=opts["warmup"], warmup_timeout=opts["warmup_timeout"])
            async with stream as filtered:
                async for result in filtered:
                    if result.kept is None:
                        failed += 1
                    elif grep:
                        if result.kept:
                            print(result.item.raw, flush=True)
                    else:
                        fields = {"item": result.item.raw, "kept": result.kept, "noul": result.p_yes}
                        write_result(result.item, fields, format=opts["output_format"])
            plan = stream.plan
        else:
            if not isinstance(question, ChoiceQ | ScoreQ):
                raise TypeError("label requires a Score or Choice question")
            labeling: Label[Line] = Label(
                question,
                outcomes=outcomes,
                pack_size=opts["pack_size"],
                render=render,
                key=key,
                name=probe_name,
                version=probe_version,
            )
            async with contextlib.aclosing(labeling.stream(lines, executor)) as labeled:
                async for labeled_item in labeled:
                    if labeled_item.outcome is None:
                        failed += 1
                        continue
                    fields = {
                        "item": labeled_item.item.raw,
                        "outcome": labeled_item.outcome,
                        "confidence": labeled_item.confidence,
                    }
                    if labeled_item.score is not None:
                        fields["score"] = labeled_item.score
                    write_result(labeled_item.item, fields, format=opts["output_format"])
    finally:
        executor.close()

    if plan is not None and opts.get("warmup") is not None and not grep:
        logger.info(
            "warm-up fit on %s item(s): pack size %s (decision credit kept %.3f, lower bound %.3f)",
            plan.sample_size,
            plan.knobs["pack_size"],
            plan.quality_kept,
            plan.quality_lower,
        )
    if failed:
        logger.warning(
            "%s of %s item(s) failed after split-on-failure (use --strict to exit nonzero)",
            failed,
            input_count,
        )
    if not grep:
        # grep mode stays exactly as quiet as real grep -- no summary, not
        # even on stderr. Otherwise: one line, once, at the end.
        _log_summary(executor.totals())
    return failed == 0


def _log_summary(usage: Usage) -> None:
    logger.info(
        "%s request(s), %s judgment(s), %s in / %s out tokens, %.2fs",
        usage.requests,
        usage.judgments,
        usage.input_tokens,
        usage.output_tokens,
        usage.wall_time,
    )


async def _run_with_sigint(kind: str, opts: dict[str, Any]) -> int:
    interrupted = False
    ok = True
    watcher_ready = anyio.Event()
    body_exc: BaseException | None = None

    async def _watch_signals(tg: anyio.abc.TaskGroup) -> None:
        nonlocal interrupted
        with anyio.open_signal_receiver(signal.SIGINT) as signals:
            watcher_ready.set()
            async for _ in signals:
                interrupted = True
                tg.cancel_scope.cancel()
                return

    async with anyio.create_task_group() as tg:
        tg.start_soon(_watch_signals, tg)
        await watcher_ready.wait()  # don't start the real work until the signal handler is actually listening
        try:
            ok = await _run_stream(kind, opts)
        except BaseException as exc:  # noqa: BLE001 - stashed and re-raised unwrapped below, not swallowed
            if isinstance(exc, anyio.get_cancelled_exc_class()):
                # This scope's own cancellation (the SIGINT path, via
                # _watch_signals' tg.cancel_scope.cancel()) — let it flow to
                # the task group's __aexit__ untouched, which recognizes and
                # absorbs it silently. Stashing it here like a real error
                # would make us re-raise it *after* the task group has
                # already exited, past the point anything still recognizes
                # it as this scope's own cancellation, turning a clean
                # SIGINT exit into an unhandled CancelledError traceback.
                raise
            body_exc = exc
        tg.cancel_scope.cancel()  # stop the signal watcher once the main work is done (or has failed)

    # anyio 4's TaskGroup.__aexit__ wraps ANY exception exiting through it,
    # including a plain BrokenPipeError from _run_stream, into an
    # ExceptionGroup -- which run()'s `except BrokenPipeError` downstream
    # could never catch if left wrapped. Stash it above, let the task group
    # exit cleanly, and re-raise it unwrapped here.
    if body_exc is not None:
        raise body_exc

    if interrupted:
        return 130
    return 0 if (ok or not opts["strict"]) else 1


def _write_rank_summary(result: RankResult, output_format: str) -> None:
    """One trailing line with no "item" field -- separation and the gate
    readings are properties of the whole ranking, not any one candidate,
    so they don't belong repeated on every candidate's own line.
    """
    if output_format == "ndjson":
        # `null` separation: no ratio exists (runner-up has probability 0, or there is no runner-up).
        print(json.dumps({"separation": result.separation, "gate": dict(result.gate)}, sort_keys=True), flush=True)
    elif output_format == "tsv":
        print(f"{result.separation}\t{json.dumps(result.gate, sort_keys=True)}", flush=True)
    else:
        print(f"separation={result.separation}, gate={result.gate}", flush=True)


async def _run_rank_unwrapped(opts: dict[str, Any]) -> bool:
    if opts["probe_path"] is not None:
        loaded = load_probe(opts["probe_path"])
        question, probe_name, probe_version = loaded.question, loaded.name, loaded.version
    else:
        question = _build_inline_rank_probe(opts["question"])
        probe_name, probe_version = None, 0
    gate_probes = _build_inline_gate_probes(opts["gate_texts"])
    input_path = None if opts["input_path"] == "-" else opts["input_path"]

    key_field = opts["key_field"]
    render = lambda line: line.parsed  # noqa: E731 - JSONContent identity, matches the parsed value directly
    key = lambda line: content_key(line.parsed, key_field)  # noqa: E731

    lines = [line async for line in read_lines(input_path, ndjson=opts["ndjson"], key_field=key_field)]

    if opts["dry_run"]:
        from jephos.primitives.rank import build_asks as rank_build_asks

        keys, rendered = keyed(lines, render, key)
        options = {f"c{i}": rendered[k] for i, k in enumerate(rendered)}
        for ask in rank_build_asks(options, question, gate_probes):
            print(json.dumps({"key": ask.key, "question": to_wire(ask.question)}, sort_keys=True), flush=True)
        return True

    executor = BackendExecutor(_build_backend(opts), journal_path=opts["journal_path"], resume=opts["resume"])
    try:
        ranking: Rank[Line] = Rank(
            question,
            top=opts["top"],
            gate=gate_probes or None,
            render=render,
            key=key,
            name=probe_name,
            version=probe_version,
        )
        result = await ranking.run_async(lines, executor)
    finally:
        executor.close()

    for position in result.head:
        probability = result.probability[position]
        write_result(lines[position], {"item": lines[position].raw, "probability": probability}, format=opts["output_format"])
    _write_rank_summary(result, opts["output_format"])

    if result.run.failed:
        logger.warning(
            "%s judgment(s) failed after split-on-failure (use --strict to exit nonzero)",
            result.run.failed,
        )
    _log_summary(result.run)
    return not result.run.failed


async def _run_rank(opts: dict[str, Any]) -> bool:
    """Mirrors _run_stream's clean-error wrapping. Rank's own validation
    raises before any task group opens, so there's no ExceptionGroup to
    unwrap here.
    """
    try:
        return await _run_rank_unwrapped(opts)
    except (ValueError, TypeError) as exc:
        raise click.ClickException(str(exc)) from exc


def _check_resume(opts: dict[str, Any]) -> None:
    if opts["resume"] and opts["journal_path"] is None:
        raise click.UsageError("--resume needs --journal: it reuses the answers in that file")


def _invoke_rank(**opts: Any) -> None:
    _check_resume(opts)
    question, opts["input_path"] = _resolve_positional_args(opts["probe_path"], opts.pop("args"))
    opts["question"] = question
    level = logging.DEBUG if opts.get("verbose") else logging.INFO
    logging.basicConfig(level=level, format="%(message)s")
    ok = anyio.run(_run_rank, opts)
    sys.exit(0 if (ok or not opts["strict"]) else 1)


def _invoke(kind: str, **opts: Any) -> None:
    _check_resume(opts)
    if opts.get("warmup_timeout") is not None and opts.get("warmup") is None:
        raise click.UsageError("--warmup-timeout applies only with --warmup")
    question, opts["input_path"] = _resolve_positional_args(opts["probe_path"], opts.pop("args"))
    opts["question"] = question
    if question is None:  # --probe given; inline-only flags don't apply
        if opts.get("true") is not None or opts.get("false") is not None:
            raise click.UsageError("--true/--false only apply to an inline QUESTION, not --probe")
        if opts.get("outcome"):
            raise click.UsageError("--outcome only applies to an inline QUESTION, not --probe")
    level = logging.DEBUG if opts.get("verbose") else logging.INFO
    logging.basicConfig(level=level, format="%(message)s")
    exit_code = anyio.run(_run_with_sigint, kind, opts)
    sys.exit(exit_code)


@cli.command("filter", help="Semantic grep: keep the items that match the question, discard the rest.")
@click.option("--threshold", type=float, default=0.5, show_default=True, help="Minimum P(yes) to keep an item.")
@click.option("--true", default=None, help="What a 'true' answer means (only with an inline QUESTION).")
@click.option("--false", default=None, help="What a 'false' answer means (only with an inline QUESTION).")
@click.option("--grep", is_flag=True, help="Print only the kept items' raw text, one per line. Ignores --format.")
@click.option(
    "--warmup",
    type=click.IntRange(min=20),
    default=None,
    metavar="N",
    help="Fit the pack size on the first N items (at least 20; the first ones, not a random sample), print them, "
    "then judge the rest at the fitted pack size instead of --pack-size.",
)
@click.option(
    "--warmup-timeout",
    type=click.FloatRange(min=0),
    default=None,
    metavar="SECONDS",
    help="With --warmup, wait at most this long for the first N items, then fit on what arrived; "
    "fewer than 20 arrived means no fit, and every item is judged at --pack-size.",
)
@_common_options
def filter_command(**opts: Any) -> None:
    _invoke("filter", **opts)


@cli.command("label", help="Semantic classify: route each item to one of the given outcomes.")
@click.option(
    "--outcome",
    multiple=True,
    metavar="NAME[=DESCRIPTION]",
    help="A named outcome, repeatable, at least two required (only with an inline QUESTION).",
)
@_common_options
def label_command(**opts: Any) -> None:
    _invoke("label", **opts)


@cli.command("rank", help="Semantic sort: put candidates in order by how well each answers the question.")
@click.option(
    "--gate",
    "gate_texts",
    multiple=True,
    metavar="TEXT",
    help="An absolute yes/no question travelling in the same request, repeatable -- "
    "reports whether the ranking is worth acting on at all.",
)
@_rank_options
def rank_command(**opts: Any) -> None:
    _invoke_rank(**opts)


def _structure_options(f: Callable[..., Any]) -> Callable[..., Any]:
    """Arguments and flags shared by `group`, `search` and `minimize`: QUESTION [INPUT_PATH], then `_run_flags`. These
    commands take no `--probe` file.
    """
    arguments = [
        click.argument("question"),
        click.argument("input_path", required=False, default="-", type=click.Path(exists=True, dir_okay=False, allow_dash=True)),
    ]
    f = _run_flags(f)
    for argument in reversed(arguments):
        f = argument(f)
    return f


def _run_flags(f: Callable[..., Any]) -> Callable[..., Any]:
    """--pack-size, --dry-run, --strict and the backend selection `_common_options` also carries."""
    options = [
        click.option("--pack-size", default=25, show_default=True, help="Judgments per request."),
        click.option("--dry-run", is_flag=True, help="Print the compiled questions; make no requests."),
        click.option("--strict", is_flag=True, help="Exit nonzero if the run did not fully succeed."),
        click.option("--model", default=None, help="Model name (default: the vendor's pinned default)."),
        click.option(
            "--vendor",
            type=click.Choice(sorted(VENDORS)),
            default="typesafe",
            show_default=True,
            help="Which service's preset (URL, route, key variable) the direct-http backend uses.",
        ),
        click.option("--base-url", default=None, help="Override the vendor preset's base URL."),
        click.option("--api-key-env", default=None, help="Environment variable holding the API key."),
        click.option("--max-usd", default=None, type=float, help="Stop before spending more than this many dollars."),
        click.option("--max-in-flight", default=8, show_default=True, help="Concurrent in-flight requests."),
        click.option("--journal", "journal_path", default=None, type=click.Path(), help="Append a JSONL journal here."),
        click.option("--resume", is_flag=True, help="Reuse answers already in the --journal file instead of asking again."),
        click.option(
            "--backend",
            type=click.Choice(["typesafe", "direct-http", "replay"]),
            default="direct-http",
            show_default=True,
            metavar="[typesafe|direct-http]",
            help="Which service to send requests to.",
        ),
        click.option("--replay-fixture", default=None, type=click.Path(exists=True), hidden=True),
        click.option("-v", "--verbose", is_flag=True, help="Debug logging."),
    ]
    for option in reversed(options):
        f = option(f)
    return f


def _item_options(f: Callable[..., Any]) -> Callable[..., Any]:
    """Input and output flags for the commands that read one item per line (`group`, `search`)."""
    options = [
        click.option("--json", "ndjson", is_flag=True, help="Read one JSON value per line instead of plain text."),
        click.option(
            "--format",
            "output_format",
            type=click.Choice(["ndjson", "text", "tsv"]),
            default="ndjson",
            show_default=True,
            help="Output line format.",
        ),
    ]
    for option in reversed(options):
        f = option(f)
    return f


def _item_text(line: Line) -> str:
    """The text a pair or choice question shows for one item: the line itself, or its parsed JSON in a stable form."""
    return line.parsed if isinstance(line.parsed, str) else json.dumps(line.parsed, sort_keys=True)


def _print_asks(asks: Any) -> None:
    for ask in asks:
        print(json.dumps({"key": ask.key, "question": to_wire(ask.question)}, sort_keys=True), flush=True)


async def _read_items(opts: dict[str, Any]) -> list[Line]:
    input_path = None if opts["input_path"] == "-" else opts["input_path"]
    return [line async for line in read_lines(input_path, ndjson=opts["ndjson"], key_field=None)]


def _write_group_summary(violations: int, unjudged_pairs: int, output_format: str, stderr: float | None = None) -> None:
    """`stderr` is set when `violations` is an estimate: text and tsv print it as `~N`, json adds the flag and the error."""
    shown = str(violations) if stderr is None else f"~{violations}"
    if output_format == "text":
        note = "" if stderr is None else f" (estimate, standard error {stderr:.0f})"
        print(f"violations={shown}{note}, unjudged_pairs={unjudged_pairs}", flush=True)
    elif output_format == "tsv":
        print(f"{shown}\t{unjudged_pairs}", flush=True)
    else:
        summary: dict[str, Any] = {"unjudged_pairs": unjudged_pairs, "violations": violations}
        if stderr is not None:
            summary |= {"violations_estimated": True, "violations_stderr": round(stderr, 1)}
        print(json.dumps(summary, sort_keys=True), flush=True)


async def _run_group(opts: dict[str, Any]) -> bool:
    from jephos.primitives.group import build_asks as group_build_asks
    from jephos.primitives.group import candidate_pairs
    from jephos.schema import noul

    question = noul(opts["question"])
    lines = await _read_items(opts)
    pairs = len(lines) * (len(lines) - 1) // 2
    if pairs > opts["max_pairs"]:
        raise click.ClickException(
            f"{len(lines)} items make {pairs} pairs to judge, more than --max-pairs {opts['max_pairs']}; "
            "raise --max-pairs to run them all, or cluster a smaller input"
        )
    logger.info("%s item(s), %s pair(s) to judge", len(lines), pairs)

    if opts["dry_run"]:
        asks, _ = group_build_asks([_item_text(line) for line in lines], candidate_pairs(len(lines)), question)
        _print_asks(asks)
        return True

    executor = BackendExecutor(
        _build_backend(opts), pack_size=opts["pack_size"], journal_path=opts["journal_path"], resume=opts["resume"]
    )
    try:
        grouping: Group[Line] = Group(question, same_above=opts["same_above"], pack_size=opts["pack_size"], render=_item_text)
        result = await grouping.run_async(lines, executor)
    finally:
        executor.close()

    output_format = opts["output_format"]
    blocks = []
    for index, cluster in enumerate(result.clusters):
        raws = [lines[i].raw for i in cluster]
        if output_format == "ndjson":
            print(json.dumps({"cluster": index, "size": len(raws), "items": raws}, sort_keys=True), flush=True)
        elif output_format == "tsv":
            print("\t".join([str(index), str(len(raws)), *raws]), flush=True)
        else:
            blocks.append("\n".join(raws))
    if output_format == "text":
        print("\n\n".join(blocks) + ("\n" if blocks else ""), flush=True)
    _write_group_summary(result.violations, result.unjudged_pairs, output_format, result.violations_stderr)

    if result.unjudged_pairs:
        logger.warning("%s pair(s) unjudged, counted as not the same (use --strict to exit nonzero)", result.unjudged_pairs)
    _log_summary(executor.totals())
    return result.unjudged_pairs == 0


def _write_match_line(left: Line, right: Line | None, p_match: float | None, output_format: str) -> None:
    if output_format == "ndjson":
        fields = {"left": left.raw, "right": right.raw if right is not None else None, "p_match": p_match}
        print(json.dumps(fields, sort_keys=True), flush=True)
    elif output_format == "tsv":
        print(f"{left.raw}\t{right.raw if right is not None else ''}\t{p_match if p_match is not None else ''}", flush=True)
    elif right is None:
        print(f"{left.raw}  ->  (no match)", flush=True)
    else:
        print(f"{left.raw}  ->  {right.raw}  (p_match={p_match})", flush=True)


def _write_match_summary(unmatched_right: list[str], unjudged_pairs: int, output_format: str) -> None:
    if output_format == "ndjson":
        print(json.dumps({"unjudged_pairs": unjudged_pairs, "unmatched_right": unmatched_right}, sort_keys=True), flush=True)
    elif output_format == "tsv":
        print("\t".join([str(unjudged_pairs), *unmatched_right]), flush=True)
    else:
        print(f"unjudged_pairs={unjudged_pairs}, unmatched_right={json.dumps(unmatched_right)}", flush=True)


async def _run_match(opts: dict[str, Any]) -> bool:
    from jephos.primitives.match import Match, candidate_pairs
    from jephos.primitives.match import build_asks as match_build_asks
    from jephos.schema import noul

    question = noul(opts["question"])
    left = [line async for line in read_lines(opts["left_path"], ndjson=opts["ndjson"], key_field=None)]
    right = [line async for line in read_lines(opts["right_path"], ndjson=opts["ndjson"], key_field=None)]
    pairs = len(left) * len(right)
    if pairs > opts["max_pairs"]:
        raise click.ClickException(
            f"{len(left)} left and {len(right)} right items make {pairs} pairs to judge, more than --max-pairs "
            f"{opts['max_pairs']}; raise --max-pairs to run them all, or match smaller inputs"
        )
    logger.info("%s left and %s right item(s), %s pair(s) to judge", len(left), len(right), pairs)

    if opts["dry_run"]:
        texts = [_item_text(line) for line in left], [_item_text(line) for line in right]
        asks, _ = match_build_asks(*texts, candidate_pairs(len(left), len(right)), question)
        _print_asks(asks)
        return True

    executor = BackendExecutor(
        _build_backend(opts), pack_size=opts["pack_size"], journal_path=opts["journal_path"], resume=opts["resume"]
    )
    try:
        matching: Match[Line, Line] = Match(
            question,
            match_above=opts["match_above"],
            one_to_one=not opts["many_to_one"],
            assignment=opts["assignment"],
            pack_size=opts["pack_size"],
            render_left=_item_text,
            render_right=_item_text,
        )
        result = await matching.run_async(left, right, executor)
    finally:
        executor.close()

    output_format = opts["output_format"]
    for i, j in enumerate(result.partners):
        if j is None:
            _write_match_line(left[i], None, None, output_format)
        else:
            _write_match_line(left[i], right[j], result.p_match[(i, j)], output_format)
    _write_match_summary([right[j].raw for j in result.right_unmatched], result.unjudged_pairs, output_format)

    if result.failed:
        logger.warning(
            "%s of %s left item(s) had every pair judgment fail (use --strict to exit nonzero)", len(result.failed), len(left)
        )
    elif result.unjudged_pairs:
        logger.warning("%s pair(s) unjudged, counted as no match", result.unjudged_pairs)
    _log_summary(executor.totals())
    return not result.failed


async def _run_search(opts: dict[str, Any]) -> bool:
    from jephos.schema import choice

    tree = load_tree(opts["tree_path"])
    question = choice(opts["question"], {})
    lines = await _read_items(opts)

    if opts["dry_run"]:
        # Only the first level: each later level's questions depend on the answers before it.
        texts = [_item_text(line) for line in lines]
        beams = [[SearchPath((tree.root(),), 1.0, ())] for _ in lines]
        _print_asks(search_build_asks(texts, beams, tree, question, {}, Limits().max_options))
        return True

    executor = BackendExecutor(
        _build_backend(opts), pack_size=opts["pack_size"], journal_path=opts["journal_path"], resume=opts["resume"]
    )
    try:
        searching: Search[Line, tuple[str, ...]] = Search(
            tree, question, beam=opts["beam"], pack_size=opts["pack_size"], render=_item_text
        )
        result = await searching.run_async(lines, executor)
    finally:
        executor.close()

    for position, line in enumerate(lines):
        leaf = result.leaves[position]
        confidences = result.level_confidences[position]
        fields = {
            "item": line.raw,
            "leaf": "/".join(leaf) if leaf is not None else None,
            "path": list(leaf) if leaf is not None else None,
            "confidences": list(confidences) if confidences is not None else None,
        }
        write_result(line, fields, format=opts["output_format"])

    if result.failed:
        logger.warning("%s of %s item(s) reached no leaf (use --strict to exit nonzero)", len(result.failed), len(lines))
    _log_summary(executor.totals())
    return not result.failed


def _read_document(path: str) -> str:
    return sys.stdin.read() if path == "-" else Path(path).read_text()


async def _run_minimize(opts: dict[str, Any]) -> bool:
    from jephos.schema import noul

    question = noul(opts["question"])
    source = _read_document(opts["input_path"])
    if not source.strip():
        raise click.ClickException("the input is empty: there is nothing to minimize")
    minimizing: Minimize[str] = Minimize(
        question,
        LineChunker(),
        accept_above=opts["accept_above"],
        confirm=not opts["no_confirm"],
        max_rounds=opts["max_rounds"],
        pack_size=opts["pack_size"],
    )

    if opts["dry_run"]:
        # Only the first round: each later round's candidates depend on the answers before it.
        steps = minimizing.run_steps(source)
        try:
            first = next(steps)
        except StopIteration:
            return True
        finally:
            steps.close()
        assert isinstance(first, Round)
        _print_asks(first.asks)
        return True

    executor = BackendExecutor(
        _build_backend(opts), pack_size=opts["pack_size"], journal_path=opts["journal_path"], resume=opts["resume"]
    )
    try:
        result = await minimizing.run_async(source, executor)
    finally:
        executor.close()

    sys.stdout.write(result.minimal if result.minimal.endswith("\n") or not result.minimal else result.minimal + "\n")
    sys.stdout.flush()
    summary = {
        "rounds": result.rounds,
        "confirmed": result.confirmed,
        "removed": len(source.split("\n")) - len(result.minimal.split("\n")),
        "judgments": executor.totals().judgments,
    }
    click.echo(json.dumps(summary, sort_keys=True), err=True)

    if result.run.failed:
        logger.warning("%s judgment(s) failed after split-on-failure, counted as not misbehaving", result.run.failed)
    if not result.confirmed:
        logger.warning("the minimal input was not confirmed (use --strict to exit nonzero)")
    _log_summary(executor.totals())
    return result.confirmed


async def _run_clean(run: Callable[[dict[str, Any]], Awaitable[bool]], opts: dict[str, Any]) -> bool:
    """Turns bad input (a malformed line or tree, a wrong option value) into a one-line ClickException, as `_run_rank` does."""
    try:
        return await run(opts)
    except (ValueError, TypeError) as exc:
        raise click.ClickException(str(exc)) from exc


def _invoke_structure(run: Callable[[dict[str, Any]], Awaitable[bool]], **opts: Any) -> None:
    _check_resume(opts)
    logging.basicConfig(level=logging.DEBUG if opts.get("verbose") else logging.INFO, format="%(message)s")
    ok = anyio.run(_run_clean, run, opts)
    sys.exit(0 if (ok or not opts["strict"]) else 1)


@cli.command("group", help="Semantic dedupe: cluster items that the question says are the same thing.")
@click.option("--same-above", type=float, default=0.5, show_default=True, help="Minimum P(same) for two items to be linked.")
@click.option(
    "--max-pairs",
    type=int,
    default=5000,
    show_default=True,
    help="Refuse inputs that make more pairs than this: every pair is judged (n*(n-1)/2), "
    "since blocking needs your own nearest-neighbour function and is available only from Python.",
)
@_item_options
@_structure_options
def group_command(**opts: Any) -> None:
    _invoke_structure(_run_group, **opts)


@cli.command(
    "match",
    help="Semantic join: pair each line of LEFT_PATH with the line of RIGHT_PATH it corresponds to.\n\n"
    'QUESTION is a yes/no question about one left and one right item ("do these two records describe the same product?"). '
    "Both inputs are files, one item per line (one JSON value per line with --json); stdin is not read. Prints one line per "
    "left item, in input order, then a summary line with the unmatched right items.",
)
@click.argument("question")
@click.argument("left_path", type=click.Path(exists=True, dir_okay=False))
@click.argument("right_path", type=click.Path(exists=True, dir_okay=False))
@click.option("--match-above", type=float, default=0.5, show_default=True, help="Minimum P(match) for two items to be paired.")
@click.option("--many-to-one", is_flag=True, help="Let several left items share one right partner.")
@click.option(
    "--assignment",
    type=click.Choice(["optimal", "greedy"]),
    default="optimal",
    show_default=True,
    help="One-to-one pairing: the heaviest matching overall, or strongest pair first. Ignored with --many-to-one.",
)
@click.option(
    "--max-pairs",
    type=int,
    default=5000,
    show_default=True,
    help="Refuse inputs that make more pairs than this: every left x right pair is judged, "
    "since blocking needs your own nearest-neighbour function and is available only from Python.",
)
@_item_options
@_run_flags
def match_command(**opts: Any) -> None:
    _invoke_structure(_run_match, **opts)


@cli.command("search", help="Semantic routing: walk each item down a tree of categories to a leaf.")
@click.option(
    "--tree",
    "tree_path",
    required=True,
    type=click.Path(exists=True, dir_okay=False),
    help='JSON file: {"name": ..., "description": ..., "children": [...]}; description is optional, leaves have no children.',
)
@click.option("--beam", type=int, default=1, show_default=True, help="Paths kept alive per item at each level.")
@_item_options
@_structure_options
def search_command(**opts: Any) -> None:
    _invoke_structure(_run_search, **opts)


@cli.command("minimize", help="Semantic reduce: cut one input down to the lines that still answer yes.")
@click.option("--accept-above", type=float, default=0.5, show_default=True, help="Minimum P(yes) for a reduction to pass.")
@click.option("--no-confirm", is_flag=True, help="Skip the confirmation round that re-checks the minimal input.")
@click.option("--max-rounds", type=int, default=None, help="Stop reducing after this many rounds.")
@click.option(
    "--chunk",
    type=click.Choice(["lines"]),
    default="lines",
    show_default=True,
    help="How the input is cut into pieces.",
)
@_structure_options
def minimize_command(**opts: Any) -> None:
    """QUESTION is a yes/no question where yes means the input still misbehaves ("does this log still show the failure?").
    The whole input (INPUT_PATH or stdin) is one document. The minimal text goes to stdout; a JSON summary goes to stderr.
    """
    if opts["strict"] and opts["no_confirm"]:
        raise click.UsageError("--strict needs the confirmation round; drop --no-confirm")
    opts.pop("chunk")
    _invoke_structure(_run_minimize, **opts)


def run() -> None:
    """The `jephos` console-script entry point."""
    try:
        cli(standalone_mode=True)
    except BrokenPipeError:
        devnull = os.open(os.devnull, os.O_WRONLY)
        os.dup2(devnull, sys.stdout.fileno())
        sys.exit(1)
    finally:
        with contextlib.suppress(OSError):
            sys.stdout.close()


if __name__ == "__main__":
    run()
