"""Run judgments over text from a shell pipeline: `jephos filter`, `jephos label`."""

from __future__ import annotations

import contextlib
import json
import logging
import os
import signal
import sys
from collections.abc import AsyncIterator, Callable
from typing import Any

import anyio
import click

import jephos
from jephos.algorithm import BackendExecutor, Usage
from jephos.backend.base import Backend
from jephos.backend.vendors import VENDORS
from jephos.cli.io import Line, content_key, read_lines, write_result
from jephos.primitives._common import keyed
from jephos.primitives.filter import Filter
from jephos.primitives.label import Label
from jephos.primitives.rank import Rank, RankResult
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

    executor = BackendExecutor(_build_backend(opts), pack_size=opts["pack_size"], journal_path=opts["journal_path"])
    failed = 0
    input_count = 0

    async def _counted(source: AsyncIterator[Line]) -> AsyncIterator[Line]:
        nonlocal input_count
        async for line in source:
            input_count += 1
            yield line

    lines = _counted(read_lines(input_path, ndjson=opts["ndjson"], key_field=key_field))
    grep = opts.get("grep", False)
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
            async with contextlib.aclosing(filtering.stream(lines, executor)) as filtered:
                async for result in filtered:
                    if result.kept is None:
                        failed += 1
                    elif grep:
                        if result.kept:
                            print(result.item.raw, flush=True)
                    else:
                        fields = {"item": result.item.raw, "kept": result.kept, "noul": result.p_yes}
                        write_result(result.item, fields, format=opts["output_format"])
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

    executor = BackendExecutor(_build_backend(opts), journal_path=opts["journal_path"])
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


def _invoke_rank(**opts: Any) -> None:
    question, opts["input_path"] = _resolve_positional_args(opts["probe_path"], opts.pop("args"))
    opts["question"] = question
    level = logging.DEBUG if opts.get("verbose") else logging.INFO
    logging.basicConfig(level=level, format="%(message)s")
    ok = anyio.run(_run_rank, opts)
    sys.exit(0 if (ok or not opts["strict"]) else 1)


def _invoke(kind: str, **opts: Any) -> None:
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
