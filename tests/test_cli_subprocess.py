"""BrokenPipeError and SIGINT need a real OS pipe and a real signal delivery
— click.testing.CliRunner can't simulate either, so these run the actual
console-script-equivalent (`python -m jephos.cli.main`) in a subprocess.
"""

from __future__ import annotations

import json
import signal
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).parent.parent


def _write_probe(tmp_path: Path) -> Path:
    path = tmp_path / "probe.json"
    path.write_text(json.dumps({"name": "is_safe", "version": 1, "type": "noul", "instructions": "Is this safe?"}))
    return path


def _write_replay_fixture(tmp_path: Path, n: int) -> Path:
    from jephos.schema import NoulA, NoulQ, answer_to_wire, digest

    fixture_path = tmp_path / "fixture.jsonl"
    with open(fixture_path, "w") as f:
        for i in range(n):
            question = NoulQ(instructions={"question": "Is this safe?", "item": f"item {i}"})
            f.write(
                json.dumps(
                    {
                        "question_digest": digest(question),
                        "model": "jev-test",
                        "request_id": f"req-{i}",
                        "answer": answer_to_wire(NoulA(noul=0.9)),
                        "input_tokens": 1,
                        "output_tokens": 1,
                    }
                )
                + "\n"
            )
    return fixture_path


@pytest.mark.skipif(sys.platform == "win32", reason="SIGPIPE/SIGINT semantics are POSIX-specific")
def test_broken_pipe_exits_clean_with_no_traceback(tmp_path):
    probe_path = _write_probe(tmp_path)
    fixture_path = _write_replay_fixture(tmp_path, 20)
    stdin_text = "\n".join(f"item {i}" for i in range(20)) + "\n"

    jephos_proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "jephos.cli.main",
            "filter",
            "--probe",
            str(probe_path),
            "--backend",
            "replay",
            "--replay-fixture",
            str(fixture_path),
            "--pack-size",
            "1",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=REPO_ROOT,
    )
    # Write (and close) stdin before asking `head` to read: `head` and
    # jephos_proc.communicate() both block on I/O, so the write has to
    # happen first in this single-threaded test or nothing ever unblocks —
    # jephos_proc can't produce a line for `head` to read until it has
    # input, and nothing here provides that input concurrently.
    jephos_proc.stdin.write(stdin_text)
    jephos_proc.stdin.close()
    head_proc = subprocess.run(["head", "-1"], stdin=jephos_proc.stdout, capture_output=True, text=True)
    jephos_proc.stdout.close()
    _, stderr = jephos_proc.communicate(timeout=10)

    assert head_proc.returncode == 0
    assert head_proc.stdout.strip() != ""
    assert "Traceback" not in stderr


@pytest.mark.skipif(sys.platform == "win32", reason="SIGPIPE/SIGINT semantics are POSIX-specific")
def test_sigint_exits_cleanly_with_no_task_group_traceback(tmp_path):
    probe_path = _write_probe(tmp_path)
    fixture_path = _write_replay_fixture(tmp_path, 200)
    stdin_text = "\n".join(f"item {i}" for i in range(200)) + "\n"

    proc = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "jephos.cli.main",
            "filter",
            "--probe",
            str(probe_path),
            "--backend",
            "replay",
            "--replay-fixture",
            str(fixture_path),
            "--pack-size",
            "1",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        cwd=REPO_ROOT,
    )
    proc.stdin.write(stdin_text)
    proc.stdin.close()
    # Don't guess how long interpreter/import startup takes before the
    # SIGINT watcher is installed (a fixed sleep raced subprocess startup
    # under load and made this test flaky) — block until the first result
    # actually appears on stdout instead. Since _run_stream only starts
    # once _run_with_sigint's watcher has confirmed it is listening (see
    # the `watcher_ready` anyio.Event in main.py), any output at all is
    # proof the signal handler is already armed.
    proc.stdout.readline()
    proc.send_signal(signal.SIGINT)
    stdout, stderr = proc.communicate(timeout=10)

    assert proc.returncode == 130
    assert "Traceback" not in stderr
    assert "ExceptionGroup" not in stderr
