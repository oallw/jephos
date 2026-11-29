"""`run.py report --check` comparing the committed figures with a fresh drawing (bench/report/report.py, bench/run.py).

Offline and fast: the drawing is faked. The real drawing (about 5 s) runs only with JEPHOS_BENCH_DRAW_FIGURES=1.
"""

import importlib
import os
import shutil
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(BENCH))

import suite  # noqa: E402

suite.add_to_sys_path()

import paths  # noqa: E402
import report  # noqa: E402
import run  # noqa: E402


def write(directory: Path, files: dict[str, bytes]) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    for name, body in files.items():
        (directory / name).write_bytes(body)


def test_drift_lists_changed_and_uncommitted_pngs_by_name(tmp_path):
    write(tmp_path / "committed", {"a.png": b"same", "b.png": b"old", "gone.png": b"x", "notes.txt": b"1"})
    write(tmp_path / "drawn", {"a.png": b"same", "b.png": b"new", "c.png": b"extra", "notes.txt": b"2"})
    assert report.figure_drift(tmp_path / "drawn", tmp_path / "committed") == (["b.png"], ["c.png"])


def test_check_passes_when_every_drawing_matches(tmp_path):
    write(tmp_path / "committed", {"a.png": b"A", "b.png": b"B"})

    def draw(out: Path) -> int:
        write(out, {"a.png": b"A", "b.png": b"B"})
        return 0

    assert report.figure_check(draw, tmp_path / "committed") == (
        ["(f) every figure matches a fresh drawing from the results"],
        False,
    )


def test_check_fails_and_names_stale_and_missing_figures(tmp_path):
    write(tmp_path / "figures", {"a.png": b"A", "b.png": b"B"})

    def draw(out: Path) -> int:
        write(out, {"a.png": b"A", "b.png": b"B2", "c.png": b"C"})
        return 0

    assert report.figure_check(draw, tmp_path / "figures") == (
        [
            "(f) figures that differ from a fresh drawing of the results (run `run.py report --write`):",
            "    stale: b.png",
            "    missing from figures/: c.png",
        ],
        True,
    )


def test_check_fails_when_drawing_fails_or_draws_nothing(tmp_path):
    assert report.figure_check(lambda out: 3, tmp_path) == (["(f) drawing the figures failed (exit code 3)"], True)
    assert report.figure_check(lambda out: 0, tmp_path) == (["(f) drawing the figures wrote no PNG"], True)


def test_drawing_happens_in_a_directory_that_is_removed_afterwards(tmp_path):
    seen = []

    def draw(out: Path) -> int:
        seen.append(out)
        write(out, {"a.png": b"A"})
        return 0

    report.figure_check(draw, tmp_path)
    assert len(seen) == 1
    assert seen[0] != paths.COMMITTED_FIGURES
    assert not seen[0].exists()


def test_figures_directory_follows_the_environment_but_the_committed_one_does_not(monkeypatch, tmp_path):
    monkeypatch.setenv("JEPHOS_BENCH_FIGURES", str(tmp_path))
    try:
        reloaded = importlib.reload(paths)
        assert tmp_path == reloaded.FIGURES
        assert reloaded.COMMITTED_FIGURES == BENCH / "figures"
    finally:
        monkeypatch.undo()
        importlib.reload(paths)
    assert paths.FIGURES == BENCH / "figures"


@pytest.mark.parametrize(
    ("argv", "draws"),
    [
        (["report", "--check"], True),
        (["report", "--check", "--no-figures"], False),
        (["report", "--check", "--results", "COPY"], False),
    ],
)
def test_check_command_passes_the_drawing_unless_skipped(monkeypatch, tmp_path, argv, draws):
    calls = []
    monkeypatch.setattr(report, "check", lambda page, draw=None: calls.append((page, draw)) or 0)
    monkeypatch.setattr(report, "use_results", lambda path: None)
    assert run.main([str(tmp_path) if a == "COPY" else a for a in argv]) == 0
    assert calls == [(report.PAGE, run.draw_figures if draws else None)]


def test_no_figures_without_check_is_refused():
    with pytest.raises(SystemExit, match="--no-figures goes with --check"):
        run.main(["report", "--write", "--no-figures"])


def test_draw_figures_sends_the_figures_to_the_directory_and_reads_the_committed_results(monkeypatch, tmp_path):
    seen = {}

    class Done:
        returncode = 0
        stdout = b""
        stderr = b""

    def fake_run(cmd, env, cwd, capture_output):
        seen.update(cmd=cmd, env=env, capture_output=capture_output)
        return Done()

    monkeypatch.setenv("JEPHOS_BENCH_RESULTS", "bench/.smoke/results")
    monkeypatch.setattr(run.subprocess, "run", fake_run)
    assert run.draw_figures(tmp_path) == 0
    assert seen["cmd"][1] == str(BENCH / "report" / "plots.py")
    assert seen["env"]["JEPHOS_BENCH_FIGURES"] == str(tmp_path)
    assert "JEPHOS_BENCH_RESULTS" not in seen["env"]
    assert seen["capture_output"] is True

    monkeypatch.setenv("JEPHOS_BENCH_FIGURES", "/somewhere/else")
    assert run.draw_figures() == 0
    assert "JEPHOS_BENCH_FIGURES" not in seen["env"]
    assert seen["capture_output"] is False


@pytest.mark.skipif(
    not os.environ.get("JEPHOS_BENCH_DRAW_FIGURES"), reason="draws every figure (about 5 s); set JEPHOS_BENCH_DRAW_FIGURES=1"
)
def test_committed_figures_match_a_fresh_drawing_twice():
    pytest.importorskip("altair", reason="needs the bench dependency group (uv sync --group bench)")
    for _ in range(2):
        assert report.figure_check(run.draw_figures) == (["(f) every figure matches a fresh drawing from the results"], False)


def test_check_exit_code_follows_the_figure_comparison(capsys):
    def stale(out: Path) -> int:
        write(out, {"filter.png": b"x"})
        return 0

    def fresh(out: Path) -> int:
        for png in paths.COMMITTED_FIGURES.glob("*.png"):
            shutil.copy(png, out / png.name)
        return 0

    assert report.check(report.PAGE, draw=stale) == 1
    assert "    stale: filter.png" in capsys.readouterr().out.splitlines()
    assert report.check(report.PAGE, draw=fresh) == 0
    assert "(f) every figure matches a fresh drawing from the results" in capsys.readouterr().out.splitlines()
