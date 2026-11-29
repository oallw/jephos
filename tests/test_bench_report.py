"""Generated blocks in bench/RESULTS.md and the checks on its prose (bench/report/blocks.py). Offline, no result files."""

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench" / "report"))

import blocks  # noqa: E402

PAGE = """# Title

## Contents

<!-- generated: contents -->

old list

<!-- /generated: contents -->

## 1. Intro

Prose with 0.957 and 16x, kept byte for byte.  Two spaces stay.

<!-- generated: numbers -->

| a | b |
|---|---|
| 1 | 2 |

<!-- /generated: numbers -->

Closing prose, see section 1.
"""


def test_parse_finds_blocks_in_order():
    assert [b.name for b in blocks.parse(PAGE)] == ["contents", "numbers"]


def test_inject_replaces_only_the_blocks():
    out = blocks.inject(PAGE, {"contents": "- [x](#x)", "numbers": "| a |\n|---|\n| 9 |"})
    assert out == PAGE.replace("old list", "- [x](#x)").replace("| a | b |\n|---|---|\n| 1 | 2 |", "| a |\n|---|\n| 9 |")


def test_inject_is_idempotent_and_keeps_an_unchanged_page_identical():
    bodies = {"contents": "old list", "numbers": "| a | b |\n|---|---|\n| 1 | 2 |"}
    assert blocks.inject(PAGE, bodies) == PAGE
    once = blocks.inject(PAGE, {"contents": "new", "numbers": "| x |"})
    assert blocks.inject(once, {"contents": "new", "numbers": "| x |"}) == once


def test_inject_keeps_windows_line_endings():
    crlf = PAGE.replace("\n", "\r\n")
    out = blocks.inject(crlf, {"contents": "a\nb", "numbers": "| 1 |"})
    assert "\r\n<!-- generated: contents -->\r\n\r\na\r\nb\r\n\r\n<!-- /generated: contents -->\r\n" in out
    assert out.count("\r\n") == out.count("\n")
    assert out.split("<!-- /generated: numbers -->")[1] == crlf.split("<!-- /generated: numbers -->")[1]


def test_inner_ignores_line_endings_and_marker_spacing():
    crlf = PAGE.replace("\n", "\r\n")
    assert [blocks.inner(crlf, b) for b in blocks.parse(crlf)] == ["old list", "| a | b |\n|---|---|\n| 1 | 2 |"]


@pytest.mark.parametrize(
    ("page", "message"),
    [
        ("<!-- generated: a -->\n", "'a' (line 1) is never closed"),
        ("<!-- /generated: a -->\n", "closing marker for 'a' at line 1 has no opening marker"),
        ("<!-- generated: a -->\n<!-- generated: b -->\n", "'a' (line 1) is not closed before 'b' opens"),
        ("<!-- generated: a -->\n<!-- /generated: b -->\n", "'a' (line 1) is closed as 'b'"),
        ("<!-- generated: a -->\n<!-- /generated: a -->\n<!-- generated: a -->\n<!-- /generated: a -->\n", "'a' appears twice"),
        ("<!-- generated: Bad_Name -->\n", "malformed marker at line 1"),
    ],
)
def test_parse_rejects_bad_markers(page, message):
    with pytest.raises(blocks.BlockError, match=message.replace("(", r"\(").replace(")", r"\)")):
        blocks.parse(page)


def test_inject_rejects_a_marker_without_builder_and_a_builder_without_marker():
    with pytest.raises(blocks.BlockError, match="marker with no builder: numbers; builder with no marker: extra"):
        blocks.inject(PAGE, {"contents": "", "extra": ""})


@pytest.mark.parametrize(
    ("heading", "slug"),
    [
        (
            "4.1 `filter`: does packing questions into fewer requests change the answers?",
            "41-filter-does-packing-questions-into-fewer-requests-change-the-answers",
        ),
        ("3.2 liquid/d1.2-ultra", "32-liquidd12-ultra"),
        ("4.8.5 Does the wording of the question matter? (group)", "485-does-the-wording-of-the-question-matter-group"),
        ("2.3 Metrics, the brute force and the tolerance", "23-metrics-the-brute-force-and-the-tolerance"),
        ("snake_case and-hyphen", "snake_case-and-hyphen"),
    ],
)
def test_anchor_follows_github(heading, slug):
    assert blocks.anchor(heading) == slug


def test_contents_nests_skips_itself_and_code_and_numbers_repeats():
    page = (
        "# T\n\n## Contents\n\n## 1. A `x`\n\n### 1.1 B\n\n```\n## not a heading\n```\n\n#### 1.1.1 C?\n\n## Notes\n\n### Notes\n"
    )
    assert blocks.contents(page) == (
        "- [1. A x](#1-a-x)\n  - [1.1 B](#11-b)\n    - [1.1.1 C?](#111-c)\n- [Notes](#notes)\n  - [Notes](#notes-1)"
    )


def test_cross_references_name_existing_sections():
    page = (
        "## 1. One\n\n### 1.1 Sub\n\n## 2. Two\n\n"
        "See section 1.1, sections 1 to 2, Section 2 and sections 1.1, 3.4 and 2. Also section 9.\n\n"
        "<!-- generated: t -->\n\nsection 7 inside a block\n\n<!-- /generated: t -->\n\n`section 8` in code\n"
    )
    assert [(h, n) for h, _, n in blocks.bad_xrefs(page)] == [("2. Two", "3.4"), ("2. Two", "9")]


def test_numbers_skips_identifiers_and_versions():
    line = (
        "jev-1.14.0 and d1.2-ultra on CLINC150 with nDCG@10, SHA-256: 0.957, 1,200 pairs, 16x, -0.012, +0.044, 48% and $0.0141."
    )
    assert [m[0] for m in blocks.numbers(line)] == ["0.957", "1,200", "16x", "-0.012", "+0.044", "48%", "0.0141"]


def test_unmatched_numbers_rounds_to_the_written_precision_and_skips_blocks_code_and_sources():
    page = (
        "## 1. Results\n\n"
        "AUROC 0.96 and 95.7% kept, 1,200 pairs, 16x fewer, 0.81 lost, 13 points, `0.123` in code, section 4.1.\n\n"
        "![a figure with 0.5](figures/x.png)\n\n"
        "<!-- generated: t -->\n\n| 0.999 |\n\n<!-- /generated: t -->\n\n"
        "Sources:\n\n- **Set:** paper, EMNLP 2020.\n"
    )
    pool = blocks.number_pool([0.9572, 1200.0, 13.4])
    assert [(h, n) for h, n, _ in blocks.unmatched_numbers(page, pool)] == [
        ("1. Results", "16x"),
        ("1. Results", "0.81"),
        ("1. Results", "13"),
    ]


def test_committed_page_matches_the_builders_and_results():
    bench = Path(__file__).resolve().parents[1] / "bench"
    sys.path[:0] = [str(bench / "lib"), str(bench / "report")]
    import report

    page = report.read(bench / "RESULTS.md")
    assert report.render(page) == page


@pytest.fixture
def report_on(tmp_path, monkeypatch):
    """The report module reading results from an empty directory the test fills."""
    bench = Path(__file__).resolve().parents[1] / "bench"
    sys.path[:0] = [str(bench / "lib"), str(bench / "report")]
    import report

    (tmp_path / "runs").mkdir()
    monkeypatch.setattr(report, "RESULTS", tmp_path)
    return report


def write_run(results: Path, name: str, data: dict) -> None:
    (results / "runs" / name).write_text(json.dumps(data))


def test_label_order_shows_the_repeat_then_each_shuffle_and_a_failed_run(report_on):
    comparison = {
        "n_both_answered": 20,
        "same_pick": 0.9,
        "n_in_scope": 16,
        "accuracy_a": 0.875,
        "accuracy_b": 0.8125,
        "accuracy_b_minus_a_mean_ci95": [-0.0625, -0.1875, 0.0],
        "only_a_right": 1,
        "only_b_right": 0,
        "mcnemar_exact_p": 1.0,
    }
    write_run(
        report_on.RESULTS,
        "label-order.m.seed3.json",
        {
            "model": "m",
            "seed": 3,
            "n_items": 20,
            "n_in_scope": 16,
            "shuffles": 2,
            "comparisons": {
                "orig_b_vs_orig_a": comparison
                | {"same_pick": 1.0, "accuracy_b": 0.875, "accuracy_b_minus_a_mean_ci95": [0, 0, 0], "only_a_right": 0},
                "shuffle_1_vs_orig_a": comparison,
            },
            "errors": {"shuffle_2": "ExceptionGroup: unhandled errors in a TaskGroup (1 sub-exception)"},
        },
    )
    assert report_on.label_order() == (
        "| Model | Seed | Utterances (in scope) | Run | Same pick as the original order | Accuracy: original → run"
        " | Difference [95%] | Only original / only run right | p |\n"
        "|---|---|---|---|---|---|---|---|---|\n"
        "| m | 3 | 20 (16) | repeat of the original order | 100.0% (0 of 20 changed) | 0.875 → 0.875"
        " | +0.000 [+0.000, +0.000] | 0 / 0 | 1.000 |\n"
        "| m | 3 | 20 (16) | shuffle 1 | 90.0% (2 of 20 changed) | 0.875 → 0.812 | -0.062 [-0.188, +0.000] | 1 / 0 | 1.000 |\n"
        "| m | 3 | 20 (16) | shuffle 2 | failed, see errors | - | - | - | - |"
    )


def test_rank_order_reads_only_the_order_runs_and_shows_a_failed_shuffle(report_on):
    def variant(ndcg, diff=None, top1=None):
        v = {"ndcg10": ndcg, "queries_ranked": 10}
        if diff is not None:
            v |= {"ndcg10_minus_unshuffled_choice_mean_ci95": diff, "top1_agrees_with_unshuffled_choice": top1}
        return v

    write_run(
        report_on.RESULTS,
        "scifact-rank-order.m.seed11.json",
        {
            "model": "m",
            "seed": 11,
            "n_queries": 10,
            "repeats": 1,
            "shuffles": 2,
            "by_n": {
                "100": {
                    "variants": {
                        "one_choice_over_n": variant(0.75),
                        "one_choice_repeat_1": variant(0.75, [0.0, 0.0, 0.0], 1.0),
                        "one_choice_shuffled_1": variant(0.7, [-0.05, -0.1, -0.01], 0.8),
                    }
                }
            },
            "errors": {"n100.one_choice_shuffled_2": "ExceptionGroup: unhandled errors in a TaskGroup (2 sub-exceptions)"},
        },
    )
    # an older scifact-rank run with shuffles: the rank-shuffles table's data, not this one's
    write_run(
        report_on.RESULTS,
        "scifact-rank.m.seed11.json",
        {"model": "m", "seed": 11, "n_queries": 50, "by_n": {"100": {"variants": {"one_choice_over_n": variant(0.5)}}}},
    )
    assert report_on.rank_order() == (
        "| Model | Seed | Claims | Run | Same top pick as the original order | nDCG@10: original → run | Change [95%] |\n"
        "|---|---|---|---|---|---|---|\n"
        "| m | 11 | 10 | repeat of the identical question | 100% (0 of 10 changed) | 0.750 → 0.750 | +0.000 [+0.000, +0.000] |\n"
        "| m | 11 | 10 | shuffle 1 | 80% (2 of 10 changed) | 0.750 → 0.700 | -0.050 [-0.100, -0.010] |\n"
        "| m | 11 | 10 | shuffle 2 | failed, see errors | - | - |"
    )
