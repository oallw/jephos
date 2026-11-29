"""The order-effect benchmarks (scifact_rank.py's repeats and Choice-only mode, label_order.py), offline on fake backends."""

import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(BENCH))

import suite  # noqa: E402

suite.add_to_sys_path()

for module in ("datasets", "rank_bm25"):
    pytest.importorskip(module, reason="needs the bench dependency group (uv sync --group bench)")

import label_order  # noqa: E402
import runs  # noqa: E402
import scifact_rank  # noqa: E402
from support import DeterministicBackend  # noqa: E402

from jephos import BackendExecutor, CostCappedBackend  # noqa: E402
from jephos.algorithm import Round  # noqa: E402
from jephos.backend.base import AskResult  # noqa: E402
from jephos.primitives.rank import Rank  # noqa: E402
from jephos.schema import ChoiceA, ChoiceQ, Limits  # noqa: E402

INTENTS = ["a", "b", "c", "d", "e", "f"]


class FirstOptionBackend:
    """Always picks the first option it is shown: a model whose answer is all position bias."""

    def __init__(self, tokens_per_question: int = 10) -> None:
        self.tokens_per_question = tokens_per_question
        self.calls = 0
        self.received = []

    @property
    def limits(self) -> Limits:
        return Limits(max_in_flight=2)

    async def ask(self, state, questions) -> AskResult:
        self.calls += 1
        self.received.append(questions)
        answers = {}
        for name, q in questions.items():
            first = next(iter(q.criteria))
            answers[name] = ChoiceA(choice=first, confidence=0.8, probabilities={k: float(k == first) for k in q.criteria})
        return AskResult(
            answers=answers,
            model="first-option",
            request_id=None,
            input_tokens=self.tokens_per_question * len(questions),
            output_tokens=0,
        )


def test_option_order_is_a_fixed_permutation_per_utterance_and_run():
    assert label_order.option_order(INTENTS, "hi", 0, 0) == ["a", "b", "c", "d", "e", "f"]
    assert label_order.option_order(INTENTS, "hi", 1, 0) == ["f", "c", "e", "b", "d", "a"]
    assert label_order.option_order(INTENTS, "hi", 1, 0) == ["f", "c", "e", "b", "d", "a"]
    assert label_order.option_order(INTENTS, "hi", 2, 0) == ["f", "c", "d", "e", "b", "a"]
    assert label_order.option_order(INTENTS, "bye", 1, 0) == ["b", "c", "a", "d", "f", "e"]
    assert label_order.option_order(INTENTS, "hi", 1, 1) == ["e", "b", "f", "d", "a", "c"]
    assert sorted(label_order.option_order(INTENTS, "yo", 1, 0)) == ["a", "b", "c", "d", "e", "f"]
    assert INTENTS == ["a", "b", "c", "d", "e", "f"]  # the input list is not shuffled in place


def test_rank_candidates_keep_bm25_order_unshuffled_and_permute_per_shuffle():
    q = {"qid": "7", "bm25": ["d1", "d2", "d3", "d4", "d5"]}
    assert scifact_rank.candidates(q, 5, 0, 3) == ["d1", "d2", "d3", "d4", "d5"]
    assert scifact_rank.candidates(q, 5, 1, 3) == ["d1", "d2", "d5", "d3", "d4"]
    assert scifact_rank.candidates(q, 5, 1, 3) == ["d1", "d2", "d5", "d3", "d4"]
    assert scifact_rank.candidates(q, 5, 2, 3) == ["d4", "d3", "d2", "d5", "d1"]


def test_label_order_runs_two_original_orders_then_the_shuffles():
    assert label_order.run_plan(2) == [("orig_a", 0), ("orig_b", 0), ("shuffle_1", 1), ("shuffle_2", 2)]


def test_rank_choice_variants_put_repeats_before_shuffles_and_drop_windows_when_choice_only():
    full = scifact_rank.build_parser().parse_args(["--ns", "100", "--repeats", "1", "--shuffles", "2"])
    assert scifact_rank.choice_variants(full, 100) == [
        ("one_choice_over_n", None, 0),
        ("windowed_choice_cap_50", 50, 0),
        ("one_choice_repeat_1", None, 0),
        ("one_choice_shuffled_1", None, 1),
        ("one_choice_shuffled_2", None, 2),
    ]
    only = scifact_rank.build_parser().parse_args(["--only-choice", "--ns", "100", "--repeats", "2", "--shuffles", "1"])
    assert scifact_rank.choice_variants(only, 100) == [
        ("one_choice_over_n", None, 0),
        ("one_choice_repeat_1", None, 0),
        ("one_choice_repeat_2", None, 0),
        ("one_choice_shuffled_1", None, 1),
    ]


@pytest.mark.anyio
async def test_an_identical_rank_asked_again_reaches_the_backend_again():
    backend = DeterministicBackend()
    executor = BackendExecutor(backend)
    question = ChoiceQ(instructions="Claim: x\nWhich abstract is the strongest evidence for or against this claim?", criteria={})
    first = await Rank(question, top=3).run_async(["doc one", "doc two", "doc three"], executor)
    assert backend.calls == 1
    second = await Rank(question, top=3).run_async(["doc one", "doc two", "doc three"], executor)
    assert backend.calls == 2
    assert backend.received[0] == backend.received[1]
    assert first.head == second.head
    assert executor.totals().cached == 0


@pytest.mark.anyio
async def test_an_identical_label_round_asked_again_reaches_the_backend_again():
    backend = FirstOptionBackend()
    executor = BackendExecutor(backend)
    items = [("hi", "a"), ("bye", "a"), ("yo", "e")]
    await executor.run(Round(label_order.asks_for(items, INTENTS, 0, 0), pack_size=2))
    assert backend.calls == 2
    await executor.run(Round(label_order.asks_for(items, INTENTS, 0, 0), pack_size=2))
    assert backend.calls == 4
    assert backend.received[0] == backend.received[2]


def test_a_shuffled_ask_sends_the_brute_force_question_with_its_options_in_the_permuted_order():
    original, shuffled = label_order.asks_for([("hi", "a")], INTENTS, 0, 0) + label_order.asks_for([("hi", "a")], INTENTS, 1, 0)
    assert original.question.instructions == {"question": "Which intent does this user utterance express?", "item": "hi"}
    assert shuffled.question.instructions == {"question": "Which intent does this user utterance express?", "item": "hi"}
    assert list(original.question.criteria) == ["a", "b", "c", "d", "e", "f"]
    assert list(shuffled.question.criteria) == ["f", "c", "e", "b", "d", "a"]


@pytest.mark.anyio
async def test_label_order_summary_on_a_position_biased_fake():
    backend = FirstOptionBackend()
    items = [("hi", "a"), ("bye", "a"), ("yo", "e"), ("zzz", "oos")]
    measured = await label_order.measure(
        items, INTENTS, BackendExecutor(backend), shuffles=1, seed=0, pack_size=2, price_per_mtok=0.042
    )
    assert backend.calls == 6  # 3 runs of 2 requests: the repeat is asked, not reused
    assert measured["errors"] == {}
    assert measured["picks"] == {
        "orig_a": ["a", "a", "a", "a"],
        "orig_b": ["a", "a", "a", "a"],
        "shuffle_1": ["f", "b", "e", "f"],
    }
    assert measured["runs"]["orig_a"] == {
        "accuracy_in_scope": 0.6667, "answered": 4, "failed": 0, "requests": 2, "input_tokens": 40, "cost_usd": 0.0,
        "wall_time_s": measured["runs"]["orig_a"]["wall_time_s"],
    }  # fmt: skip
    assert measured["runs"]["shuffle_1"]["accuracy_in_scope"] == 0.3333
    assert measured["comparisons"]["orig_b_vs_orig_a"] == {
        "n_both_answered": 4, "same_pick": 1.0, "n_in_scope": 3, "accuracy_a": 0.6667, "accuracy_b": 0.6667,
        "accuracy_b_minus_a_mean_ci95": [0.0, 0.0, 0.0], "only_a_right": 0, "only_b_right": 0, "mcnemar_exact_p": 1.0,
    }  # fmt: skip
    assert measured["comparisons"]["shuffle_1_vs_orig_a"] == {
        "n_both_answered": 4, "same_pick": 0.0, "n_in_scope": 3, "accuracy_a": 0.6667, "accuracy_b": 0.3333,
        "accuracy_b_minus_a_mean_ci95": [-0.3333, -1.0, 1.0], "only_a_right": 2, "only_b_right": 1,
        "mcnemar_exact_p": 1.0,
    }  # fmt: skip


@pytest.mark.anyio
async def test_label_order_keeps_the_runs_before_the_cap_and_records_the_rest():
    # 4 requests of 1,000 tokens at $0.042 per million spend $0.000168, past the cap before the shuffled run starts
    backend = CostCappedBackend(FirstOptionBackend(tokens_per_question=1000), max_usd=0.00015, price_per_mtok=0.042)
    measured = await label_order.measure(
        [("hi", "a"), ("bye", "a")], INTENTS, BackendExecutor(backend), shuffles=2, seed=0, pack_size=1, price_per_mtok=0.042
    )
    assert list(measured["runs"]) == ["orig_a", "orig_b"]
    assert measured["errors"]["shuffle_1"].startswith("FatalBackendError: cost cap $0.0001 reached (spent $0.0002")
    assert measured["errors"]["shuffle_2"].startswith("not run: FatalBackendError: cost cap")
    assert list(measured["comparisons"]) == ["orig_b_vs_orig_a"]


@pytest.mark.anyio
async def test_choice_only_rank_runs_repeats_and_shuffles_and_no_per_pair_run(monkeypatch):
    docs = {f"d{i}": f"Abstract number {i} about topic {i % 3}." for i in range(1, 6)}
    queries = [
        {"qid": "1", "claim": "Topic one claim.", "gold": {"d1"}, "bm25": ["d1", "d2", "d3", "d4", "d5"]},
        {"qid": "2", "claim": "Another claim.", "gold": {"d4", "d5"}, "bm25": ["d5", "d4", "d3", "d2", "d1"]},
    ]
    inner = DeterministicBackend()
    monkeypatch.setattr(scifact_rank, "load", lambda n_queries, n_max, seed: (docs, queries))
    monkeypatch.setattr(scifact_rank, "make_backend", lambda args: CostCappedBackend(inner, max_usd=1.0))
    args = scifact_rank.build_parser().parse_args(
        ["--only-choice", "--ns", "5", "--queries", "2", "--repeats", "1", "--shuffles", "1", "--seed", "11"]
    )
    summary = await scifact_rank.main_async(args, scifact_rank.headline(args))
    assert inner.calls == 6  # 2 claims x (original, repeat, shuffle); no pair judgments
    assert (summary["only_choice"], summary["repeats"], summary["shuffles"]) == (True, 1, 1)
    variants = summary["by_n"]["5"]["variants"]
    assert list(variants) == ["bm25", "one_choice_over_n", "one_choice_repeat_1", "one_choice_shuffled_1"]
    assert all("ndcg10_minus_per_pair_mean_ci95" not in row for row in variants.values())
    assert variants["one_choice_repeat_1"]["ndcg10_minus_unshuffled_choice_mean_ci95"] == [0.0, 0.0, 0.0]
    assert variants["one_choice_repeat_1"]["top1_agrees_with_unshuffled_choice"] == 1.0
    assert "top1_agrees_with_unshuffled_choice" in variants["one_choice_shuffled_1"]
    assert summary["errors"] == {}


def test_choice_only_rank_results_never_pass_for_the_full_benchmark():
    defaults = scifact_rank.build_parser().parse_args(["--only-choice"])
    assert scifact_rank.headline(defaults) is False
    assert scifact_rank.headline(scifact_rank.build_parser().parse_args([])) is True
    assert runs.out_path(defaults, scifact_rank.result_bench(defaults), False) == (
        BENCH / "results" / "runs" / "scifact-rank-order.jev-1.14.0.seed0.json"
    )
    assert suite.get("rank-order").out_bench == scifact_rank.ORDER_BENCH == "scifact-rank-order"
    # the report and iteration summaries find scifact-rank runs with this glob
    assert not Path("scifact-rank-order.jev-1.14.0.seed11.json").match("scifact-rank.*.json")


def test_order_registry_entries_parse_with_the_scripts_parsers():
    rank = scifact_rank.build_parser().parse_args(list(suite.get("rank-order").tiers["reference"].args))
    assert (rank.only_choice, rank.ns, rank.repeats, rank.shuffles, rank.seed, rank.queries) == (True, [100], 1, 3, 11, 50)
    label = label_order.build_parser().parse_args(list(suite.get("label-order").tiers["reference"].args))
    assert (label.n, label.shuffles, label.pack_size, label.seed, label.max_usd) == (300, 2, 25, 0, 0.08)
    smoke, _ = suite.limit_args(suite.get("label-order"), 12)
    assert smoke == ["--n", "12", "--shuffles", "1"]
    assert suite.get("label-order").tiers["small"].args == suite.get("label-order").tiers["reference"].args
