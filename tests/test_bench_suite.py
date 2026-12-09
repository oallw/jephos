"""The benchmark registry (bench/suite.py) against the scripts it runs and the results they committed. Offline and fast."""

import gzip
import importlib
import json
import os
import sys
from pathlib import Path

import pytest

BENCH = Path(__file__).resolve().parents[1] / "bench"
sys.path.insert(0, str(BENCH))

import suite  # noqa: E402

suite.add_to_sys_path()

for module in ("sklearn", "datasets", "fastembed", "rank_bm25", "altair"):
    pytest.importorskip(module, reason="needs the bench dependency group (uv sync --group bench)")

import run  # noqa: E402
import runs  # noqa: E402

RESULTS = BENCH / "results"
SCRIPT_MODULES = sorted({Path(b.script).stem for b in suite.SUITE})


def load_module(stem: str):
    saved = dict(os.environ)
    try:
        return importlib.import_module(stem)
    finally:  # paired_label sets the Hugging Face offline switches at import
        os.environ.clear()
        os.environ.update(saved)


def parse(bench: suite.Benchmark, args: list[str]):
    return load_module(Path(bench.script).stem).build_parser().parse_args(args)


@pytest.mark.parametrize("stem", SCRIPT_MODULES)
def test_every_script_imports_and_has_a_parser(stem):
    assert callable(load_module(stem).build_parser)


@pytest.mark.parametrize("bench", suite.SUITE, ids=lambda b: b.name)
def test_description_is_the_scripts_docstring_line(bench):
    assert bench.description == load_module(Path(bench.script).stem).__doc__.splitlines()[0]


@pytest.mark.parametrize(("bench", "tier"), [(b, t) for b in suite.SUITE for t in b.tiers], ids=lambda x: getattr(x, "name", x))
def test_tier_args_parse(bench, tier):
    parse(bench, list(bench.tiers[tier].args))


@pytest.mark.parametrize("bench", [b for b in suite.SUITE if b.limit], ids=lambda b: b.name)
def test_limit_args_parse_at_smoke_size_and_at_the_minimum(bench):
    reference = list(bench.tiers["reference"].args)
    for n in (bench.limit.smoke, bench.limit.minimum, 1):
        extra, _ = suite.limit_args(bench, n)
        parse(bench, reference + extra)


def test_limit_below_the_minimum_is_raised_with_a_warning():
    args, warnings = suite.limit_args(suite.get("filter-fit"), 1)
    assert args == ["--claims", "2", "--fit-claims", "2"]
    assert warnings == ["filter-fit: --limit 1 is below the minimum 2 claims; using it"]


def test_smoke_args_for_dependent_sizes():
    assert suite.limit_args(suite.get("filter-packing"), 4)[0] == ["--claims", "4", "--packs", "5", "--reversed-packs", "5"]
    assert suite.limit_args(suite.get("filter-fit"), 4)[0] == ["--claims", "4", "--fit-claims", "2"]
    assert suite.limit_args(suite.get("group-fit"), 12)[0] == [
        "--intents", "3", "--per-intent", "4", "--anchors", "12", "--max-neighbours", "6",
    ]  # fmt: skip
    assert suite.limit_args(suite.get("match-abtbuy"), 10)[0] == [
        "--left", "10", "--extra", "20", "--ks", "1", "3", "--anchors", "10",
    ]  # fmt: skip


def test_whole_smoke_suite_is_cheap():
    total = sum(suite.limit_cost(b, b.tiers["reference"], b.limit.smoke) or 0 for b in suite.SUITE if b.limit)
    assert total < 0.10


@pytest.mark.parametrize("bench", [b for b in suite.SUITE if b.kind == suite.LIVE], ids=lambda b: b.name)
def test_default_cap_is_the_scripts(bench):
    ns = parse(bench, list(bench.tiers["reference"].args[:1]) if bench.name.startswith("label-estimators") else [])
    assert ns.max_usd == bench.default_max_usd


# Each script's own headline condition, spelled out as in its main(), to check the registry's `primary` rule against.
SCRIPT_HEADLINE = {
    "filter-packing": lambda a: runs.is_primary(a, 120, a.claims),
    "filter-fit": lambda a: runs.is_primary(a, 120, a.claims) and a.fit_claims == 20,
    "label-fit": lambda a: runs.is_primary(a, 600, a.eval) and a.fit == 200,
    "scifact-rank": lambda a: runs.is_primary(a, 50, a.queries),
    "rank-order": lambda a: False,
    "label-order": lambda a: False,
    "group-clinc": lambda a: runs.is_primary(a, 192, a.intents * a.per_intent),
    "group-criteria": lambda a: runs.is_primary(a, 192, a.intents * a.per_intent),
    "group-fit": lambda a: runs.is_primary(a, 192, a.intents * a.per_intent),
    "group-prompts": lambda a: False,
    "match-abtbuy": lambda a: runs.is_primary(a, 100, a.left) and a.extra == 100 and a.dataset == "abt-buy",
    "match-amazon-google": lambda a: runs.is_primary(a, 100, a.left) and a.extra == 100 and a.dataset == "abt-buy",
    "onet-questions": lambda a: runs.is_primary(a, 6, a.docs),
    "when2call-pack": lambda a: runs.is_primary(a, 150, a.tasks),
    "search-newsgroups": lambda a: runs.is_primary(a, 120, a.posts),
    "wording-checks": lambda a: False,
}


@pytest.mark.parametrize(
    ("bench", "tier", "extra"),
    [
        (b, t, extra)
        for b in suite.SUITE
        if b.iterable
        for t in b.tiers
        for extra in ([], ["--seed", "3"], ["--vendor", "openrouter", "--model", "liquid/d1.2-ultra"])
    ],
    ids=lambda x: getattr(x, "name", None) or (" ".join(x) if isinstance(x, list) else x),
)
def test_result_file_matches_runs_out_path(bench, tier, extra):
    ns = parse(bench, [*bench.tiers[tier].args, *extra])
    headline = SCRIPT_HEADLINE[bench.name](ns)
    assert suite.is_headline(bench, ns) == headline
    assert suite.result_file(bench, ns, runs.RESULTS) == runs.out_path(ns, bench.out_bench, headline)
    if not extra:
        assert BENCH / bench.tiers[tier].result == runs.out_path(ns, bench.out_bench, headline)


def test_headline_tiers_write_the_committed_headline_files():
    assert suite.get("filter-packing").tiers["reference"].result == "results/filter-packing.json"
    assert suite.get("group-clinc").tiers["small"].result == "results/runs/group-clinc.jev-1.14.0.seed0.json"
    assert suite.get("match-amazon-google").tiers["reference"].result == "results/runs/match-amazon-google.jev-1.14.0.seed0.json"


def committed(name: str) -> dict:
    return json.loads((RESULTS / name).read_text())


# (benchmark, tier) -> the committed result it reproduces, and what that file records about the arguments.
METADATA = [
    ("filter-packing", "reference", "filter-packing.json", lambda a, d: (d["n_pairs"], a.claims * 10, 1200)),
    (
        "filter-packing",
        "small",
        "runs/filter-packing.perplexity-pplx-decider-v1.2.seed1.json",
        lambda a, d: ((d["seed"], d["n_claims"]), (a.seed, a.claims), (1, 40)),
    ),
    (
        "filter-fit",
        "reference",
        "filter-fit.json",
        lambda a, d: ((d["seed"], d["n_claims"], d["fit_slice_claims"]), (a.seed, a.claims, a.fit_claims), (0, 120, 20)),
    ),
    (
        "filter-fit",
        "small",
        "runs/filter-fit.liquid-d1.2-ultra.seed1.json",
        lambda a, d: ((d["seed"], d["n_claims"], d["fit_slice_claims"]), (a.seed, a.claims, a.fit_claims), (1, 40, 10)),
    ),
    (
        "label-fit",
        "reference",
        "label-fit.json",
        lambda a, d: ((d["fit_slice"], d["eval_items"]), (a.fit, a.eval), (200, 600)),
    ),
    (
        "label-fit",
        "small",
        "runs/label-fit.liquid-d1.2-ultra.seed1.json",
        lambda a, d: ((d["seed"], d["fit_slice"], d["eval_items"]), (a.seed, a.fit, a.eval), (1, 100, 300)),
    ),
    (
        "scifact-rank",
        "reference",
        "scifact-rank.json",
        lambda a, d: (
            (d["n_queries"], sorted(d["by_n"], key=int)),
            (a.queries, [str(n) for n in a.ns]),
            (50, ["10", "50", "100"]),
        ),
    ),
    (
        "scifact-rank",
        "small",
        "runs/scifact-rank.liquid-d1.2-ultra.seed1.json",
        lambda a, d: (
            (d["seed"], d["n_queries"], sorted(d["by_n"], key=int)),
            (a.seed, a.queries, [str(n) for n in a.ns]),
            (1, 25, ["10", "50"]),
        ),
    ),
    (
        "label-order",
        "reference",
        "runs/label-order.jev-1.14.0.seed0.json",
        lambda a, d: (
            (d["seed"], d["n_items"], d["shuffles"], d["pack_size"]),
            (a.seed, a.n, a.shuffles, a.pack_size),
            (0, 300, 2, 25),
        ),
    ),
    ("group-clinc", "reference", "group-clinc.json", lambda a, d: (d["items"], a.intents * a.per_intent, 192)),
    (
        "group-clinc",
        "small",
        "runs/group-clinc.jev-1.14.0.seed0.json",
        lambda a, d: ((d["intents"], d["per_intent"]), (a.intents, a.per_intent), (8, 12)),
    ),
    (
        "group-criteria",
        "reference",
        "group-criteria.json",
        lambda a, d: ((d["items"], d["max_neighbours"]), (a.intents * a.per_intent, a.max_neighbours or 50), (192, 50)),
    ),
    (
        "group-criteria",
        "small",
        "runs/group-criteria.liquid-d1.2-ultra.seed0.json",
        lambda a, d: ((d["items"], d["max_neighbours"]), (a.intents * a.per_intent, a.max_neighbours), (96, 30)),
    ),
    (
        "group-fit",
        "reference",
        "group-fit.json",
        lambda a, d: (
            (d["intents"], d["per_intent"], d["anchors"], d["max_neighbours"], d["tolerance"]),
            (a.intents, a.per_intent, a.anchors, a.max_neighbours or 50, a.tolerance),
            (12, 16, 60, 50, 0.9),
        ),
    ),
    (
        "group-fit",
        "small",
        "runs/group-fit.liquid-d1.2-ultra.seed0.json",
        lambda a, d: (
            (d["intents"], d["per_intent"], d["max_neighbours"]),
            (a.intents, a.per_intent, a.max_neighbours),
            (8, 12, 30),
        ),
    ),
    (
        "group-prompts",
        "reference",
        "runs/group-prompts.jev-1.14.0.seed0.json",
        lambda a, d: (d["items"], a.intents * a.per_intent, 96),
    ),
    (
        "match-abtbuy",
        "reference",
        "match-abtbuy.json",
        lambda a, d: ((d["left"], d["right"]), (a.left, a.left + a.extra), (100, 200)),
    ),
    (
        "match-abtbuy",
        "small",
        "runs/match-abtbuy.liquid-d1.2-ultra.seed0.json",
        lambda a, d: ((d["left"], d["right"]), (a.left, a.left + a.extra), (60, 100)),
    ),
    (
        "match-amazon-google",
        "reference",
        "runs/match-amazon-google.jev-1.14.0.seed0.json",
        lambda a, d: (
            (d["left"], d["right"], d["all_pairs_run"]),
            (a.left, a.left + a.extra, not a.skip_all_pairs),
            (100, 1100, False),
        ),
    ),
    (
        "match-amazon-google",
        "small",
        "runs/match-amazon-google-small.liquid-d1.2-ultra.seed0.json",
        lambda a, d: (
            (d["left"], d["right"], d["all_pairs_run"]),
            (a.left, a.left + a.extra, not a.skip_all_pairs),
            (60, 200, True),
        ),
    ),
    (
        "onet-questions",
        "reference",
        "onet-questions.json",
        lambda a, d: ((d["documents"], d["repeat_documents"]), (a.docs, a.repeat_docs), (6, 3)),
    ),
    (
        "onet-questions",
        "small",
        "runs/onet-questions.liquid-d1.2-ultra.seed0.json",
        lambda a, d: ((d["documents"], d["repeat_documents"]), (a.docs, a.repeat_docs), (3, 1)),
    ),
    ("when2call-pack", "reference", "when2call-pack.json", lambda a, d: (d["tasks"], a.tasks, 150)),
    ("when2call-pack", "small", "runs/when2call-pack.liquid-d1.2-ultra.seed0.json", lambda a, d: (d["tasks"], a.tasks, 60)),
    (
        "search-newsgroups",
        "reference",
        "search-newsgroups.json",
        lambda a, d: ((d["posts"], d["fit_posts"]), (a.posts, a.fit_posts), (120, 40)),
    ),
    (
        "clinc150-choice",
        "reference",
        "clinc150-choice.json",
        lambda a, d: (
            (d["n_test_requested"], d["n_cal_answered"], d["cal_source"]),
            (a.test, a.cal, a.cal_source),
            (5100, 400, "test"),
        ),
    ),
    ("clinc150-reshape", "reference", "clinc150-reshape.json", lambda a, d: (d["n_items"], a.n, 2000)),
    (
        "clinc150-shortlist",
        "reference",
        "clinc150-shortlist.json",
        lambda a, d: ((d["n_test"], d["n_cal"]), (a.test, a.cal), (5100, 400)),
    ),
    (
        "group-clustering",
        "reference",
        "group-clustering.json",
        lambda a, d: ((d["shuffled_orders"], d["same_above"]), (a.orders, a.same_above), (10, 0.5)),
    ),
    (
        "group-fit-offline",
        "reference",
        "group-fit-offline.json",
        lambda a, d: ([len(rows) for rows in d.values()], [len(a.seeds)] * 8, [5] * 8),
    ),
    (
        "group-composition-offline",
        "reference",
        "group-composition-offline.json",
        lambda a, d: (len(d), 8, 8),
    ),
    ("minimize-sim", "reference", "minimize-sim.json", lambda a, d: (d["trials"], a.trials, 50)),
    ("search-sim", "reference", "search-sim.json", lambda a, d: (d["items"], a.items, 400)),
]


@pytest.mark.parametrize(("name", "tier", "file", "check"), METADATA, ids=[f"{m[0]}-{m[1]}" for m in METADATA])
def test_tier_args_agree_with_the_committed_result(name, tier, file, check):
    bench = suite.get(name)
    recorded, from_args, expected = check(parse(bench, list(bench.tiers[tier].args)), committed(file))
    assert recorded == from_args == expected


def test_filter_packing_reference_has_no_reversed_runs_and_small_has_them():
    bench = suite.get("filter-packing")
    reference = parse(bench, list(bench.tiers["reference"].args))
    small = parse(bench, list(bench.tiers["small"].args))
    assert list(committed("filter-packing.json")["runs"]) == ["pack_1_run_a", "pack_1_run_b", "pack_5", "pack_25", "pack_100"]
    assert reference.reversed_packs == []
    assert list(committed("runs/filter-packing.perplexity-pplx-decider-v1.2.seed1.json")["runs"])[-2:] == [
        "pack_25_reversed",
        "pack_100_reversed",
    ]
    assert small.reversed_packs == [25, 100]


def test_costs_come_from_the_named_results():
    assert committed("filter-fit.json")["spent_usd_estimate"] == suite.get("filter-fit").tiers["reference"].est_usd == 0.0555
    assert committed("runs/group-fit.liquid-d1.2-ultra.seed0.json")["spent_usd_estimate"] == 0.0076
    assert suite.get("group-fit").tiers["small"].est_usd == 0.0076
    assert committed("runs/label-order.jev-1.14.0.seed0.json")["spent_usd_estimate"] == 0.0594
    assert suite.get("label-order").tiers["reference"].est_usd == 0.0594
    jev_rank = committed("runs/scifact-rank-order.jev-1.14.0.seed11.json")
    assert (jev_rank["n_queries"], jev_rank["repeats"], jev_rank["shuffles"], jev_rank["spent_usd_estimate"]) == (
        20,
        1,
        1,
        0.0594,
    )
    assert suite.get("rank-order").tiers["reference"].est_usd == 0.2475  # 3 runs of 20 claims scaled to 5 runs of 50
    pplx = committed("runs/filter-packing.perplexity-pplx-decider-v1.2.seed1.json")
    assert (
        round(pplx["spent_usd_estimate"] * 0.042 / pplx["price_per_mtok"], 4)
        == suite.get("filter-packing").tiers["small"].est_usd
    )


def test_requirements_name_registered_benchmarks_in_order():
    order = suite.order([b.name for b in suite.SUITE])
    for bench in suite.SUITE:
        for req in bench.requires:
            assert order.index(req.bench) < order.index(bench.name)
    assert {r.bench for r in suite.get("paired-label").requires} == {
        "clinc150-choice",
        "clinc150-reshape",
        "clinc150-shortlist",
        "label-estimators",
    }


def options(**kw):
    base = dict(
        tier="reference", iterations=1, limit=None, smoke=False, vendor=None, model=None, price=None, max_usd=None,
        force=False, extra=(),
    )  # fmt: skip
    return run.Options(**{**base, **kw})


def test_iterations_use_consecutive_seeds_and_their_own_files(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "results_root", lambda opts: tmp_path)
    steps = run.plan_steps(["when2call-pack"], options(tier="small", iterations=3), skip_jev_only=False)
    assert [s.seed for s in steps] == [0, 1, 2]
    assert [s.target for s in steps] == [
        tmp_path / "runs" / "when2call-pack.jev-1.14.0.seed0.json",
        tmp_path / "runs" / "when2call-pack.jev-1.14.0.seed1.json",
        tmp_path / "runs" / "when2call-pack.jev-1.14.0.seed2.json",
    ]
    assert steps[2].args == ["--tasks", "60", "--seed", "2"]


def test_iterations_start_at_the_tier_seed_or_the_given_one(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "results_root", lambda opts: tmp_path)
    steps = run.plan_steps(["filter-packing"], options(tier="small", iterations=2), skip_jev_only=False)
    assert [s.seed for s in steps] == [1, 2]
    steps = run.plan_steps(["filter-packing"], options(tier="small", iterations=2, extra=("--seed", "20")), skip_jev_only=False)
    assert [s.seed for s in steps] == [20, 21]


def test_the_reference_iteration_zero_is_the_headline_file(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "results_root", lambda opts: tmp_path)
    steps = run.plan_steps(["when2call-pack"], options(iterations=2), skip_jev_only=False)
    assert [s.target for s in steps] == [
        tmp_path / "when2call-pack.json",
        tmp_path / "runs" / "when2call-pack.jev-1.14.0.seed1.json",
    ]


def test_existing_results_are_skipped_unless_forced(tmp_path, monkeypatch):
    monkeypatch.setattr(run, "results_root", lambda opts: tmp_path)
    (tmp_path / "runs").mkdir()
    (tmp_path / "runs" / "when2call-pack.jev-1.14.0.seed1.json").write_text("{}")
    steps = run.plan_steps(["when2call-pack"], options(tier="small", iterations=3), skip_jev_only=False)
    assert [s.skip is None for s in steps] == [True, False, True]
    forced = run.plan_steps(["when2call-pack"], options(tier="small", iterations=3, force=True), skip_jev_only=False)
    assert [s.skip for s in forced] == [None, None, None]


def test_committed_headlines_are_never_overwritten_by_default():
    steps = run.plan_steps(["filter-packing"], options(), skip_jev_only=False)
    assert steps[0].target == RESULTS / "filter-packing.json"
    assert steps[0].skip == "bench/results/filter-packing.json exists (--force to overwrite)"


def test_fixed_file_benchmarks_reject_iterations():
    with pytest.raises(SystemExit, match="no independent iterations"):
        run.plan_steps(["scaling"], options(iterations=2), skip_jev_only=False)


def test_jev_only_benchmarks_refuse_another_model():
    with pytest.raises(SystemExit, match="Jev"):
        run.plan_steps(["clinc150-choice"], options(model="acme/x", vendor="openrouter"), skip_jev_only=False)
    assert run.plan_steps(["clinc150-choice"], options(model="acme/x", vendor="openrouter"), skip_jev_only=True) == []


def test_a_dependent_run_reports_its_missing_prerequisite():
    steps = run.plan_steps(["filter-fit"], options(tier="small", vendor="openrouter", model="acme/x"), skip_jev_only=False)
    assert steps[0].missing == [
        "bench/results/runs/filter-packing.acme-x.seed1.json (run.py run filter-packing with the same model, seed and size)"
    ]
    planned = run.plan_steps(
        ["filter-packing", "filter-fit"], options(tier="small", vendor="openrouter", model="acme/x"), skip_jev_only=False
    )
    assert [s.missing for s in planned] == [[], []]


def test_smoke_runs_write_outside_bench_results():
    opts = options(smoke=True)
    steps = run.plan_steps([b.name for b in suite.SUITE if b.in_all], opts, skip_jev_only=True)
    assert steps
    for step in steps:
        assert step.target is not None
        assert step.target.is_relative_to(BENCH / ".smoke")
        env = run.env_for(opts, step.bench)
        assert env["JEPHOS_BENCH_RESULTS"] == "bench/.smoke/results"
        if step.bench.kind == suite.LIVE:
            assert env["JEPHOS_BENCH_CACHE"] == "bench/.smoke/cache"


def test_smoke_paths_and_the_report_ignore_each_other(monkeypatch):
    monkeypatch.setenv("JEPHOS_BENCH_RESULTS", str(BENCH / ".smoke" / "results"))
    monkeypatch.setenv("JEPHOS_BENCH_CACHE", str(BENCH / ".smoke" / "cache"))
    import iterations
    import pareto_data
    import paths

    try:
        assert importlib.reload(paths).RESULTS == BENCH / ".smoke" / "results"
        assert paths.CACHE == BENCH / ".smoke" / "cache"
        assert importlib.reload(pareto_data).RESULTS == BENCH / "results"
        assert importlib.reload(iterations).RESULTS == BENCH / "results"
    finally:
        monkeypatch.undo()
        importlib.reload(paths)
        importlib.reload(pareto_data)
        importlib.reload(iterations)


def test_iteration_summary_counts_distinct_seeds():
    import iterations

    rows = {(r["bench"], r["model"], r["size"][0]): r for r in iterations.summarize()}
    jev = rows[("filter-packing", "jev-1.14.0", 1200)]
    assert jev["seeds"] == [0, 11, 12, 13]
    assert jev["keeps"] == {"5 per request": (4, 4), "25 per request": (4, 4), "100 per request": (4, 4)}
    assert rows[("filter-packing", "liquid/d1.2-ultra", 1200)]["seeds"] == [0, 11, 12]


def test_filter_series_uses_the_packing_sample_its_fit_ran_on():
    import pareto_data

    picked = {model: (packing.get("seed"), packing["n_pairs"]) for model, packing, _ in pareto_data.filter_packing_runs()}
    assert picked == {
        "jev-1.14.0": (None, 1200),
        "d1.2-ultra": (1, 400),
        "pplx-decider-v1.2": (1, 400),
        "subq-snap-1.3": (1, 400),
    }
    groups = {(g["prim"], g["model"]): g["rows"] for g in pareto_data.run_groups()}
    d12 = {r["kind"]: (r["tokens"], r["score"]) for r in groups[("filter", "d1.2-ultra")] if r["kind"] != "reshape"}
    assert d12 == {"brute": (110801, 0.9659), "fitted": (110801, 0.9659)}


def test_sidecars_are_deterministic_and_hold_the_per_item_data(tmp_path):
    result = tmp_path / "filter-packing.x.seed0.json"
    per_item = {"claim": ["1", "1"], "gold": [True, False], "p_yes": {"pack_1_run_a": [0.9, 0.1]}}
    first = runs.write_items(result, per_item).read_bytes()
    assert runs.write_items(result, per_item).read_bytes() == first
    assert runs.items_path(result).name == "filter-packing.x.seed0.items.json.gz"
    assert json.loads(gzip.decompress(first)) == per_item
    assert runs.read_items(result) == per_item


def test_committed_per_item_data_lives_in_sidecars():
    for path in sorted((RESULTS / "runs").glob("filter-packing.*.json")):
        assert "per_item" not in json.loads(path.read_text())
    sidecars = sorted(p.name for p in (RESULTS / "runs").glob("filter-packing.*.items.json.gz"))
    assert len(sidecars) == 16
    assert runs.read_items(RESULTS / "runs" / "filter-packing.jev-1.14.0.seed11.json")["gold"].count(True) == 95
