"""The benchmark registry behind bench/run.py: what each benchmark is, how to run it at each tier, and what it needs first.

Pure data plus small helpers; nothing here imports a benchmark module, a dataset library or a backend, so `run.py list` and the
tests can read it cheaply. Paths are relative to bench/.

Tiers:

- `reference`: the arguments that produced the committed headline result on Jev (checked against that file's metadata by
  tests/test_bench_suite.py).
- `small`: the smaller samples the comparison models were run on. A benchmark with no smaller run recorded has no `small` tier
  and falls back to `reference`.

Costs are USD at Jev pricing ($0.042 per million input tokens), taken from the `spent_usd_estimate` of the committed result
named in `cost_source` (a run on another model is converted to that price; its tokenizer may count differently).
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from jephos.backend.vendors import VENDORS

BENCH = Path(__file__).resolve().parent
# Folders that hold importable bench modules; run.py and the tests put each on sys.path so bare `from runs import ...` works.
SEARCH_PATH = tuple(BENCH / d for d in ("lib", "benchmarks", "analysis", "report"))
SMOKE = BENCH / ".smoke"
JEV_MODEL = "jev-1.14.0"
JEV_PRICE_PER_MTOK = 0.042
LIVE, OFFLINE, SIMULATION = "live", "offline", "simulation"


def add_to_sys_path() -> None:
    import sys

    for p in reversed((BENCH, *SEARCH_PATH)):
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))


def slug(model: str) -> str:
    """The model part of a run file name, as runs.out_path builds it."""
    return re.sub(r"[^a-z0-9.]+", "-", model.lower()).strip("-")


@dataclass(frozen=True)
class Tier:
    args: tuple[str, ...]
    result: str | None  # file this tier writes on Jev (seed as in `args`, else 0)
    est_usd: float | None
    cost_source: str | None = None  # committed result the estimate comes from
    note: str = ""


@dataclass(frozen=True)
class Requirement:
    """Something that must exist before a benchmark runs. `same_run`: the named benchmark's result for the same model, seed
    and headline-or-not status (filter-fit reads the filter-packing run it extends); otherwise `paths` (globs allowed,
    `{slug}` is the model) must each match a file."""

    bench: str
    paths: tuple[str, ...] = ()
    same_run: bool = False
    how: str = ""  # the command that produces it, when it is not simply `run.py run <bench>`


@dataclass(frozen=True)
class Limit:
    """How `--limit N` maps onto the script's size arguments, and the size of the reference run in the same unit."""

    smoke: int  # N used by --smoke
    args: Callable[[int], list[str]]
    reference_units: int
    power: float = 1.0  # cost grows as (N / reference_units) ** power
    minimum: int = 1  # smaller N is raised to this, with a warning
    unit: str = "items"


@dataclass(frozen=True)
class Benchmark:
    name: str
    script: str  # path under bench/
    kind: str
    description: str  # first line of the script's docstring
    tiers: dict[str, Tier]
    requires: tuple[Requirement, ...] = ()
    data: str = ""  # what it downloads on first use
    jev_only: bool = False  # takes no --vendor/--model (journaled runs on the Jev backend, or analyses of Jev data)
    out_bench: str | None = None  # name passed to runs.out_path; None: the script writes a fixed file
    # argparse dest -> value a headline run needs ("a*b": a product); None: the script never writes a headline file
    primary: dict[str, object] | None = None
    default_max_usd: float | None = None  # the script's own --max-usd default
    cap_applies_to: int = 1  # --max-usd caps each of this many variants separately
    limit: Limit | None = None
    limit_note: str = ""
    in_all: bool = True  # part of `run.py all` unless --include names it
    model_glob: bool = False  # takes `--glob filter-packing.<model>.seed*.json` for a model other than Jev

    @property
    def iterable(self) -> bool:
        """Repeatable over seeds: the result file name carries the seed."""
        return self.out_bench is not None

    def tier(self, name: str) -> tuple[str, Tier]:
        if name in self.tiers:
            return name, self.tiers[name]
        return "reference", self.tiers["reference"]


def _group(n: int, extra: Callable[[int, int], list[str]] | None = None) -> list[str]:
    per = max(4, n // 3)
    items = 3 * per
    return ["--intents", "3", "--per-intent", str(per), *(extra(items, per) if extra else [])]


SUITE: tuple[Benchmark, ...] = (
    Benchmark(
        name="clinc150-choice",
        script="benchmarks/clinc150_choice.py",
        kind=LIVE,
        description="CLINC150 intent labeling as one Choice over 150 options.",
        tiers={
            "reference": Tier(
                ("--test", "5100", "--max-usd", "0.35"),
                "results/clinc150-choice.json",
                0.3368,
                "results/clinc150-choice.json (base_run + shuffled_run spent_usd)",
                "the base journal holds $0.307 of answers, above the script's default cap of $0.25",
            )
        },
        data="HF clinc/clinc_oos (plus)",
        jev_only=True,
        default_max_usd=0.25,
        limit=Limit(40, lambda n: ["--test", str(n), "--cal", str(n), "--shuffle-test", str(max(5, n // 2))], 5500),
    ),
    Benchmark(
        name="clinc150-reshape",
        script="benchmarks/clinc150_reshape.py",
        kind=LIVE,
        description="CLINC150, label-free reshapes of a many-option Choice, measured against the brute-force run.",
        tiers={
            "reference": Tier(
                (),
                "results/clinc150-reshape.json",
                0.0854,
                "results/clinc150-reshape.json (cost_per_1k_usd x items, summed over the variants)",
            )
        },
        requires=(Requirement("clinc150-choice", (".cache/clinc150-base.jsonl",)),),
        data="HF clinc/clinc_oos (plus), fastembed BAAI/bge-small-en-v1.5",
        jev_only=True,
        default_max_usd=0.06,
        cap_applies_to=7,
        limit=Limit(40, lambda n: ["--n", str(n), "--ks", "5", "--option-counts", "10", "--option-count-items", str(n)], 2000),
    ),
    Benchmark(
        name="clinc150-shortlist",
        script="benchmarks/clinc150_shortlist.py",
        kind=LIVE,
        description="CLINC150: a free classifier proposes a shortlist, Jev picks among its top-k instead of all 150.",
        tiers={
            "reference": Tier(
                (),
                "results/clinc150-shortlist.json",
                0.099,
                "results/clinc150-shortlist.json (spent_usd of the three shortlist variants)",
                "reference point only: the classifier needs labeled training data",
            )
        },
        requires=(Requirement("clinc150-choice", ("results/clinc150-choice.json",)),),
        data="HF clinc/clinc_oos (plus)",
        jev_only=True,
        default_max_usd=0.10,
        cap_applies_to=3,
        limit=Limit(40, lambda n: ["--test", str(n), "--cal", str(n), "--ks", "5"], 5500),
    ),
    Benchmark(
        name="label-estimators",
        script="benchmarks/label_estimators.py",
        kind=LIVE,
        description='Which label-free estimate of "accuracy kept" should `Label.fit` trust? A study on CLINC150 and Banking77.',
        tiers={
            "reference": Tier(
                ("capture",),
                ".cache/label-estimators-raw.json.gz",
                None,
                None,
                "capture only; `label-estimators-analyze` writes the result. The script prints its own estimate first",
            )
        },
        requires=(Requirement("clinc150-choice", (".cache/clinc150-base.jsonl",)),),
        data="HF clinc/clinc_oos (plus), PolyAI/banking77, fastembed BAAI/bge-small-en-v1.5",
        jev_only=True,
        default_max_usd=0.40,
        limit_note="fixed sample (3 seeds x 550 utterances x 2 datasets): no --limit, not part of --smoke",
    ),
    Benchmark(
        name="filter-packing",
        script="benchmarks/filter_packing.py",
        kind=LIVE,
        description=(
            "Filter packing on SciFact pairs: how far do packed answers drift from one-question-per-request, "
            "and what does packing save?"
        ),
        tiers={
            "reference": Tier(
                ("--reversed-packs",),
                "results/filter-packing.json",
                0.0991,
                "results/filter-packing.json",
                "the headline predates the reversed-order runs; the default (reversed 25 and 100) costs about $0.128",
            ),
            "small": Tier(
                ("--seed", "1", "--claims", "40"),
                f"results/runs/filter-packing.{JEV_MODEL}.seed1.json",
                0.0349,
                "results/runs/filter-packing.perplexity-pplx-decider-v1.2.seed1.json",
            ),
        },
        data="HF BeIR/scifact, BeIR/scifact-qrels",
        out_bench="filter-packing",
        primary={"claims": 120},
        default_max_usd=0.2,
        limit=Limit(4, lambda n: ["--claims", str(n), "--packs", "5", "--reversed-packs", "5"], 120, unit="claims"),
    ),
    Benchmark(
        name="filter-fit",
        script="benchmarks/filter_fit.py",
        kind=LIVE,
        description=(
            "Filter fit on SciFact pairs: what pack size `Filter.fit` picks, and what the fitted run costs and scores "
            "against brute force."
        ),
        tiers={
            "reference": Tier((), "results/filter-fit.json", 0.0555, "results/filter-fit.json"),
            "small": Tier(
                ("--seed", "1", "--claims", "40", "--fit-claims", "10"),
                f"results/runs/filter-fit.{JEV_MODEL}.seed1.json",
                0.0143,
                "results/runs/filter-fit.liquid-d1.2-ultra.seed1.json",
            ),
        },
        requires=(Requirement("filter-packing", same_run=True),),
        data="HF BeIR/scifact, BeIR/scifact-qrels",
        out_bench="filter-fit",
        primary={"claims": 120, "fit_claims": 20},
        default_max_usd=0.08,
        limit=Limit(4, lambda n: ["--claims", str(n), "--fit-claims", str(max(2, n // 2))], 140, minimum=2, unit="claims"),
    ),
    Benchmark(
        name="label-fit",
        script="benchmarks/label_fit.py",
        kind=LIVE,
        description="Label.fit on CLINC150: does the label-free quality estimate predict what a reshape really keeps?",
        tiers={
            "reference": Tier((), "results/label-fit.json", 0.1046, "results/label-fit.json"),
            "small": Tier(
                ("--seed", "1", "--fit", "100", "--eval", "300"),
                f"results/runs/label-fit.{JEV_MODEL}.seed1.json",
                0.0344,
                "results/runs/label-fit.liquid-d1.2-ultra.seed1.json",
            ),
        },
        data="HF clinc/clinc_oos (plus), fastembed BAAI/bge-small-en-v1.5",
        out_bench="label-fit",
        primary={"eval": 600, "fit": 200},
        default_max_usd=0.25,
        limit=Limit(40, lambda n: ["--eval", str(n), "--fit", str(max(20, n // 2))], 800, minimum=20),
    ),
    Benchmark(
        name="label-order",
        script="benchmarks/label_order.py",
        kind=LIVE,
        description=(
            "CLINC150 option order: does one Choice over all 150 intents pick the same intent when the options are reordered?"
        ),
        tiers={
            "reference": Tier(
                (),
                f"results/runs/label-order.{JEV_MODEL}.seed0.json",
                0.0594,
                f"results/runs/label-order.{JEV_MODEL}.seed0.json",
                "measured; liquid/d1.2-ultra cost $0.033 at Jev's price, "
                "perplexity/pplx-decider-v1.2 $0.020 at its own $0.02 per million",
            ),
            "small": Tier(
                (),
                f"results/runs/label-order.{JEV_MODEL}.seed0.json",
                0.0594,
                f"results/runs/label-order.{JEV_MODEL}.seed0.json",
                "the same size as reference",
            ),
        },
        data="HF clinc/clinc_oos (plus)",
        out_bench="label-order",
        default_max_usd=0.08,
        limit=Limit(12, lambda n: ["--n", str(n), "--shuffles", "1"], 300, minimum=2, unit="utterances"),
    ),
    Benchmark(
        name="scifact-rank",
        script="benchmarks/scifact_rank.py",
        kind=LIVE,
        description="SciFact re-ranking: how to order BM25's top-N candidates for a claim, and how the shape scales with N.",
        tiers={
            "reference": Tier((), "results/scifact-rank.json", 0.2475, "results/scifact-rank.json"),
            "small": Tier(
                ("--seed", "1", "--queries", "25", "--ns", "10", "50"),
                f"results/runs/scifact-rank.{JEV_MODEL}.seed1.json",
                0.0303,
                "results/runs/scifact-rank.liquid-d1.2-ultra.seed1.json",
            ),
        },
        data="HF BeIR/scifact, BeIR/scifact-qrels",
        out_bench="scifact-rank",
        primary={"queries": 50},
        default_max_usd=0.35,
        limit=Limit(3, lambda n: ["--queries", str(n), "--ns", "10", "--window-cap", "0"], 50, unit="claims"),
    ),
    Benchmark(
        name="rank-order",
        script="benchmarks/scifact_rank.py",
        kind=LIVE,
        description="SciFact re-ranking: how to order BM25's top-N candidates for a claim, and how the shape scales with N.",
        tiers={
            "reference": Tier(
                ("--only-choice", "--ns", "100", "--repeats", "1", "--shuffles", "3", "--seed", "11"),
                f"results/runs/scifact-rank-order.{JEV_MODEL}.seed11.json",
                0.2475,
                f"results/runs/scifact-rank-order.{JEV_MODEL}.seed11.json (3 runs of 20 claims, scaled to 5 of 50)",
                "one-Choice runs only (original order, 1 repeat, 3 shuffles) on the 50 claims of a scifact-rank sample; "
                "--iterations 2 covers seeds 11 and 12. An estimate: the committed Jev files are the reduced "
                "`-- --queries 20 --shuffles 1` (about $0.06 per seed), so this tier skips them unless --force. "
                "Measured at 50 claims and 2 shuffles: perplexity/pplx-decider-v1.2 about $0.087 per seed at its own "
                "$0.02 per million, liquid/d1.2-ultra $0.17 and $0.13 at Jev's price",
            )
        },
        data="HF BeIR/scifact, BeIR/scifact-qrels",
        out_bench="scifact-rank-order",
        default_max_usd=0.35,
        limit=Limit(3, lambda n: ["--queries", str(n), "--ns", "10", "--shuffles", "1"], 50, unit="claims"),
    ),
    Benchmark(
        name="group-clinc",
        script="benchmarks/group_clinc.py",
        kind=LIVE,
        description="Group on CLINC150: cluster utterances without being told the intents, with and without blocking.",
        tiers={
            "reference": Tier(
                (),
                "results/group-clinc.json",
                0.0544,
                "results/group-clinc.json",
                "the committed file was re-clustered with --offline from the saved pairs",
            ),
            "small": Tier(
                ("--intents", "8", "--per-intent", "12"),
                f"results/runs/group-clinc.{JEV_MODEL}.seed0.json",
                0.0157,
                f"results/runs/group-clinc.{JEV_MODEL}.seed0.json",
            ),
        },
        data="HF clinc/clinc_oos (plus), fastembed BAAI/bge-small-en-v1.5",
        out_bench="group-clinc",
        primary={"intents*per_intent": 192},
        default_max_usd=0.07,
        limit=Limit(12, lambda n: _group(n, lambda items, per: ["--neighbours", "3"]), 192, power=2.0, minimum=12),
    ),
    Benchmark(
        name="group-criteria",
        script="benchmarks/group_criteria.py",
        kind=LIVE,
        description=(
            "Group on CLINC150 with the question that carries criteria: the group benchmark and the fit again, for one model."
        ),
        tiers={
            "reference": Tier((), "results/group-criteria.json", 0.1268, "results/group-criteria.json"),
            "small": Tier(
                ("--intents", "8", "--per-intent", "12", "--max-neighbours", "30"),
                f"results/runs/group-criteria.{JEV_MODEL}.seed0.json",
                0.0429,
                "results/runs/group-criteria.liquid-d1.2-ultra.seed0.json",
            ),
        },
        data="HF clinc/clinc_oos (plus), fastembed BAAI/bge-small-en-v1.5",
        out_bench="group-criteria",
        primary={"intents*per_intent": 192},
        default_max_usd=0.2,
        limit=Limit(
            12,
            lambda n: _group(
                n, lambda items, per: ["--neighbours", "3", "--anchors", str(items), "--max-neighbours", str(items // 2)]
            ),
            192,
            power=2.0,
            minimum=12,
        ),
    ),
    Benchmark(
        name="group-fit",
        script="benchmarks/group_fit.py",
        kind=LIVE,
        description="Group fit on CLINC150: how many neighbours per item `Group.fit` picks, and what the fitted run scores.",
        tiers={
            "reference": Tier((), "results/group-fit.json", 0.0146, "results/group-fit.json"),
            "small": Tier(
                ("--intents", "8", "--per-intent", "12", "--max-neighbours", "30"),
                f"results/runs/group-fit.{JEV_MODEL}.seed0.json",
                0.0076,
                "results/runs/group-fit.liquid-d1.2-ultra.seed0.json",
            ),
        },
        requires=(Requirement("group-clinc", same_run=True),),
        data="HF clinc/clinc_oos (plus), fastembed BAAI/bge-small-en-v1.5",
        out_bench="group-fit",
        primary={"intents*per_intent": 192},
        default_max_usd=0.05,
        limit=Limit(
            12,
            lambda n: _group(n, lambda items, per: ["--anchors", str(items), "--max-neighbours", str(items // 2)]),
            192,
            power=2.0,
            minimum=12,
        ),
    ),
    Benchmark(
        name="group-prompts",
        script="benchmarks/group_prompts.py",
        kind=LIVE,
        description="Group on CLINC150 with different question wordings: how much does the prompt matter, per model?",
        tiers={
            "reference": Tier(
                (),
                f"results/runs/group-prompts.{JEV_MODEL}.seed0.json",
                0.0106,
                f"results/runs/group-prompts.{JEV_MODEL}.seed0.json",
            )
        },
        data="HF clinc/clinc_oos (plus), fastembed BAAI/bge-small-en-v1.5",
        out_bench="group-prompts",
        default_max_usd=0.012,
        limit=Limit(12, _group, 96, power=2.0, minimum=12),
    ),
    Benchmark(
        name="match-abtbuy",
        script="benchmarks/match_abtbuy.py",
        kind=LIVE,
        description=(
            "Match on Abt-Buy: line up product listings from two shops, judging every pair against judging only near neighbours."
        ),
        tiers={
            "reference": Tier((), "results/match-abtbuy.json", 0.0863, "results/match-abtbuy.json"),
            "small": Tier(
                ("--left", "60", "--extra", "40"),
                f"results/runs/match-abtbuy.{JEV_MODEL}.seed0.json",
                0.0295,
                "results/runs/match-abtbuy.liquid-d1.2-ultra.seed0.json",
            ),
        },
        data="Abt-Buy archive (Leipzig database group, SHA-256 pinned), fastembed BAAI/bge-small-en-v1.5",
        out_bench="match-abtbuy",
        primary={"left": 100, "extra": 100, "dataset": "abt-buy"},
        default_max_usd=0.12,
        limit=Limit(
            10,
            lambda n: ["--left", str(n), "--extra", str(max(n, 20)), "--ks", "1", "3", "--anchors", str(n)],
            100,
            power=2.0,
            minimum=5,
            unit="left records",
        ),
    ),
    Benchmark(
        name="match-amazon-google",
        script="benchmarks/match_abtbuy.py",
        kind=LIVE,
        description=(
            "Match on Abt-Buy: line up product listings from two shops, judging every pair against judging only near neighbours."
        ),
        tiers={
            "reference": Tier(
                ("--dataset", "amazon-google", "--left", "100", "--extra", "1000", "--skip-all-pairs"),
                f"results/runs/match-amazon-google.{JEV_MODEL}.seed0.json",
                0.0155,
                f"results/runs/match-amazon-google.{JEV_MODEL}.seed0.json",
                "blocked runs only (110,000 pairs is too many to judge all)",
            ),
            "small": Tier(
                ("--dataset", "amazon-google", "--left", "60", "--extra", "140"),
                f"results/runs/match-amazon-google.{JEV_MODEL}.seed0.json",
                0.0439,
                "results/runs/match-amazon-google-small.liquid-d1.2-ultra.seed0.json",
                "same file name as the reference tier on Jev; the committed liquid run was saved with -small in its name",
            ),
        },
        data="Amazon-Google archive (Leipzig database group, SHA-256 pinned), fastembed BAAI/bge-small-en-v1.5",
        out_bench="match-amazon-google",
        primary={"left": 100, "extra": 100, "dataset": "abt-buy"},  # as match_abtbuy.py: amazon-google is never headline
        default_max_usd=0.12,
        limit=Limit(
            10,
            lambda n: [
                "--dataset",
                "amazon-google",
                "--left",
                str(n),
                "--extra",
                str(max(n, 20)),
                "--ks",
                "1",
                "3",
                "--anchors",
                str(n),
            ],
            100,
            power=2.0,
            minimum=5,
            unit="left records",
        ),
    ),
    Benchmark(
        name="onet-questions",
        script="benchmarks/onet_questions.py",
        kind=LIVE,
        description=(
            "Many questions about one document: how far do packed answers drift from one-question-per-request, "
            "and what does packing save?"
        ),
        tiers={
            "reference": Tier((), "results/onet-questions.json", 0.0556, "results/onet-questions.json"),
            "small": Tier(
                ("--docs", "3", "--repeat-docs", "1"),
                f"results/runs/onet-questions.{JEV_MODEL}.seed0.json",
                0.0242,
                "results/runs/onet-questions.liquid-d1.2-ultra.seed0.json",
            ),
        },
        data="HF typesafeAI/evalsafe-onet",
        out_bench="onet-questions",
        primary={"docs": 6},
        default_max_usd=0.06,
        limit=Limit(1, lambda n: ["--docs", str(n), "--repeat-docs", "0", "--packs", "5"], 6, unit="documents"),
    ),
    Benchmark(
        name="when2call-pack",
        script="benchmarks/when2call_pack.py",
        kind=LIVE,
        description=(
            "When2Call: classify what kind of reply a tool-calling request needs, and how far packing drifts from one "
            "request per task."
        ),
        tiers={
            "reference": Tier((), "results/when2call-pack.json", 0.0114, "results/when2call-pack.json"),
            "small": Tier(
                ("--tasks", "60"),
                f"results/runs/when2call-pack.{JEV_MODEL}.seed0.json",
                0.0028,
                "results/runs/when2call-pack.liquid-d1.2-ultra.seed0.json",
            ),
        },
        data="HF nvidia/When2Call",
        out_bench="when2call-pack",
        primary={"tasks": 150},
        default_max_usd=0.03,
        limit=Limit(12, lambda n: ["--tasks", str(n), "--packs", "5"], 150, minimum=4, unit="tasks"),
    ),
    Benchmark(
        name="search-newsgroups",
        script="benchmarks/search_newsgroups.py",
        kind=LIVE,
        description=(
            "Search on a real hierarchy: 20 Newsgroups posts routed to their group through the topic tree (topic, then group)."
        ),
        tiers={"reference": Tier((), "results/search-newsgroups.json", 0.0256, "results/search-newsgroups.json")},
        data="20 Newsgroups through scikit-learn's fetch_20newsgroups",
        out_bench="search-newsgroups",
        primary={"posts": 120},
        default_max_usd=0.03,
        limit=Limit(20, lambda n: ["--posts", str(n), "--fit-posts", str(max(10, n // 2)), "--beams", "1"], 160, minimum=10),
    ),
    Benchmark(
        name="wording-checks",
        script="benchmarks/wording_checks.py",
        kind=LIVE,
        description="Does the wording of the question matter for filter and match, and for which model?",
        tiers={
            "reference": Tier(
                (),
                f"results/runs/wording-checks.{JEV_MODEL}.seed0.json",
                0.0191,
                f"results/runs/wording-checks.{JEV_MODEL}.seed0.json",
            )
        },
        data="HF BeIR/scifact, Abt-Buy archive, fastembed BAAI/bge-small-en-v1.5",
        out_bench="wording-checks",
        default_max_usd=0.04,
        limit=Limit(4, lambda n: ["--claims", str(n), "--left", "10", "--extra", "20"], 40, unit="claims"),
    ),
    Benchmark(
        name="packing-paired",
        script="analysis/packing_paired.py",
        kind=OFFLINE,
        description="Paired analysis of filter packing from the per-item results of filter_packing.py.",
        tiers={
            "reference": Tier(
                (),
                f"results/packing-paired.{JEV_MODEL}.json",
                0.0,
                None,
                "other models: --glob 'filter-packing.<model>.seed*.json' (run.py adds it for --model); the committed "
                "pplx-decider file pools seeds 0, 11 and 12 only, so name those three files",
            )
        },
        requires=(
            Requirement(
                "filter-packing",
                ("results/runs/filter-packing.{slug}.seed*.items.json.gz",),
                how="run.py run filter-packing -- --seed 11 (and other seeds)",
            ),
        ),
        default_max_usd=None,
        model_glob=True,
        limit=Limit(
            50, lambda n: ["--resamples", str(n), "--packs", "5"], 1000, power=0.0, minimum=10, unit="bootstrap resamples"
        ),
    ),
    Benchmark(
        name="paired-label",
        script="analysis/paired_label.py",
        kind=OFFLINE,
        description=(
            "CLINC150 `label` reshapes against the all-options brute force, as paired differences from the journaled judgments."
        ),
        tiers={"reference": Tier((), "results/paired-label.json", 0.0)},
        requires=(
            Requirement("clinc150-choice", (".cache/clinc150-base.jsonl", ".cache/clinc150-shuffled.jsonl")),
            Requirement("clinc150-reshape", (".cache/clinc150-embedshortlist*.jsonl",)),
            Requirement("clinc150-shortlist", (".cache/clinc150-shortlist*.jsonl",)),
            Requirement("label-estimators", (".cache/label-estimators-clinc150-k*.jsonl",)),
        ),
        data="runs offline: CLINC150 and BAAI/bge-small-en-v1.5 must already be in the local caches",
        jev_only=True,
        in_all=False,
        limit_note="no size argument: --limit is ignored",
    ),
    Benchmark(
        name="label-estimators-analyze",
        script="benchmarks/label_estimators.py",
        kind=OFFLINE,
        description='Which label-free estimate of "accuracy kept" should `Label.fit` trust? A study on CLINC150 and Banking77.',
        tiers={"reference": Tier(("analyze",), "results/label-estimators.json", 0.0)},
        requires=(Requirement("label-estimators", (".cache/label-estimators-raw.json.gz",)),),
        jev_only=True,
        in_all=False,
        limit=Limit(5, lambda n: ["--subsamples", str(n)], 200, power=0.0, unit="fit subsamples"),
    ),
    Benchmark(
        name="group-clustering",
        script="analysis/group_clustering.py",
        kind=OFFLINE,
        description="Clustering methods for `group`, compared offline on the CLINC150 pair judgments group_clinc.py saved.",
        tiers={
            "reference": Tier(
                (), "results/group-clustering.json", 0.0, None, "the *_s fields are wall-clock timings and differ per run"
            )
        },
        requires=(Requirement("group-clinc", (".cache/group-clinc-pairs.json",)),),
        jev_only=True,
        in_all=False,
        limit=Limit(2, lambda n: ["--orders", str(n)], 10, power=0.0, unit="shuffled orders"),
    ),
    Benchmark(
        name="group-fit-offline",
        script="analysis/group_fit_offline.py",
        kind=OFFLINE,
        description=(
            "Group fit offline: what `Group.fit` picks on the saved CLINC150 pair judgments, without asking a model anything."
        ),
        tiers={"reference": Tier(("--seeds", "0", "1", "2", "3", "4"), "results/group-fit-offline.json", 0.0)},
        requires=(
            Requirement("group-clinc", (".cache/group-clinc-pairs.json",)),
            Requirement(
                "group-clinc",
                (f".cache/group-clinc-pairs.{JEV_MODEL}.seed1.json",),
                how="run.py run group-clinc -- --seed 1",
            ),
            Requirement(
                "group-clinc",
                (".cache/group-clinc-pairs.liquid-d1.2-ultra.seed0.json",),
                how="run.py run group-clinc --tier small -- --vendor openrouter --model liquid/d1.2-ultra",
            ),
        ),
        jev_only=True,
        in_all=False,
        limit=Limit(1, lambda n: ["--seeds", *map(str, range(n))], 5, power=0.0, unit="fit seeds"),
    ),
    Benchmark(
        name="group-composition-offline",
        script="analysis/group_composition_offline.py",
        kind=OFFLINE,
        description=(
            "Group composition offline: does a pair keep its answer when it is judged next to different pairs?"
        ),
        tiers={"reference": Tier((), "results/group-composition-offline.json", 0.0)},
        requires=(
            Requirement("group-clinc", (".cache/group-clinc-pairs.json",)),
            Requirement(
                "group-clinc",
                (".cache/group-clinc-pairs.subq-snap-1.3.seed0.json",),
                how="run.py run group-clinc -- --vendor subq",
            ),
        ),
        jev_only=True,
        in_all=False,
    ),
    Benchmark(
        name="fit-noise-floor",
        script="analysis/fit_noise_floor.py",
        kind=OFFLINE,
        description=(
            "Filter fit noise floor: which pack size `Filter.fit` picks on resampled slices of the saved packing runs, per model "
            "and rule."
        ),
        tiers={"reference": Tier((), "results/fit-noise-floor.json", 0.0)},
        requires=(
            Requirement(
                "filter-packing",
                tuple(
                    f"results/runs/filter-packing.{model}.{sample}.items.json.gz"
                    for model, samples in (
                        (JEV_MODEL, ("seed0-per-item", "seed11", "seed12", "seed13")),
                        ("liquid-d1.2-ultra", ("seed0", "seed11", "seed12")),
                        ("perplexity-pplx-decider-v1.2", ("seed0", "seed11", "seed12")),
                    )
                    for sample in samples
                ),
                how="run.py run filter-packing --tier small -- --seed 11 (and the other seeds, per model)",
            ),
        ),
        jev_only=True,
        in_all=False,
        limit=Limit(5, lambda n: ["--resamples", str(n)], 300, power=0.0, minimum=2, unit="resamples"),
    ),
    Benchmark(
        name="scaling",
        script="analysis/scaling.py",
        kind=SIMULATION,
        description=(
            "How judgments and requests grow with the number of items, brute force against the reshape, "
            "counted without any model."
        ),
        tiers={"reference": Tier((), "results/scaling.json", 0.0)},
        in_all=False,
        limit_note="no size argument: --limit is ignored",
    ),
    Benchmark(
        name="minimize-sim",
        script="analysis/minimize_sim.py",
        kind=SIMULATION,
        description=(
            "Minimize against a simulated noisy oracle: no public benchmark fits, so the oracle is a function with a known "
            "error rate."
        ),
        tiers={"reference": Tier((), "results/minimize-sim.json", 0.0)},
        in_all=False,
        limit=Limit(5, lambda n: ["--trials", str(n), "--sizes", "64"], 50, power=0.0, unit="trials"),
    ),
    Benchmark(
        name="search-sim",
        script="analysis/search_sim.py",
        kind=SIMULATION,
        description="Search against a simulated chooser: what does the beam buy, and what does it cost?",
        tiers={"reference": Tier((), "results/search-sim.json", 0.0)},
        in_all=False,
        limit=Limit(40, lambda n: ["--items", str(n)], 400, power=0.0),
    ),
)

BY_NAME = {b.name: b for b in SUITE}


def get(name: str) -> Benchmark:
    try:
        return BY_NAME[name]
    except KeyError:
        raise SystemExit(f"unknown benchmark {name!r}; `run.py list` shows them") from None


def limit_args(bench: Benchmark, n: int) -> tuple[list[str], list[str]]:
    """Script arguments for `--limit n`, and warnings (a size below the benchmark's minimum is raised to it)."""
    if bench.limit is None:
        return [], [f"{bench.name}: {bench.limit_note or 'no size argument'}"]
    warnings = []
    if n < bench.limit.minimum:
        warnings.append(f"{bench.name}: --limit {n} is below the minimum {bench.limit.minimum} {bench.limit.unit}; using it")
        n = bench.limit.minimum
    return bench.limit.args(n), warnings


def limit_cost(bench: Benchmark, tier: Tier, n: int) -> float | None:
    """Estimated cost of a limited run, scaled from the reference run (an upper bound: limited runs also prune variants)."""
    if bench.kind != LIVE:
        return 0.0
    ref = bench.tiers["reference"].est_usd
    if ref is None or bench.limit is None:
        return None
    n = max(n, bench.limit.minimum)
    return ref * min(1.0, (n / bench.limit.reference_units) ** bench.limit.power)


def order(names: list[str]) -> list[str]:
    """`names` sorted so every benchmark comes after those it requires (when both are in the list), else in registry order."""
    done: list[str] = []
    wanted = set(names)

    def visit(name: str, stack: tuple[str, ...]) -> None:
        if name in done:
            return
        if name in stack:
            raise ValueError(f"requirement cycle: {' -> '.join((*stack, name))}")
        for req in get(name).requires:
            if req.bench in wanted:
                visit(req.bench, (*stack, name))
        done.append(name)

    for b in SUITE:
        if b.name in wanted:
            visit(b.name, ())
    return done


def _value(ns: object, key: str) -> object:
    if "*" in key:
        a, b = key.split("*")
        return getattr(ns, a) * getattr(ns, b)
    return getattr(ns, key)


def model_of(ns: object) -> str:
    """runs.model_id: the vendor model, or the vendor's default model without one."""
    vendor = getattr(ns, "vendor", None) or "typesafe"
    return getattr(ns, "model", None) or (JEV_MODEL if vendor == "typesafe" else VENDORS[vendor].default_model or "")


def is_headline(bench: Benchmark, ns: object) -> bool:
    """runs.is_primary plus the script's own size conditions: the run that writes results/<bench>.json."""
    if bench.primary is None:
        return False
    return (
        getattr(ns, "vendor", "typesafe") == "typesafe"
        and model_of(ns) == JEV_MODEL
        and getattr(ns, "seed", 0) == 0
        and all(_value(ns, k) == v for k, v in bench.primary.items())
    )


def result_file(
    bench: Benchmark, ns: object, results: Path, *, out_bench: str | None = None, headline: bool | None = None
) -> Path:
    """Where a seeded benchmark writes for parsed arguments `ns`, as runs.out_path does, under `results`."""
    name = out_bench or bench.out_bench
    assert name is not None, f"{bench.name} writes a fixed file"
    if getattr(ns, "out", None) is not None:
        return Path(ns.out)
    if is_headline(bench, ns) if headline is None else headline:
        return results / f"{name}.json"
    return results / "runs" / f"{name}.{slug(model_of(ns))}.seed{ns.seed}.json"


def iteration_seeds(base: int, iterations: int) -> list[int]:
    """Iteration i uses seed base + i: each iteration is a different data sample."""
    if iterations < 1:
        raise ValueError("--iterations must be at least 1")
    return [base + i for i in range(iterations)]
