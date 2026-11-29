"""One entry point for the benchmarks: list them, run one or all with any model, and compare the results with ours.

    uv run --group bench python bench/run.py list
    uv run --group bench python bench/run.py run filter-packing [--tier reference|small] [--iterations N] [--dry-run]
        [-- extra script arguments, e.g. --vendor openrouter --model X --price-per-mtok P --max-usd N]
    uv run --group bench python bench/run.py all [--tier small] [--vendor V --model M --price-per-mtok P] [--max-usd TOTAL]
        [--iterations N] [--smoke | --limit N] [--include a,b] [--yes] [--dry-run]
    uv run --group bench python bench/run.py report [--model SUBSTRING] [--write | --check [--no-figures]] [--file PAGE]
        [--results DIR]

Each benchmark runs as its own process with the command printed first, so it can be copied and rerun by hand. Live runs ask for
confirmation after printing the plan and its estimated cost (`--yes` skips the question). Smoke and `--limit` runs write under
bench/.smoke (git-ignored), never into bench/results.
"""

from __future__ import annotations

import argparse
import contextlib
import glob
import importlib
import json
import os
import shlex
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import suite
from suite import BENCH, JEV_PRICE_PER_MTOK, LIVE, SMOKE, Benchmark

ROOT = BENCH.parent


@dataclass
class Step:
    bench: Benchmark
    tier: str
    args: list[str]
    seed: int | None
    target: Path | None
    est_usd: float | None
    skip: str | None = None  # why this step will not run
    missing: list[str] = field(default_factory=list)  # unmet requirements, as instructions
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class Options:
    tier: str
    iterations: int
    limit: int | None  # None: full size; smoke uses each benchmark's own N
    smoke: bool
    vendor: str | None
    model: str | None
    price: float | None
    max_usd: float | None
    force: bool
    extra: tuple[str, ...]

    @property
    def scratch(self) -> bool:
        return self.smoke or self.limit is not None

    @property
    def model_args(self) -> list[str]:
        out = []
        if self.vendor:
            out += ["--vendor", self.vendor]
        if self.model:
            out += ["--model", self.model]
        if self.price is not None:
            out += ["--price-per-mtok", str(self.price)]
        return out

    @property
    def other_model(self) -> bool:
        return (
            bool(self.model)
            or (self.vendor not in (None, "typesafe"))
            or any(a in ("--model", "--vendor") or a.startswith(("--model=", "--vendor=")) for a in self.extra)
        )


def rel(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def results_root(opts: Options) -> Path:
    return SMOKE / "results" if opts.scratch else BENCH / "results"


def cache_root(opts: Options, bench: Benchmark) -> Path:
    return SMOKE / "cache" if opts.scratch and bench.kind == LIVE else BENCH / ".cache"


def env_for(opts: Options, bench: Benchmark) -> dict[str, str]:
    env = {"PYTHONPATH": os.pathsep.join(str(p.relative_to(ROOT)) for p in suite.SEARCH_PATH)}
    if opts.scratch:
        env["JEPHOS_BENCH_RESULTS"] = str(results_root(opts).relative_to(ROOT))
        if bench.kind == LIVE:
            env["JEPHOS_BENCH_CACHE"] = str(cache_root(opts, bench).relative_to(ROOT))
    return env


def command(step: Step, opts: Options) -> str:
    env = env_for(opts, step.bench)
    return " ".join(
        [*(f"{k}={shlex.quote(v)}" for k, v in env.items()), "python", f"bench/{step.bench.script}", *map(shlex.quote, step.args)]
    )


def parse(bench: Benchmark, args: list[str]) -> argparse.Namespace:
    """The script's own parser on `args`: invalid arguments fail here, before anything runs."""
    suite.add_to_sys_path()
    module = importlib.import_module(Path(bench.script).stem)
    return module.build_parser().parse_args(args)


def resolve(path: str, opts: Options, bench: Benchmark, model: str) -> Path:
    path = path.replace("{slug}", suite.slug(model))
    if path.startswith("results/"):
        return results_root(opts) / path.removeprefix("results/")
    if path.startswith(".cache/"):
        return cache_root(opts, bench) / path.removeprefix(".cache/")
    return BENCH / path


def plan_steps(names: list[str], opts: Options, *, skip_jev_only: bool) -> list[Step]:
    steps: list[Step] = []
    produced: set[Path] = set()
    planned: set[str] = set()
    for name in suite.order(names):
        bench = suite.get(name)
        tier_name, tier = bench.tier(opts.tier)
        if bench.jev_only and opts.other_model:
            if skip_jev_only:
                print(f"skip {name}: runs on Jev (or Jev's saved data) only")
                continue
            raise SystemExit(f"{name} runs on Jev (or Jev's saved data) only: it takes no --vendor/--model")
        if opts.iterations > 1 and not bench.iterable:
            raise SystemExit(
                f"{name} writes one fixed result file, so it has no independent iterations; drop --iterations for it"
            )
        warnings = [] if tier_name == opts.tier else [f"{name} has no {opts.tier!r} tier; using reference"]
        args = list(tier.args)
        est = tier.est_usd
        if opts.scratch:
            n = opts.limit if opts.limit is not None else (bench.limit.smoke if bench.limit else 0)
            extra, notes = suite.limit_args(bench, n)
            if bench.limit is None and bench.kind == LIVE:
                print(f"skip {name}: {bench.limit_note}")
                continue
            args += extra
            warnings += notes
            est = suite.limit_cost(bench, tier, n)
        if bench.model_glob and opts.model:
            args += ["--glob", f"filter-packing.{suite.slug(opts.model)}.seed*.json"]
        elif bench.kind == LIVE:
            args += opts.model_args
        args += list(opts.extra)
        if est is not None and opts.price is not None and bench.kind == LIVE:
            est = est * opts.price / JEV_PRICE_PER_MTOK
        if bench.iterable:
            base = parse(bench, args).seed
            seeds: list[int | None] = list(suite.iteration_seeds(base, opts.iterations))
        else:
            seeds = [None]
        for seed in seeds:
            step_args = args + (["--seed", str(seed)] if opts.iterations > 1 else [])
            target = None
            missing: list[str] = []
            model = opts.model or suite.JEV_MODEL
            if bench.iterable:
                ns = parse(bench, step_args)
                model = suite.model_of(ns)
                target = suite.result_file(bench, ns, results_root(opts))
                headline = suite.is_headline(bench, ns)
                for req in bench.requires:
                    if req.same_run:
                        need = suite.result_file(suite.get(req.bench), ns, results_root(opts), headline=headline)
                        if need.exists() or need in produced:
                            continue
                        missing.append(f"{rel(need)} (run.py run {req.bench} with the same model, seed and size)")
            elif bench.model_glob and opts.model:
                target = results_root(opts) / f"packing-paired.{suite.slug(opts.model)}.json"
            elif tier.result:
                target = resolve(tier.result, opts, bench, model)
            for req in bench.requires:
                for pattern in req.paths:
                    path = resolve(pattern, opts, bench, model)
                    if req.bench in planned or glob.glob(str(path)):
                        continue
                    missing.append(f"{rel(path)} ({req.how or f'run.py run {req.bench}'})")
            skip = None
            if bench.kind == LIVE and not opts.scratch and not opts.force and target is not None and target.exists():
                skip = f"{rel(target)} exists (--force to overwrite)"
            steps.append(Step(bench, tier_name, step_args, seed, target, est, skip, missing, warnings))
            if target is not None:
                produced.add(target)
        planned.add(name)
    return steps


def split_caps(steps: list[Step], total: float | None) -> None:
    """With a total cap, give each live run a share of it in proportion to its estimated cost (its script's default cap when
    the cost is unknown), never more than that default, and pass the share as its --max-usd.

    The shares add up to at most the total whatever the runs really spend.
    """
    if total is None:
        return
    live = [s for s in steps if s.bench.kind == LIVE and not s.skip]
    default = {id(s): (s.bench.default_max_usd or total) * s.bench.cap_applies_to for s in live}
    weight = {id(s): s.est_usd if s.est_usd else default[id(s)] for s in live}
    scale = total / sum(weight.values()) if live else 0.0
    for step in live:
        share = min(default[id(step)], weight[id(step)] * scale)
        step.args += ["--max-usd", f"{share / step.bench.cap_applies_to:.4f}"]


def money(x: float | None) -> str:
    return "unknown" if x is None else f"${x:.4f}"


def print_plan(steps: list[Step], opts: Options) -> None:
    total, unknown = 0.0, 0
    print(f"plan ({len(steps)} step{'s' * (len(steps) != 1)}, results under {rel(results_root(opts))}):")
    for step in steps:
        state = f"SKIP: {step.skip}" if step.skip else ("MISSING: " + "; ".join(step.missing) if step.missing else "")
        seed = "" if step.seed is None else f" seed {step.seed}"
        print(f"  {step.bench.name} [{step.tier}{seed}] {step.bench.kind}, est {money(step.est_usd)} {state}".rstrip())
        for w in step.warnings:
            print(f"    note: {w}")
        print(f"    {command(step, opts)}")
        if step.target is not None:
            print(f"    -> {rel(step.target)}")
        if not step.skip and step.bench.kind == LIVE:
            if step.est_usd is None:
                unknown += 1
            else:
                total += step.est_usd
    price = "" if opts.price is None else f" at ${opts.price}/Mtok (scaled from Jev token counts)"
    print(f"estimated total {money(total)}{price}" + (f", plus {unknown} run(s) of unknown cost" if unknown else ""))
    cap = (
        f"a total cap of ${opts.max_usd:.2f} split across the runs" if opts.max_usd is not None else "each script's own --max-usd"
    )
    print(f"spend limit: {cap}")


def confirm(steps: list[Step], yes: bool) -> bool:
    if not any(s.bench.kind == LIVE and not s.skip for s in steps):
        return True
    if yes:
        return True
    if not sys.stdin.isatty():
        raise SystemExit("live runs need confirmation: pass --yes (no terminal to ask on)")
    return input("Proceed? [y/N] ").strip().lower() in ("y", "yes")


def mark_limit(since: float, limit: int | None, bench: Benchmark) -> None:
    """Record `limit` in the summaries a scratch run just wrote (the scripts have no field for it)."""
    for path in (SMOKE / "results").rglob("*.json"):
        if path.stat().st_mtime >= since:
            with contextlib.suppress(ValueError):
                data = json.loads(path.read_text())
                if isinstance(data, dict):
                    data["limit"] = limit if limit is not None else (bench.limit.smoke if bench.limit else None)
                    path.write_text(json.dumps(data, indent=2) + "\n")


def execute(steps: list[Step], opts: Options, *, dry_run: bool, yes: bool) -> int:
    split_caps(steps, opts.max_usd)
    print_plan(steps, opts)
    blocked = [s for s in steps if s.missing and not s.skip]
    if blocked:
        for s in blocked:
            print(f"{s.bench.name} cannot run yet; first produce: " + "; ".join(s.missing))
        if not dry_run:
            raise SystemExit("missing prerequisites (see above)")
    if dry_run:
        return 0
    if not confirm(steps, yes):
        print("nothing run")
        return 1
    if opts.scratch:
        (SMOKE / "results" / "runs").mkdir(parents=True, exist_ok=True)
    for step in steps:
        if step.skip:
            print(f"skipped {step.bench.name}: {step.skip}")
            continue
        print(f"\n$ {command(step, opts)}", flush=True)
        started = time.time()
        env = {**os.environ, **env_for(opts, step.bench)}
        env["PYTHONPATH"] = os.pathsep.join([*(str(p) for p in suite.SEARCH_PATH), *filter(None, [os.environ.get("PYTHONPATH")])])
        code = subprocess.run([sys.executable, str(BENCH / step.bench.script), *step.args], env=env, cwd=ROOT).returncode
        if code:
            print(f"{step.bench.name} failed (exit {code}); stopping")
            return code
        if opts.scratch:
            mark_limit(started, opts.limit, step.bench)
    return 0


def run_help(bench: Benchmark) -> int:
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(p) for p in suite.SEARCH_PATH)}
    args = bench.tiers["reference"].args
    sub = list(args[:1]) if args and not args[0].startswith("-") else []  # label_estimators' capture / analyze
    return subprocess.run([sys.executable, str(BENCH / bench.script), *sub, "--help"], env=env, cwd=ROOT).returncode


def cmd_list(_: argparse.Namespace) -> int:
    rows = [["name", "kind", "tiers", "requires", "est reference", "est small", "smoke", "iterations", "result (reference, Jev)"]]
    for b in suite.SUITE:
        req = ", ".join(sorted({r.bench for r in b.requires})) or "-"
        small = b.tiers.get("small")
        if b.limit is None:
            smoke = "-" if b.kind == LIVE else "ignored"
        else:
            smoke = f"N={b.limit.smoke} {b.limit.unit}"
            if b.kind == LIVE:
                smoke += f", {money(suite.limit_cost(b, b.tiers['reference'], b.limit.smoke))}"
        tiers = "/".join(b.tiers) + (" (Jev only)" if b.jev_only else "")
        iters = "yes" if b.iterable else "no (fixed file)"
        rows.append(
            [
                b.name,
                b.kind,
                tiers,
                req,
                money(b.tiers["reference"].est_usd),
                money(small.est_usd) if small else "-",
                smoke,
                iters,
                b.tiers["reference"].result or "-",
            ]
        )
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for i, r in enumerate(rows):
        print("  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip())
        if i == 0:
            print("  ".join("-" * w for w in widths))
    live = [b for b in suite.SUITE if b.kind == LIVE]
    ref = sum(b.tiers["reference"].est_usd or 0 for b in live)
    smoke = sum(suite.limit_cost(b, b.tiers["reference"], b.limit.smoke) or 0 for b in live if b.limit)
    print(f"\nlive reference total about ${ref:.2f} on Jev pricing (label-estimators unknown); smoke total about ${smoke:.3f}")
    print("costs: USD at $0.042 per million input tokens, from the committed results; small tiers come from the comparison runs")
    return 0


def options(ns: argparse.Namespace, extra: list[str]) -> Options:
    if ns.iterations < 1:
        raise SystemExit("--iterations must be at least 1")
    return Options(
        tier=ns.tier,
        iterations=ns.iterations,
        limit=ns.limit,
        smoke=ns.smoke,
        vendor=ns.vendor,
        model=ns.model,
        price=ns.price_per_mtok,
        max_usd=ns.max_usd,
        force=ns.force,
        extra=tuple(extra),
    )


def cmd_run(ns: argparse.Namespace, extra: list[str]) -> int:
    bench = suite.get(ns.name)
    if any(a in ("-h", "--help") for a in extra):
        return run_help(bench)
    return execute(
        plan_steps([bench.name], options(ns, extra), skip_jev_only=False), options(ns, extra), dry_run=ns.dry_run, yes=ns.yes
    )


def cmd_all(ns: argparse.Namespace, extra: list[str]) -> int:
    if ns.include:
        names = [suite.get(n.strip()).name for n in ns.include.split(",") if n.strip()]
    else:
        names = [b.name for b in suite.SUITE if b.in_all]
    opts = options(ns, extra)
    return execute(plan_steps(names, opts, skip_jev_only=True), opts, dry_run=ns.dry_run, yes=ns.yes)


def draw_figures(out_dir: Path | None = None) -> int:
    """Run bench/report/plots.py on bench/results; it draws into bench/figures, or into `out_dir` when given."""
    env = {**os.environ, "PYTHONPATH": os.pathsep.join(str(p) for p in suite.SEARCH_PATH)}
    env.pop("JEPHOS_BENCH_RESULTS", None)
    env.pop("JEPHOS_BENCH_FIGURES", None)
    if out_dir is not None:
        env["JEPHOS_BENCH_FIGURES"] = str(out_dir)
    print("$ python bench/report/plots.py" + (f"  # into {out_dir}" if out_dir else ""), flush=True)
    done = subprocess.run([sys.executable, str(BENCH / "report/plots.py")], env=env, cwd=ROOT, capture_output=out_dir is not None)
    if done.returncode and out_dir is not None:
        print(done.stdout.decode(errors="replace") + done.stderr.decode(errors="replace"), file=sys.stderr)
    return done.returncode


def cmd_report(ns: argparse.Namespace) -> int:
    suite.add_to_sys_path()
    if ns.no_figures and not ns.check:
        raise SystemExit("--no-figures goes with --check")
    if ns.write or ns.check:
        import blocks
        import report

        if ns.results:
            report.use_results(ns.results)
        page = ns.file or report.PAGE
        if ns.check:
            if ns.results and not ns.no_figures:
                print("--results given: the figures, drawn from bench/results, are not compared", flush=True)
            return report.check(page, draw=None if ns.no_figures or ns.results else draw_figures)
        try:
            report.validate(report.read(page))  # before redrawing the figures, so a broken page fails fast
        except blocks.BlockError as e:
            print(f"{page}: {e}", file=sys.stderr)
            return 1
        if ns.results or ns.file:
            print("--results or --file given: the figures are not redrawn", flush=True)
        else:
            code = draw_figures()
            if code:
                return code
        return report.write(page)
    import iterations
    import pareto_data

    with pareto_data.extra_models():
        groups = pareto_data.run_groups()
    rows = [["primitive", "dataset (metric)", "model", "brute force", "cheapest within 3%", "score", "token saving"]]
    for g in sorted(groups, key=lambda g: (g["prim"], g["model"])):
        if ns.model and ns.model not in g["model"]:
            continue
        brute = next(r for r in g["rows"] if r["kind"] == "brute")
        pick = next((r for r in g["rows"] if r["pick"]), None)
        prim, dataset, metric = pareto_data.SERIES[g["prim"]]
        rows.append(
            [
                prim,
                f"{dataset} ({metric})",
                g["model"],
                f"{brute['score']:.3f}",
                pick["name"] if pick else "none",
                f"{pick['score']:.3f}" if pick else "-",
                f"{1 - pick['tokens'] / brute['tokens']:.0%}" if pick else "-",
            ]
        )
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    for i, r in enumerate(rows):
        print("  ".join(c.ljust(w) for c, w in zip(r, widths, strict=True)).rstrip())
        if i == 0:
            print("  ".join("-" * w for w in widths))
    print("\niterations (one data sample each, by benchmark, model and sample size):")
    for r in iterations.summarize(model=ns.model):
        line = f"  {r['bench']:26} {r['model']:30} {iterations.size_label(r['size']):28} {r['iterations']} (seeds {r['seeds']})"
        if r["iterations"] > 1:
            keeps = ", ".join(f"{k} {a}/{n}" for k, (a, n) in r["keeps"].items())
            line += f"  brute force {r['brute_mean']:.3f} [{r['brute_min']:.3f}, {r['brute_max']:.3f}]  within 3%: {keeps}"
        print(line)
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("list", help="the benchmarks, their tiers, requirements and estimated cost")

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--tier", choices=("reference", "small"), default="reference")
        p.add_argument("--iterations", type=int, default=1, help="independent runs, iteration i at seed base + i")
        size = p.add_mutually_exclusive_group()
        size.add_argument("--limit", type=int, default=None, help="cap the primary sample at N (output under bench/.smoke)")
        size.add_argument("--smoke", action="store_true", help="each benchmark's tiny registry N (output under bench/.smoke)")
        p.add_argument("--vendor", default=None)
        p.add_argument("--model", default=None)
        p.add_argument("--price-per-mtok", type=float, default=None, help="USD per million input tokens for this model")
        p.add_argument("--max-usd", type=float, default=None, help="total cap, split across the runs")
        p.add_argument("--force", action="store_true", help="rerun even when the result file exists")
        p.add_argument("--yes", action="store_true", help="do not ask before live runs")
        p.add_argument("--dry-run", action="store_true", help="print the plan and commands only")

    run = sub.add_parser("run", help="run one benchmark; script arguments go after --")
    run.add_argument("name")
    common(run)
    every = sub.add_parser("all", help="run every live benchmark (or --include a,b) in requirement order")
    every.add_argument("--include", default=None, help="comma-separated benchmark names (any kind)")
    common(every)
    report = sub.add_parser("report", help="compare models found in bench/results, or update and check RESULTS.md")
    report.add_argument("--model", default=None, help="only models whose id contains this")
    action = report.add_mutually_exclusive_group()
    action.add_argument("--write", action="store_true", help="redraw the figures and rewrite the generated blocks of RESULTS.md")
    action.add_argument(
        "--check", action="store_true", help="check RESULTS.md and the figures against the results; writes nothing"
    )
    report.add_argument("--no-figures", action="store_true", help="with --check: skip redrawing the figures to compare them")
    report.add_argument("--file", type=Path, default=None, help="the page to write or check (default bench/RESULTS.md)")
    report.add_argument("--results", type=Path, default=None, help="build the blocks from this directory, not bench/results")
    return parser


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    extra: list[str] = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1 :]
    ns = build_parser().parse_args(argv)
    if ns.command == "list":
        return cmd_list(ns)
    if ns.command == "report":
        return cmd_report(ns)
    if extra and ns.command == "all":
        raise SystemExit("`all` takes no script arguments after --; use --vendor, --model, --price-per-mtok, --max-usd")
    return cmd_run(ns, extra) if ns.command == "run" else cmd_all(ns, extra)


if __name__ == "__main__":
    sys.exit(main())
