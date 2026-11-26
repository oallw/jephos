"""Draw the figures embedded in bench/RESULTS.md from bench/results.

    uv run --group bench python bench/plots.py

One figure per primitive plus an overview. Colours: the brute force is always near-black, reshapes are blue, the starred (best non-brute-force)
row is orange, a second model is aqua; the three hues pass the palette validator for scatter use. Every figure has a takeaway title, direct labels
and a recessive grid, and is saved at 200 dpi under bench/figures.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).parent
RESULTS = HERE / "results"
OUT = HERE / "figures"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e3e2dd"
BLUE, ORANGE, AQUA, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#9a9a96"
TOLERANCE = 0.97
PRICE = 0.042 / 1e6

plt.rcParams.update(
    {
        "font.size": 9,
        "axes.edgecolor": GRID,
        "axes.labelcolor": MUTED,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.titlesize": 10.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "figure.facecolor": "#fcfcfb",
        "axes.facecolor": "#fcfcfb",
        "savefig.facecolor": "#fcfcfb",
    }
)


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def runs(bench: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((RESULTS / "runs").glob(f"{bench}.*.json"))]


def save(fig: plt.Figure, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / f"{name}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def label(ax: plt.Axes, x: float, y: float, text: str, dx: float = 6, dy: float = 6, color: str = INK, ha: str = "left") -> None:
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points", fontsize=8, color=color, ha=ha)


# ---------------------------------------------------------------------------------------------------------------------------
# overview


def overview() -> None:
    pts: list[tuple[str, float, float, str]] = []  # label, cost ratio, score ratio, colour

    f = load("filter-packing")["runs"]
    p = f["pack_100"]
    pts.append(
        (
            "filter: 100 per request",
            p["input_tokens"] / f["pack_1_run_a"]["input_tokens"],
            p["auroc_vs_gold"] / f["pack_1_run_a"]["auroc_vs_gold"],
            ORANGE,
        )
    )

    lab = load("label-fit")["runs"]
    ref = lab["all_options"]
    for k, colour in ((20, ORANGE), (80, BLUE)):
        r = lab[f"options_per_judgment_{k}"]
        pts.append(
            (
                f"label: {k} options",
                r["input_tokens"] / ref["input_tokens"],
                r["accuracy_in_scope"] / ref["accuracy_in_scope"],
                colour,
            )
        )

    rk = load("scifact-rank")["by_n"]["100"]["variants"]
    base = rk["one_judgment_per_pair"]
    for key, name, colour in (
        ("one_choice_over_n", "rank: one Choice, N=100", ORANGE),
        ("windowed_choice_cap_50", "rank: windows, N=100", BLUE),
    ):
        r = rk[key]
        pts.append((name, r["input_tokens"] / base["input_tokens"], r["ndcg10"] / base["ndcg10"], colour))

    g = load("group-clinc")["results"]
    a = g["all_pairs"]
    for k, colour in ((6, ORANGE), (12, BLUE)):
        r = g[f"neighbours_{k}"]
        pts.append(
            (
                f"group: {k} neighbours",
                r["input_tokens"] / a["input_tokens"],
                r["adjusted_rand_index"] / a["adjusted_rand_index"],
                colour,
            )
        )

    top = 108.0
    fig, ax = plt.subplots(figsize=(6.8, 4.6))
    ax.axhspan(80, TOLERANCE * 100, color="#f1e2dc", alpha=0.6, lw=0)
    ax.text(0.031, TOLERANCE * 100 - 0.6, "shaded: more than 3% below the brute force", fontsize=8, color=MUTED, va="top")
    ax.scatter([1], [100], marker="*", s=220, color=INK, zorder=5)
    label(ax, 1, 100, "brute force\n(cost 100%, score 100%)", dx=0, dy=-32, ha="center")
    offsets = {
        "filter: 100 per request": (-6, 8, "right"),
        "label: 80 options": (-6, -16, "right"),
        "label: 20 options": (8, -3, "left"),
        "rank: one Choice, N=100": (0, 9, "center"),
        "rank: windows, N=100": (0, 9, "center"),
    }
    for name, x, y, colour in pts:
        dx, dy, ha = offsets.get(name, (7, 6, "left"))
        if y * 100 > top:
            ax.scatter([x], [top], marker="^", s=46, color=colour, zorder=4, edgecolor="#fcfcfb", linewidth=1.2)
            label(ax, x, top, f"{name}: {y * 100:.0f}% (off scale)", dx=7, dy=-11)
        else:
            ax.scatter([x], [y * 100], s=46, color=colour, zorder=4, edgecolor="#fcfcfb", linewidth=1.2)
            label(ax, x, y * 100, name, dx=dx, dy=dy, ha=ha)
    ax.set_xscale("log")
    ax.set_xlim(0.03, 1.6)
    ax.set_ylim(92, 109)
    ticks = [0.05, 0.1, 0.2, 0.5, 1.0]
    ax.set_xticks(ticks, [f"{t * 100:.0f}%" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel("cost as a share of the brute force's (input tokens; lower is cheaper)")
    ax.set_ylabel("score as a share of the brute force's (%)")
    ax.set_title("Most reshapes cost a fraction of the brute force and keep its score")
    save(fig, "overview")


# ---------------------------------------------------------------------------------------------------------------------------
# filter


def filter_fig() -> None:
    d = load("filter-packing")
    r0 = d["runs"]
    names = ["pack_1_run_a", "pack_1_run_b", "pack_5", "pack_25", "pack_100"]
    labels = ["brute\nforce", "repeat\nof it", "5 per\nrequest", "25 per\nrequest", "100 per\nrequest"]
    colours = [INK, GREY, BLUE, BLUE, ORANGE]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.6, 3.6))
    a.grid(axis="x", visible=False)
    b.grid(axis="x", visible=False)
    reqs = [r0[n]["requests"] for n in names]
    a.bar(range(5), reqs, color=colours, width=0.62)
    a.set_yscale("log")
    for i, v in enumerate(reqs):
        a.text(i, v * 1.15, f"{v:,}", ha="center", fontsize=8, color=INK)
    a.set_xticks(range(5), labels, fontsize=7.5)
    a.set_ylabel("requests (log scale)")
    a.set_title("Requests fall about 100-fold")
    a.set_ylim(5, 4000)
    xs = [2, 3, 4]
    flips = [r0[n]["flip_rate"] * 100 for n in names[2:]]
    b.bar(xs, flips, color=colours[2:], width=0.62)
    noise = r0["pack_1_run_b"]["flip_rate"] * 100
    b.axhline(noise, color=INK, ls="--", lw=1)
    b.text(1.55, noise + 0.04, "brute force asked again", fontsize=7.5, ha="left", color=INK, va="bottom")
    for x, n, v in zip(xs, names[2:], flips, strict=True):
        b.text(
            x, v + 0.03, f"{round(r0[n]['flip_rate'] * d['n_pairs'])} of {d['n_pairs']:,}", ha="center", fontsize=7.5, color=INK
        )
    for k, run in enumerate(sorted(runs("filter-packing"), key=lambda r: str(r.get("model")))):
        if "liquid" in str(run.get("model")):
            continue
        for x, n in zip(xs, names[2:], strict=True):
            b.scatter(
                [x + (-0.13 if k == 0 else 0.13)],
                [run["runs"][n]["flip_rate"] * 100],
                s=26,
                facecolor="none",
                edgecolor=INK,
                zorder=5,
            )
    b.scatter([], [], s=26, facecolor="none", edgecolor=INK, label="other Jev samples")
    b.legend(fontsize=7.5, frameon=False, loc="upper right")
    b.set_xticks(xs, labels[2:], fontsize=7.5)
    b.set_xlim(1.4, 4.6)
    b.set_ylabel("decisions changed (%)")
    b.set_ylim(0, 1.3)
    b.set_title("Decisions change about as little as on a repeat")
    fig.suptitle(
        "Packing questions into fewer requests changes the answers no more than asking twice does",
        x=0.01,
        ha="left",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.92))
    save(fig, "filter")


# ---------------------------------------------------------------------------------------------------------------------------
# label


def label_fig() -> None:
    d = load("label-fit")
    runs_ = d["runs"]
    ref = runs_["all_options"]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.8, 3.9))
    ks = [5, 10, 20, 40, 80]
    best_k = min(
        (k for k in ks if runs_[f"options_per_judgment_{k}"]["accuracy_in_scope"] >= TOLERANCE * ref["accuracy_in_scope"]),
        default=None,
        key=lambda k: runs_[f"options_per_judgment_{k}"]["cost_usd"],
    )
    a.axhspan(0, TOLERANCE * ref["accuracy_in_scope"], color="#f1e2dc", alpha=0.6, lw=0)
    a.scatter([1], [ref["accuracy_in_scope"]], marker="*", s=200, color=INK, zorder=5)
    label(a, 1, ref["accuracy_in_scope"], "all 150 options\n(brute force)", dx=0, dy=-30, ha="center")
    for k in ks:
        r = runs_[f"options_per_judgment_{k}"]
        x = r["input_tokens"] / ref["input_tokens"]
        a.scatter([x], [r["accuracy_in_scope"]], s=44, color=ORANGE if k == best_k else BLUE, zorder=4, edgecolor="#fcfcfb")
        label(a, x, r["accuracy_in_scope"], f"{k} options" if k in (5, 20) else f"{k}", dx=7, dy={40: 7, 80: 7}.get(k, -3))
    plan_k = d["plan"]["knobs"]["options_per_judgment"]
    r = runs_["with_fitted_plan"]
    a.scatter(
        [r["input_tokens"] / ref["input_tokens"]],
        [r["accuracy_in_scope"]],
        marker="D",
        s=40,
        facecolor="none",
        edgecolor=INK,
        zorder=6,
    )
    label(
        a,
        r["input_tokens"] / ref["input_tokens"],
        r["accuracy_in_scope"],
        f"diamond: the plan the\nfit chose ({plan_k or 'all'} options)",
        dx=8,
        dy=-26,
    )
    a.set_xlim(0, 1.15)
    a.set_ylim(min(0.83, ref["accuracy_in_scope"] - 0.1), ref["accuracy_in_scope"] + 0.03)
    a.set_xlabel("cost relative to showing all options")
    a.set_ylabel("accuracy on in-scope utterances")
    a.set_title("Accuracy against cost")
    a.text(0.02, a.get_ylim()[0] + 0.004, "shaded: more than 3% below brute force", fontsize=7.5, color=MUTED)
    cands = d["plan"]["candidates"]
    m = d["measured_on_held_out"]
    shown = [c for c in cands if str(c["options_per_judgment"]) in m]
    xs = [c["estimate"] for c in shown]
    ys = [m[str(c["options_per_judgment"])]["accuracy_kept_vs_gold_in_scope"] for c in shown]
    lows = [c["lower_bound"] if c["lower_bound"] is not None else c["estimate"] for c in shown]
    lo = min(lows + ys) - 0.02
    b.plot([lo, 1.02], [lo, 1.02], color=GREY, lw=1, ls="--")
    b.text(0.985, 0.975, "estimate = truth", fontsize=7.5, color=MUTED, rotation=33, ha="center", va="top")
    b.axvline(d["tolerance"], color=INK, lw=1, ls=":")
    b.text(d["tolerance"] + 0.002, lo + 0.004, "0.97 tolerance", fontsize=7.5, color=INK)
    b.errorbar(
        xs,
        ys,
        xerr=[[x - low for x, low in zip(xs, lows, strict=True)], [0] * len(xs)],
        fmt="none",
        ecolor=GREY,
        elinewidth=1.4,
        capsize=2,
        zorder=3,
    )
    b.scatter(xs, ys, s=44, color=BLUE, zorder=4, edgecolor="#fcfcfb")
    for c, x, y in zip(shown, xs, ys, strict=True):
        label(b, x, y, f"{c['options_per_judgment']}", dx=6, dy=4)
    b.set_xlim(lo, 1.02)
    b.set_ylim(lo, 1.03)
    b.set_xlabel("what the fit estimated, without labels (bar: lower bound)")
    b.set_ylabel("accuracy actually kept, with labels")
    b.set_title("Estimate against truth")
    fig.suptitle(
        "Label: fewer options keep most of the accuracy at a fraction of the cost",
        x=0.01,
        ha="left",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "label")


# ---------------------------------------------------------------------------------------------------------------------------
# rank


def rank_fig() -> None:
    d = load("scifact-rank")["by_n"]
    keys = (("one_choice_over_n", "one Choice"), ("windowed_choice_cap_50", "windows"))
    rows = []
    for n, x in d.items():
        for key, name in keys:
            r = x["variants"].get(key)
            if r is not None:
                ref = x["variants"]["one_judgment_per_pair"]
                rows.append(
                    (
                        n,
                        key,
                        f"N={n}: {name}",
                        r["ndcg10_minus_per_pair_mean_ci95"],
                        r["input_tokens"] / ref["input_tokens"],
                        r["requests"] / ref["requests"],
                    )
                )
    fig, (a, b) = plt.subplots(1, 2, figsize=(8.2, 3.7), sharey=True, gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.12})
    ys = list(range(len(rows)))[::-1]
    a.axvspan(-0.15, -0.03 * 0.74, color="#f1e2dc", alpha=0.6, lw=0)
    a.text(-0.118, ys[0] + 0.45, "shaded: more than 3% worse", fontsize=7, color=MUTED, va="bottom")
    a.axvline(0, color=INK, lw=1)
    y_of = {(r[0], r[1]): y for y, r in zip(ys, rows, strict=True)}
    for y, (n, key, name, ci, _, _) in zip(ys, rows, strict=True):
        a.plot([ci[1], ci[2]], [y, y], color=BLUE, lw=2, solid_capstyle="round")
        a.scatter(
            [ci[0]], [y], s=42, facecolor="none" if key.startswith("windowed") else BLUE, edgecolor=BLUE, linewidth=1.5, zorder=4
        )
    for run in runs("scifact-rank"):
        colour, marker = (AQUA, "s") if "liquid" in str(run.get("model")) else (GREY, "D")
        for n, x in run["by_n"].items():
            for key, _ in keys:
                r = x["variants"].get(key)
                if r is not None and (n, key) in y_of and "ndcg10_minus_per_pair_mean_ci95" in r:
                    a.scatter(
                        [r["ndcg10_minus_per_pair_mean_ci95"][0]], [y_of[(n, key)]], s=20, marker=marker, color=colour, zorder=5
                    )
    a.scatter([], [], s=20, marker="D", color=GREY, label="other Jev samples")
    a.scatter([], [], s=20, marker="s", color=AQUA, label="second model")
    a.legend(fontsize=7, frameon=False, loc="upper right")
    a.set_yticks(ys, [r[2] for r in rows], fontsize=8)
    a.set_xlim(-0.12, 0.12)
    a.set_xlabel("nDCG@10 minus the per-pair run\n(bar: 95% interval; hollow: windows)")
    a.set_title("Quality: every interval includes 0")
    b.axvline(1, color=INK, lw=1, ls="--")
    for y, (_, _, _, _, cost, req) in zip(ys, rows, strict=True):
        b.barh(y + 0.17, cost, height=0.3, color=BLUE)
        b.barh(y - 0.17, req, height=0.3, color=GREY)
        b.text(cost + 0.04, y + 0.17, f"{cost:.2f}", fontsize=7.5, va="center")
        b.text(req + 0.04, y - 0.17, f"{req:.2f}", fontsize=7.5, va="center")
    b.set_xlim(0, 3.2)
    b.set_xlabel("relative to the per-pair run\n(1.0 = same; dashed)")
    b.set_title("Cost and requests")
    b.legend(
        handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE), plt.Rectangle((0, 0), 1, 1, color=GREY)],
        labels=["cost (tokens)", "requests"],
        loc="lower right",
        fontsize=7.5,
        frameon=False,
    )
    fig.suptitle(
        "Rank: one question over all candidates matches one judgment per candidate, with fewer requests",
        x=0.01,
        ha="left",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "rank")


# ---------------------------------------------------------------------------------------------------------------------------
# group


def group_fig() -> None:
    fig, ax = plt.subplots(figsize=(6.8, 4.3))
    series = [("Jev, seed 0 (192 items)", load("group-clinc"), BLUE, "o", True)]
    for r in runs("group-clinc"):
        if "liquid" in str(r.get("model")):
            series.append((f"second model, seed {r.get('seed')} ({r.get('items')} items)", r, AQUA, "s", True))
        else:
            series.append((f"Jev, seed {r.get('seed')} ({r.get('items')} items)", r, BLUE, "o", False))
    ax.axhspan(0.5, TOLERANCE, color="#f1e2dc", alpha=0.6, lw=0)
    ax.scatter([1], [1.0], marker="*", s=200, color=INK, zorder=6)
    label(ax, 1, 1.0, "brute force:\nevery pair", dx=-8, dy=-26, ha="right")
    for name, d, colour, marker, filled in series:
        res = d["results"]
        base = res["all_pairs"]["adjusted_rand_index"]
        ks = [k for k in res if k != "all_pairs"]
        xs = [res[k]["share_of_all_pairs"] for k in ks]
        ys = [res[k]["adjusted_rand_index"] / base for k in ks]
        ax.plot(xs, ys, color=colour, marker=marker, ms=6, lw=1.3, mfc=colour if filled else "none", label=name)
        if name.startswith("Jev, seed 0"):
            for x, y, k in zip(xs, ys, ks, strict=True):
                label(ax, x, y, k.replace("neighbours_", "k="), dx=5, dy=6)
    ax.set_xscale("log")
    ax.set_xlim(0.015, 1.3)
    ax.set_ylim(0.55, 1.2)
    ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5, 1.0], ["2%", "5%", "10%", "20%", "50%", "100%"])
    ax.minorticks_off()
    ax.set_xlabel("share of all pairs judged (k = neighbours judged per item)")
    ax.set_ylabel("ARI as a share of the same run's all-pairs ARI\n(above 100%: scored higher than judging every pair)")
    ax.text(0.016, 0.965, "shaded: more than 3% below the brute force", fontsize=7.5, color=MUTED, va="top")
    ax.legend(loc="lower right", fontsize=7.5, frameon=False)
    ax.set_title("Group: judging 5-10% of the pairs scores about as well as judging all of them")
    save(fig, "group")


# ---------------------------------------------------------------------------------------------------------------------------
# minimize


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def minimize_fig() -> None:
    d = load("minimize-sim")
    res = d["results"]
    trials = d["trials"]
    cells: dict[tuple[int, float, int], dict] = {}
    for key, r in res.items():
        p = dict(x.split("=") for x in key.split(","))
        cells[(int(p["n"]), float(p["noise"]), int(p.get("votes", 1)))] = r
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.8, 3.8))
    ns = sorted({k[0] for k in cells})
    a.plot(ns, [cells[(n, 0.0, 1)]["sequential_steps"] for n in ns], color=INK, marker="o", label="one question at a time")
    a.plot(ns, [cells[(n, 0.0, 1)]["jephos_steps"] for n in ns], color=BLUE, marker="o", label="a whole round at once")
    a.set_xscale("log")
    a.set_yscale("log")
    a.set_xticks(ns, [str(n) for n in ns])
    a.minorticks_off()
    a.set_xlabel("lines in the input")
    a.set_ylabel("sequential steps (waits for answers)")
    a.set_title("About 6x fewer steps (perfect judge)")
    a.legend(fontsize=7.5, frameon=False, loc="lower right")
    n = 256
    noises = sorted({k[1] for k in cells})

    def line(ys: list[float | None], colour: str, name: str) -> None:
        pts = [(x, y) for x, y in zip(noises, ys, strict=True) if y is not None]
        b.errorbar(
            [p[0] * 100 for p in pts],
            [p[1] * 100 for p in pts],
            yerr=[[(p[1] - wilson(p[1], trials)[0]) * 100 for p in pts], [(wilson(p[1], trials)[1] - p[1]) * 100 for p in pts]],
            color=colour,
            marker="o",
            lw=1.4,
            capsize=2,
            label=name,
        )

    base = cells[(n, 0.02, 1)]
    line(
        [cells[(n, x, 1)]["sequential_exact"] for x in noises],
        INK,
        f"one at a time ({base['sequential_judgments']:.0f} judgments)",
    )
    for v, colour in ((1, "#8fb8ea"), (3, BLUE), (5, "#154a8a")):
        ys = [cells[(n, x, v)]["jephos_exact"] if (n, x, v) in cells else None for x in noises]
        if all(y is None for y in ys):
            continue
        line(ys, colour, f"batched, {v} vote{'s' if v > 1 else ''} (~{cells[(n, 0.02, v)]['jephos_judgments']:.0f} judgments)")
    b.set_xlabel("share of the judge's verdicts that are wrong (%)")
    b.set_ylabel("runs ending on exactly the right lines (%)")
    b.set_ylim(-3, 105)
    b.set_xticks([x * 100 for x in noises], [f"{x * 100:.0f}" for x in noises])
    b.set_title(f"Votes restore exact results ({n} lines, {trials} runs)")
    b.legend(
        fontsize=7,
        frameon=False,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=2,
        title="judgments at 2% noise; bars are 95% intervals",
        title_fontsize=7,
    )
    fig.suptitle(
        "Minimize (simulated judge): batching cuts waiting; votes absorb noise at a price",
        x=0.01,
        ha="left",
        fontsize=10.5,
        fontweight="bold",
    )
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    save(fig, "minimize")


# ---------------------------------------------------------------------------------------------------------------------------
# search


def search_fig() -> None:
    d = load("search-sim")
    n = d["items"]
    by_error: dict[str, list[tuple[int, dict]]] = {}
    for key, r in d["results"].items():
        error, beam = key.split(",")
        by_error.setdefault(error, []).append((int(beam.split("=")[1]), r))
    fig, ax = plt.subplots(figsize=(6.8, 4.1))
    colours = {"error=0.05": "#8fb8ea", "error=0.1": BLUE, "error=0.2": "#154a8a"}
    for error, items in by_error.items():
        items.sort()
        xs = [r["judgments_per_item"] for _, r in items]
        ys = [r["leaf_accuracy"] * 100 for _, r in items]
        err = [1.96 * math.sqrt(r["leaf_accuracy"] * (1 - r["leaf_accuracy"]) / n) * 100 for _, r in items]
        c = colours.get(error, GREY)
        ax.errorbar(
            xs,
            ys,
            yerr=err,
            color=c,
            marker="o",
            lw=1.5,
            capsize=2,
            label=f"{float(error.split('=')[1]) * 100:.0f}% of picks wrong",
        )
        top = max(ys)
        for (b, _), x, y in zip(items, xs, ys, strict=True):
            if y >= 0.97 * top and b == min(bb for (bb, _), yy in zip(items, ys, strict=True) if yy >= 0.97 * top):
                ax.scatter([x], [y], s=110, facecolor="none", edgecolor=ORANGE, linewidth=2, zorder=6)
            label(ax, x, y, f"beam {b}", dx=9, dy=-4)
    ax.set_xlim(1.7, 5.7)
    ax.set_xlabel("judgments per item (cost)")
    ax.set_ylabel("items whose true leaf was found (%)")
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    ax.set_title("Search: a second path repairs most early mistakes; a third adds cost only")
    save(fig, "search")


def main() -> None:
    for fn in (overview, filter_fig, label_fig, rank_fig, group_fig, minimize_fig, search_fig):
        fn()
        print("drew", fn.__name__)


if __name__ == "__main__":
    main()
