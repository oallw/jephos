"""Draw the figures embedded in bench/RESULTS.md from bench/results, with Altair (Vega-Lite) and the theme in bench/theme.py.

    uv run --group bench python bench/plots.py

One figure per primitive plus an overview, each with a takeaway title, direct labels and the brute force marked as a black star or
dashed line. Colours: brute force near-black, a reshape blue, the starred row (the cheapest within 3% of the brute force) vermillion,
a second model bluish green. PNGs go to bench/figures at 2x scale.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import altair as alt
from theme import BAND, BLUE, DARK_BLUE, GREEN, GREY, INK, LIGHT_BLUE, MUTED, STAR, VERMILLION, save, text

HERE = Path(__file__).parent
RESULTS = HERE / "results"
OUT = HERE / "figures"
TOLERANCE = 0.97


def load(name: str) -> dict:
    return json.loads((RESULTS / f"{name}.json").read_text())


def runs(bench: str) -> list[dict]:
    return [json.loads(p.read_text()) for p in sorted((RESULTS / "runs").glob(f"{bench}.*.json"))]


def data(rows: list[dict]) -> alt.Data:
    return alt.Data(values=rows)


def out(chart: alt.TopLevelMixin, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    save(chart, str(OUT / f"{name}.png"))


def panel(chart: alt.Chart | alt.LayerChart, title: str, width: int, height: int) -> alt.Chart | alt.LayerChart:
    return chart.properties(width=width, height=height, title=alt.TitleParams(title, anchor="start", fontSize=12.5, offset=10))


def figure(left: alt.TopLevelMixin, right: alt.TopLevelMixin, title: str, subtitle: str = "") -> alt.TopLevelMixin:
    return (
        alt.hconcat(left, right, spacing=50)
        .resolve_scale(color="independent", shape="independent")
        .properties(title=alt.TitleParams(title, subtitle=subtitle))
        .configure_view(stroke=None)
    )


def hline(y: float, scale: alt.Scale, dash: list[int] | None = None, color: str = INK, width: float = 1.2) -> alt.Chart:
    return (
        alt.Chart(data([{"y": y}]))
        .mark_rule(strokeDash=dash or [5, 4], color=color, strokeWidth=width)
        .encode(y=alt.Y("y:Q", scale=scale))
    )


def vline(x: float, scale: alt.Scale, dash: list[int] | None = None, color: str = INK, width: float = 1.2) -> alt.Chart:
    return (
        alt.Chart(data([{"x": x}]))
        .mark_rule(strokeDash=dash or [5, 4], color=color, strokeWidth=width)
        .encode(x=alt.X("x:Q", scale=scale))
    )


# ---------------------------------------------------------------------------------------------------------------------------
# filter


def filter_fig() -> None:
    d = load("filter-packing")
    r0 = d["runs"]
    n_pairs = d["n_pairs"]
    cats = [
        ("pack_1_run_a", "1", INK),
        ("pack_1_run_b", "1 again", GREY),
        ("pack_5", "5", BLUE),
        ("pack_25", "25", BLUE),
        ("pack_100", "100", VERMILLION),
    ]
    order = [c[1] for c in cats]
    log = alt.Scale(type="log", domain=[5, 5000])
    rows = [{"k": label, "v": r0[key]["requests"], "base": 5, "c": colour} for key, label, colour in cats]
    bars = (
        alt.Chart(data(rows))
        .mark_bar(size=36)
        .encode(
            x=alt.X("k:N", sort=order, axis=alt.Axis(labelAngle=0, title="questions per request")),
            y=alt.Y("v:Q", scale=log, axis=alt.Axis(title="requests (log scale)", values=[10, 100, 1000])),
            y2="base:Q",
            color=alt.Color("c:N", scale=None),
        )
    )
    lab = (
        alt.Chart(data(rows))
        .mark_text(dy=-8, fontSize=11, color=INK)
        .encode(x=alt.X("k:N", scale=alt.Scale(domain=order)), y=alt.Y("v:Q", scale=log), text=alt.Text("v:Q", format=","))
    )
    left = panel(alt.layer(bars, lab), "a   Requests fall about 100-fold", 300, 260)

    ks = [("pack_5", "5"), ("pack_25", "25"), ("pack_100", "100")]
    order2 = [k[1] for k in ks]
    ys = alt.Scale(domain=[0, 1.4])
    flips = [
        {
            "k": label,
            "v": r0[key]["flip_rate"] * 100,
            "t": f"{round(r0[key]['flip_rate'] * n_pairs)} of {n_pairs:,}",
            "c": VERMILLION if key == "pack_100" else BLUE,
        }
        for key, label in ks
    ]
    bars2 = (
        alt.Chart(data(flips))
        .mark_bar(size=40)
        .encode(
            x=alt.X("k:N", scale=alt.Scale(domain=order2), axis=alt.Axis(labelAngle=0, title="questions per request")),
            y=alt.Y("v:Q", scale=ys, axis=alt.Axis(title="decisions changed vs brute force (%)")),
            color=alt.Color("c:N", scale=None),
        )
    )
    noise_pct = r0["pack_1_run_b"]["flip_rate"] * 100
    noise = (
        alt.Chart(data([{"y": noise_pct}]))
        .mark_rule(strokeDash=[5, 4], color=INK, strokeWidth=1.3)
        .encode(y=alt.Y("y:Q", scale=ys))
    )
    note = (
        alt.Chart(data([{"y": noise_pct, "x": "5", "t": "the brute force asked again"}]))
        .mark_text(align="left", dy=-9, dx=-30, fontSize=11, color=INK)
        .encode(x=alt.X("x:N", scale=alt.Scale(domain=order2)), y=alt.Y("y:Q", scale=ys), text="t:N")
    )
    lab2 = (
        alt.Chart(data(flips))
        .mark_text(dy=-8, fontSize=11, color=INK)
        .encode(x=alt.X("k:N", scale=alt.Scale(domain=order2)), y=alt.Y("v:Q", scale=ys), text="t:N")
    )
    others = []
    for run in runs("filter-packing"):
        if "liquid" in str(run.get("model")):
            continue
        for key, label in ks:
            others.append({"k": label, "v": run["runs"][key]["flip_rate"] * 100, "seed": f"seed {run['seed']}"})
    dots = (
        alt.Chart(data(others))
        .mark_point(filled=False, size=70, strokeWidth=1.8, color=INK)
        .encode(
            x=alt.X("k:N", scale=alt.Scale(domain=order2)),
            xOffset=alt.XOffset("seed:N"),
            y=alt.Y("v:Q", scale=ys),
            shape=alt.Shape("seed:N", legend=None),
        )
    )
    legend_note = text(
        0,
        1.33,
        "hollow marks: two other Jev samples",
        dx=0,
        align="left",
        color=MUTED,
        size=10.5,
        x_scale=alt.Scale(domain=[0, 1]),
        y_scale=ys,
    ).encode(x=alt.value(4))
    right = panel(
        alt.layer(bars2, noise, note, lab2, dots, legend_note), "b   Decisions change about as little as on a repeat", 300, 260
    )
    out(
        figure(
            left,
            right,
            "Packing questions into fewer requests changes the answers no more than asking twice does",
            f"{n_pairs:,} claim-abstract pairs, jev-1.14.0. Black: the brute force (1 question per request); grey: the same questions asked again. Vermillion: the cheapest packed row within the repeat's noise.",
        ),
        "filter",
    )


# ---------------------------------------------------------------------------------------------------------------------------
# label


def label_fig() -> None:
    d = load("label-fit")
    runs_ = d["runs"]
    ref = runs_["all_options"]
    ks = [5, 10, 20, 40, 80]
    best = min(
        (k for k in ks if runs_[f"options_per_judgment_{k}"]["accuracy_in_scope"] >= TOLERANCE * ref["accuracy_in_scope"]),
        default=None,
        key=lambda k: runs_[f"options_per_judgment_{k}"]["cost_usd"],
    )
    xs = alt.Scale(domain=[0, 1.12])
    lo = 0.82
    ys = alt.Scale(domain=[lo, ref["accuracy_in_scope"] + 0.03])
    band = (
        alt.Chart(data([{"a": lo, "b": TOLERANCE * ref["accuracy_in_scope"]}]))
        .mark_rect(color=BAND, opacity=0.8)
        .encode(y=alt.Y("a:Q", scale=ys), y2="b:Q")
    )
    rows = [
        {
            "x": runs_[f"options_per_judgment_{k}"]["input_tokens"] / ref["input_tokens"],
            "y": runs_[f"options_per_judgment_{k}"]["accuracy_in_scope"],
            "k": "pick" if k == best else "other",
        }
        for k in ks
    ]
    dots = (
        alt.Chart(data(rows))
        .mark_point(size=110, filled=True, stroke="white", strokeWidth=1.5)
        .encode(
            x=alt.X("x:Q", scale=xs, axis=alt.Axis(title="cost relative to showing all 150 options", format=".1f")),
            y=alt.Y("y:Q", scale=ys, axis=alt.Axis(title="accuracy on in-scope utterances", format=".2f")),
            color=alt.Color("k:N", scale=alt.Scale(domain=["pick", "other"], range=[VERMILLION, BLUE]), legend=None),
        )
    )
    star = (
        alt.Chart(data([{"x": 1.0, "y": ref["accuracy_in_scope"]}]))
        .mark_point(shape=STAR, size=460, filled=True, color=INK)
        .encode(x=alt.X("x:Q", scale=xs), y=alt.Y("y:Q", scale=ys))
    )
    labels = [
        text(
            r["x"],
            r["y"],
            f"{k} options" if k in (5, 20) else str(k),
            dx=10,
            dy={20: 20, 40: -14, 80: -14}.get(k, 0),
            x_scale=xs,
            y_scale=ys,
        )
        for r, k in zip(rows, ks, strict=True)
    ]
    labels.append(
        text(1.0, ref["accuracy_in_scope"], "all 150 options", dy=-26, align="center", weight="bold", x_scale=xs, y_scale=ys)
    )
    plan_k = d["plan"]["knobs"]["options_per_judgment"]
    pr = runs_["with_fitted_plan"]
    diamond = (
        alt.Chart(data([{"x": pr["input_tokens"] / ref["input_tokens"], "y": pr["accuracy_in_scope"]}]))
        .mark_point(shape="diamond", size=130, filled=False, stroke=INK, strokeWidth=1.8)
        .encode(x=alt.X("x:Q", scale=xs), y=alt.Y("y:Q", scale=ys))
    )
    labels.append(
        text(
            pr["input_tokens"] / ref["input_tokens"],
            pr["accuracy_in_scope"],
            f"diamond: the fitted plan ({plan_k or 'all'} options)",
            dx=14,
            dy=22,
            align="left",
            x_scale=xs,
            y_scale=ys,
        )
    )
    left = panel(alt.layer(band, dots, star, diamond, *labels), "a   Accuracy against cost", 330, 290)

    m = d["measured_on_held_out"]
    shown = [c for c in d["plan"]["candidates"] if str(c["options_per_judgment"]) in m]
    est = [
        {
            "k": c["options_per_judgment"],
            "x": c["estimate"],
            "low": c["lower_bound"] if c["lower_bound"] is not None else c["estimate"],
            "y": m[str(c["options_per_judgment"])]["accuracy_kept_vs_gold_in_scope"],
        }
        for c in shown
    ]
    lo2 = min(min(e["low"] for e in est), min(e["y"] for e in est)) - 0.02
    sx = alt.Scale(domain=[lo2, 1.02])
    sy = alt.Scale(domain=[lo2, 1.03])
    diag = (
        alt.Chart(data([{"x": lo2, "y": lo2}, {"x": 1.02, "y": 1.02}]))
        .mark_line(strokeDash=[5, 4], color=GREY, strokeWidth=1.3)
        .encode(x=alt.X("x:Q", scale=sx), y=alt.Y("y:Q", scale=sy))
    )
    tol = vline(d["tolerance"], sx, dash=[2, 3])
    bars = (
        alt.Chart(data(est))
        .mark_rule(color=GREY, strokeWidth=2)
        .encode(x=alt.X("low:Q", scale=sx), x2="x:Q", y=alt.Y("y:Q", scale=sy))
    )
    pts = (
        alt.Chart(data(est))
        .mark_point(size=110, filled=True, color=BLUE, stroke="white", strokeWidth=1.5)
        .encode(
            x=alt.X(
                "x:Q", scale=sx, axis=alt.Axis(title="what the fit estimated, without labels (bar: lower bound)", format=".2f")
            ),
            y=alt.Y("y:Q", scale=sy, axis=alt.Axis(title="accuracy actually kept, with labels", format=".2f")),
        )
    )
    labs = [text(e["x"], e["y"], str(e["k"]), dx=9, dy=-9, x_scale=sx, y_scale=sy) for e in est]
    labs.append(text(d["tolerance"], lo2 + 0.01, "0.97 tolerance", dx=6, x_scale=sx, y_scale=sy))
    labs.append(text(0.995, 0.965, "estimate = truth", dx=0, dy=0, align="center", color=MUTED, x_scale=sx, y_scale=sy))
    right = panel(alt.layer(diag, tol, bars, pts, *labs), "b   The estimate is cautious", 330, 290)
    out(
        figure(
            left,
            right,
            "Label: fewer options keep most of the accuracy at a fraction of the cost",
            "CLINC150, jev-1.14.0, one run. Vermillion: cheapest hand-set count within 3%. Points above the dashed line: the estimate underestimated what was kept.",
        ),
        "label",
    )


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
                    {
                        "cat": f"N={n}: {name}",
                        "key": key,
                        "n": n,
                        "mid": r["ndcg10_minus_per_pair_mean_ci95"][0],
                        "lo": r["ndcg10_minus_per_pair_mean_ci95"][1],
                        "hi": r["ndcg10_minus_per_pair_mean_ci95"][2],
                        "cost": r["input_tokens"] / ref["input_tokens"],
                        "req": r["requests"] / ref["requests"],
                    }
                )
    order = [r["cat"] for r in rows]
    xs = alt.Scale(domain=[-0.13, 0.13])
    band = (
        alt.Chart(data([{"a": -0.13, "b": -0.03 * 0.74}]))
        .mark_rect(color=BAND, opacity=0.8)
        .encode(x=alt.X("a:Q", scale=xs), x2="b:Q")
    )
    zero = vline(0, xs, dash=[1, 0], width=1.3)
    ci = (
        alt.Chart(data(rows))
        .mark_rule(color=BLUE, strokeWidth=3, strokeCap="round")
        .encode(
            y=alt.Y("cat:N", sort=order, axis=alt.Axis(title=None, labelFontSize=11, domain=False, ticks=False)),
            x=alt.X("lo:Q", scale=xs),
            x2="hi:Q",
        )
    )
    pts = (
        alt.Chart(data(rows))
        .mark_point(size=120, filled=True, color=BLUE, stroke="white", strokeWidth=1.5)
        .encode(
            y=alt.Y("cat:N", sort=order),
            x=alt.X(
                "mid:Q",
                scale=xs,
                axis=alt.Axis(
                    title="nDCG@10 minus the per-pair run (bar: 95% interval)", format="+.2f", values=[-0.1, -0.05, 0, 0.05, 0.1]
                ),
            ),
            shape=alt.Shape(
                "key:N",
                scale=alt.Scale(domain=["one_choice_over_n", "windowed_choice_cap_50"], range=["circle", "square"]),
                legend=None,
            ),
        )
    )
    others = []
    for run in runs("scifact-rank"):
        label = "second model" if "liquid" in str(run.get("model")) else "other Jev samples"
        for n, x in run["by_n"].items():
            for key, name in keys:
                r = x["variants"].get(key)
                if r is not None and "ndcg10_minus_per_pair_mean_ci95" in r:
                    others.append({"cat": f"N={n}: {name}", "mid": r["ndcg10_minus_per_pair_mean_ci95"][0], "who": label})
    odots = (
        alt.Chart(data(others))
        .mark_point(size=60, filled=True, opacity=0.9)
        .encode(
            y=alt.Y("cat:N", sort=order),
            x=alt.X("mid:Q", scale=xs),
            color=alt.Color(
                "who:N",
                scale=alt.Scale(domain=["other Jev samples", "second model"], range=[GREY, GREEN]),
                legend=alt.Legend(title=None, orient="top-right"),
            ),
            shape=alt.value("diamond"),
        )
    )
    left_layers = [band, zero, ci, pts, odots]
    left = panel(alt.layer(*left_layers), "a   Quality: every interval includes 0 (shaded: more than 3% worse)", 350, 250)

    long = []
    for r in rows:
        long.append({"cat": r["cat"], "what": "cost (tokens)", "v": r["cost"]})
        long.append({"cat": r["cat"], "what": "requests", "v": r["req"]})
    xs2 = alt.Scale(domain=[0, 3.1])
    bars = (
        alt.Chart(data(long))
        .mark_bar(size=11)
        .encode(
            y=alt.Y("cat:N", sort=order, axis=None),
            yOffset=alt.YOffset("what:N", sort=["cost (tokens)", "requests"]),
            x=alt.X("v:Q", scale=xs2, axis=alt.Axis(title="relative to the per-pair run (1.0 = same)", values=[0, 1, 2, 3])),
            color=alt.Color(
                "what:N",
                scale=alt.Scale(domain=["cost (tokens)", "requests"], range=[BLUE, GREY]),
                legend=alt.Legend(title=None, orient="top-right"),
            ),
        )
    )
    vals = (
        alt.Chart(data(long))
        .mark_text(align="left", dx=5, fontSize=10.5, color=INK)
        .encode(
            y=alt.Y("cat:N", sort=order),
            yOffset=alt.YOffset("what:N", sort=["cost (tokens)", "requests"]),
            x=alt.X("v:Q", scale=xs2),
            text=alt.Text("v:Q", format=".2f"),
        )
    )
    one = vline(1, xs2)
    right = panel(alt.layer(bars, vals, one), "b   Cost and requests", 300, 250)
    out(
        figure(
            left,
            right,
            "Rank: one question over all candidates matches one judgment per candidate, with far fewer requests",
            "SciFact, 50 claims, jev-1.14.0. Square: windows. Diamonds: other samples.",
        ),
        "rank",
    )


# ---------------------------------------------------------------------------------------------------------------------------
# group


def group_fig() -> None:
    series = [("Jev, seed 0 (192 items)", load("group-clinc"), BLUE, "circle", True)]
    for r in runs("group-clinc"):
        if "liquid" in str(r.get("model")):
            series.append(("second model (96 items)", r, GREEN, "square", True))
        else:
            series.append((f"Jev, seed {r.get('seed')} (192 items)", r, LIGHT_BLUE, "circle", False))
    xs = alt.Scale(type="log", domain=[1.5, 150])
    ys = alt.Scale(domain=[55, 120])
    rows = []
    for name, d, colour, shape, _ in series:
        res = d["results"]
        base = res["all_pairs"]["adjusted_rand_index"]
        for k in res:
            if k != "all_pairs":
                rows.append(
                    {
                        "name": name,
                        "x": res[k]["share_of_all_pairs"] * 100,
                        "y": res[k]["adjusted_rand_index"] / base * 100,
                        "k": k.replace("neighbours_", "k="),
                    }
                )
    domain = [s[0] for s in series]
    band = (
        alt.Chart(data([{"a": 55, "b": TOLERANCE * 100}]))
        .mark_rect(color=BAND, opacity=0.8)
        .encode(y=alt.Y("a:Q", scale=ys), y2="b:Q")
    )
    lines = (
        alt.Chart(data(rows))
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("x:Q", scale=xs),
            y=alt.Y("y:Q", scale=ys),
            color=alt.Color(
                "name:N",
                scale=alt.Scale(domain=domain, range=[s[2] for s in series]),
                legend=alt.Legend(title=None, orient="bottom-right"),
            ),
        )
    )
    pts = (
        alt.Chart(data(rows))
        .mark_point(size=100, filled=True, stroke="white", strokeWidth=1.2)
        .encode(
            x=alt.X(
                "x:Q",
                scale=xs,
                axis=alt.Axis(
                    values=[2, 5, 10, 20, 50, 100],
                    labelExpr="datum.value + '%'",
                    title="share of all pairs judged (k = neighbours judged per item)",
                ),
            ),
            y=alt.Y(
                "y:Q",
                scale=ys,
                axis=alt.Axis(title="ARI as a share of the same run's all-pairs ARI (%)", values=[60, 80, 100, 120]),
            ),
            color=alt.Color("name:N", scale=alt.Scale(domain=domain, range=[s[2] for s in series]), legend=None),
            shape=alt.Shape("name:N", scale=alt.Scale(domain=domain, range=[s[3] for s in series]), legend=None),
        )
    )
    star = (
        alt.Chart(data([{"x": 100, "y": 100}]))
        .mark_point(shape=STAR, size=480, filled=True, color=INK)
        .encode(x=alt.X("x:Q", scale=xs), y=alt.Y("y:Q", scale=ys))
    )
    labels = [
        text(r["x"], r["y"], r["k"], dx=0, dy=-14, align="center", x_scale=xs, y_scale=ys, size=10.5)
        for r in rows
        if r["name"].startswith("Jev, seed 0")
    ]
    labels.append(text(100, 100, "brute force: every pair", dy=24, align="center", weight="bold", x_scale=xs, y_scale=ys))
    chart = alt.layer(band, lines, pts, star, *labels).properties(
        width=560,
        height=340,
        title=alt.TitleParams(
            "Group: judging 5-10% of the pairs scores about as well as judging all of them",
            subtitle=[
                "CLINC150 utterances, jev-1.14.0 and a second model.",
                "Above 100%: scored higher than judging every pair. Shaded: more than 3% below.",
            ],
        ),
    )
    out(chart, "group")


# ---------------------------------------------------------------------------------------------------------------------------
# minimize


def wilson(p: float, n: int, z: float = 1.96) -> tuple[float, float]:
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def minimize_fig() -> None:
    d = load("minimize-sim")
    trials = d["trials"]
    cells: dict[tuple[int, float, int], dict] = {}
    for key, r in d["results"].items():
        p = dict(x.split("=") for x in key.split(","))
        cells[(int(p["n"]), float(p["noise"]), int(p.get("votes", 1)))] = r
    ns = sorted({k[0] for k in cells})
    rows = []
    for n in ns:
        rows.append({"n": n, "steps": cells[(n, 0.0, 1)]["sequential_steps"], "who": "one question at a time"})
        rows.append({"n": n, "steps": cells[(n, 0.0, 1)]["jephos_steps"], "who": "a whole round at once"})
    xs = alt.Scale(type="log", domain=[48, 1400])
    ys = alt.Scale(type="log", domain=[8, 180])
    line = (
        alt.Chart(data(rows))
        .mark_line(point=alt.OverlayMarkDef(size=90, filled=True), strokeWidth=2.2)
        .encode(
            x=alt.X("n:Q", scale=xs, axis=alt.Axis(values=ns, title="lines in the input")),
            y=alt.Y("steps:Q", scale=ys, axis=alt.Axis(values=[10, 20, 50, 100], title="sequential steps (waits for answers)")),
            color=alt.Color(
                "who:N",
                scale=alt.Scale(domain=["one question at a time", "a whole round at once"], range=[INK, BLUE]),
                legend=alt.Legend(title=None, orient="top-left"),
            ),
        )
    )
    left = panel(line, "a   About 6x fewer steps (perfect judge)", 300, 270)

    n = 256
    noises = sorted({k[1] for k in cells})
    series = [("one at a time", INK, lambda x: cells[(n, x, 1)]["sequential_exact"], cells[(n, 0.02, 1)]["sequential_judgments"])]
    for v, colour in ((1, LIGHT_BLUE), (3, BLUE), (5, DARK_BLUE)):
        if (n, noises[0], v) in cells:
            series.append(
                (
                    f"batched, {v} vote{'s' if v > 1 else ''}",
                    colour,
                    (lambda x, v=v: cells[(n, x, v)]["jephos_exact"]),
                    cells[(n, 0.02, v)]["jephos_judgments"],
                )
            )
    rows2 = []
    for name, _, fn, judg in series:
        label = f"{name} (~{judg:.0f} judgments)"
        for x in noises:
            p = fn(x)
            lo, hi = wilson(p, trials)
            rows2.append({"who": label, "noise": x * 100, "p": p * 100, "lo": lo * 100, "hi": hi * 100})
    domain = [f"{s[0]} (~{s[3]:.0f} judgments)" for s in series]
    rng = [s[1] for s in series]
    xs2 = alt.Scale(domain=[-0.4, 5.4])
    ys2 = alt.Scale(domain=[-3, 105])
    col = alt.Color(
        "who:N",
        scale=alt.Scale(domain=domain, range=rng),
        legend=alt.Legend(title="judgments at 2% noise", orient="bottom", columns=2, symbolType="stroke", labelLimit=400),
    )
    lines = (
        alt.Chart(data(rows2))
        .mark_line(point=alt.OverlayMarkDef(size=70, filled=True), strokeWidth=2)
        .encode(
            x=alt.X(
                "noise:Q", scale=xs2, axis=alt.Axis(values=[0, 2, 5], title="share of the judge's verdicts that are wrong (%)")
            ),
            y=alt.Y(
                "p:Q", scale=ys2, axis=alt.Axis(title="runs ending on exactly the right lines (%)", values=[0, 25, 50, 75, 100])
            ),
            color=col,
        )
    )
    right = panel(alt.layer(lines), f"b   Votes restore exact results ({n} lines, {trials} runs)", 340, 270)
    out(
        figure(
            left,
            right,
            "Minimize (simulated judge): batching cuts waiting; repeated votes absorb noise at a price",
            "No model involved: the judge answers correctly except for the stated share of flipped verdicts.",
        ),
        "minimize",
    )


# ---------------------------------------------------------------------------------------------------------------------------
# search


def search_fig() -> None:
    d = load("search-sim")
    n = d["items"]
    rows = []
    for key, r in d["results"].items():
        error, beam = key.split(",")
        e = float(error.split("=")[1])
        err = 1.96 * math.sqrt(r["leaf_accuracy"] * (1 - r["leaf_accuracy"]) / n) * 100
        rows.append(
            {
                "e": f"{e * 100:.0f}% of picks wrong",
                "beam": int(beam.split("=")[1]),
                "x": r["judgments_per_item"],
                "y": r["leaf_accuracy"] * 100,
                "lo": r["leaf_accuracy"] * 100 - err,
                "hi": r["leaf_accuracy"] * 100 + err,
            }
        )
    order = sorted({r["e"] for r in rows}, key=lambda s: int(s.split("%")[0]))
    scale = alt.Scale(domain=order, range=[LIGHT_BLUE, BLUE, DARK_BLUE])
    xs = alt.Scale(domain=[1.7, 5.8])
    ys = alt.Scale(domain=[40, 100])
    lines = (
        alt.Chart(data(rows))
        .mark_line(strokeWidth=2.2, point=alt.OverlayMarkDef(size=90, filled=True))
        .encode(
            x=alt.X("x:Q", scale=xs, axis=alt.Axis(title="judgments per item (cost)", values=[2, 3, 4, 5])),
            y=alt.Y("y:Q", scale=ys, axis=alt.Axis(title="items whose true leaf was found (%)")),
            color=alt.Color("e:N", scale=scale, sort=order, legend=alt.Legend(title=None, orient="top-left")),
        )
    )
    bars = (
        alt.Chart(data(rows))
        .mark_rule(strokeWidth=1.4)
        .encode(x=alt.X("x:Q", scale=xs), y=alt.Y("lo:Q", scale=ys), y2="hi:Q", color=alt.Color("e:N", scale=scale, legend=None))
    )
    picks = []
    for e in order:
        items = sorted((r for r in rows if r["e"] == e), key=lambda r: r["beam"])
        top = max(r["y"] for r in items)
        picks.append(next(r for r in items if r["y"] >= 0.97 * top))
    rings = (
        alt.Chart(data(picks))
        .mark_point(size=260, filled=False, stroke=VERMILLION, strokeWidth=2.4)
        .encode(x=alt.X("x:Q", scale=xs), y=alt.Y("y:Q", scale=ys))
    )
    labs = [
        text(r["x"], r["y"], f"beam {r['beam']}", dx=12, dy=14, x_scale=xs, y_scale=ys, size=10.5)
        for r in rows
        if r["e"] == order[-1] or r["beam"] == 3 or r["e"] == order[0]
    ]
    chart = alt.layer(bars, lines, rings, *labs).properties(
        width=560,
        height=340,
        title=alt.TitleParams(
            "Search: a second path repairs most early mistakes; a third adds cost only",
            subtitle=[
                f"Simulated chooser, {d['leaves']} leaves, {n} items; bars are 95% binomial intervals. Vermillion ring: narrowest beam within 3% of the best.",
                "No brute force exists: one question holds at most 255 options.",
            ],
        ),
    )
    out(chart, "search")


# ---------------------------------------------------------------------------------------------------------------------------
# all primitives on one Pareto-style chart: absolute score against ground truth versus total input tokens

SECOND = "d1.2-ultra"
JEV = "jev-1.14.0"
PRIMS = {
    "filter": BLUE,
    "filter 2": BLUE,
    "label": VERMILLION,
    "label 2": VERMILLION,
    "rank": GREEN,
    "group": "#CC79A7",
    "match": "#E69F00",
    "match 2": "#E69F00",
    "search": "#7B3294",
}
# series id -> (primitive, dataset, metric); a primitive with two datasets keeps one colour
SERIES = {
    "filter": ("filter", "SciFact", "AUROC"),
    "filter 2": ("filter", "O*NET", "agreement"),
    "label": ("label", "CLINC150", "accuracy"),
    "label 2": ("label", "When2Call", "accuracy"),
    "rank": ("rank", "SciFact", "nDCG@10"),
    "group": ("group", "CLINC150", "ARI"),
    "match": ("match", "Abt-Buy", "F1"),
    "match 2": ("match", "Amazon-Google", "F1"),
    "search": ("search", "20 Newsgroups", "accuracy"),
}
_names = ["'{} ({}, {})'".format(*v) for v in SERIES.values()]
LEGEND_EXPR = " : ".join(f"datum.label == '{k}' ? {n}" for (k, _), n in zip(SERIES.items(), _names, strict=True)) + " : ''"
SCORE_NAME = {"filter": "AUROC", "label": "accuracy", "rank": "nDCG@10", "group": "ARI", "match": "F1"}


def fit_result(name: str, model: str) -> dict | None:
    """The fit benchmark result for a model: the primary file for Jev, the matching run file for the second model."""
    if model == JEV:
        path = RESULTS / f"{name}.json"
        return json.loads(path.read_text()) if path.exists() else None
    for run in runs(name):
        if "liquid" in str(run.get("model")):
            return run
    return None


def run_groups() -> list[dict]:
    """One group per (primitive, model): the brute force, the reshapes, the fitted plan if any, and the cheapest reshape within 3%."""
    groups: list[dict] = []

    def add(prim: str, model: str, rows: list[dict]) -> None:
        bf = next(r for r in rows if r["kind"] == "brute")
        ok = [r for r in rows if r["kind"] == "reshape" and r["score"] >= TOLERANCE * bf["score"] and r["tokens"] < bf["tokens"]]
        best = min(ok, key=lambda r: r["tokens"]) if ok else None
        for r in rows:
            r["pick"] = r is best
        groups.append({"prim": prim, "model": model, "rows": rows})

    for model, d in ((JEV, load("filter-packing")), (SECOND, runs("filter-packing")[-1])):
        r = d["runs"]
        rows = [
            {
                "name": "1 per request",
                "kind": "brute",
                "tokens": r["pack_1_run_a"]["input_tokens"],
                "score": r["pack_1_run_a"]["auroc_vs_gold"],
            }
        ]
        rows += [
            {
                "name": f"{n} per request",
                "kind": "reshape",
                "tokens": r[f"pack_{n}"]["input_tokens"],
                "score": r[f"pack_{n}"]["auroc_vs_gold"],
            }
            for n in (5, 25, 100)
        ]
        fit = fit_result("filter-fit", model)
        if fit:
            fr = fit["runs"]["with_fitted_plan"]
            rows.append(
                {
                    "name": f"fitted plan ({fit['plan']['knobs']['pack_size']} per request)",
                    "kind": "fitted",
                    "tokens": fr["input_tokens"],
                    "score": fr["auroc_vs_gold"],
                }
            )
        add("filter", model, rows)
    for model, d in ((JEV, load("label-fit")), (SECOND, next(x for x in runs("label-fit") if "liquid" in str(x.get("model"))))):
        r = d["runs"]
        rows = [
            {
                "name": "all options",
                "kind": "brute",
                "tokens": r["all_options"]["input_tokens"],
                "score": r["all_options"]["accuracy_in_scope"],
            }
        ]
        rows += [
            {
                "name": f"{k} options",
                "kind": "reshape",
                "tokens": r[f"options_per_judgment_{k}"]["input_tokens"],
                "score": r[f"options_per_judgment_{k}"]["accuracy_in_scope"],
            }
            for k in (5, 10, 20, 40, 80)
        ]
        plan_k = d["plan"]["knobs"]["options_per_judgment"]
        if plan_k:
            rows.append(
                {
                    "name": "fitted plan",
                    "kind": "fitted",
                    "tokens": r["with_fitted_plan"]["input_tokens"],
                    "score": r["with_fitted_plan"]["accuracy_in_scope"],
                }
            )
        add("label", model, rows)
    for model, d, n in (
        (JEV, load("scifact-rank"), "100"),
        (SECOND, next(x for x in runs("scifact-rank") if "liquid" in str(x.get("model"))), "50"),
    ):
        v = d["by_n"][n]["variants"]
        rows = [
            {
                "name": f"per pair (N={n})",
                "kind": "brute",
                "tokens": v["one_judgment_per_pair"]["input_tokens"],
                "score": v["one_judgment_per_pair"]["ndcg10"],
            }
        ]
        rows.append(
            {
                "name": "one Choice",
                "kind": "reshape",
                "tokens": v["one_choice_over_n"]["input_tokens"],
                "score": v["one_choice_over_n"]["ndcg10"],
            }
        )
        if "windowed_choice_cap_50" in v:
            rows.append(
                {
                    "name": "windows",
                    "kind": "reshape",
                    "tokens": v["windowed_choice_cap_50"]["input_tokens"],
                    "score": v["windowed_choice_cap_50"]["ndcg10"],
                }
            )
        add("rank", model, rows)
    for model, d in (
        (JEV, load("group-criteria")),
        (SECOND, next(x for x in runs("group-criteria") if "liquid" in str(x.get("model")))),
    ):
        res = d["runs"]
        rows = [
            {
                "name": "all pairs",
                "kind": "brute",
                "tokens": res["all_pairs"]["input_tokens"],
                "score": res["all_pairs"]["adjusted_rand_index"],
            }
        ]
        rows += [
            {
                "name": f"{k} neighbours",
                "kind": "reshape",
                "tokens": res[f"neighbours_{k}"]["input_tokens"],
                "score": res[f"neighbours_{k}"]["adjusted_rand_index"],
            }
            for k in (3, 6, 12)
        ]
        if "with_fitted_plan" in res:
            rows.append(
                {
                    "name": f"fitted plan ({res['with_fitted_plan']['neighbours']} neighbours)",
                    "kind": "fitted",
                    "tokens": res["with_fitted_plan"]["input_tokens"],
                    "score": res["with_fitted_plan"]["adjusted_rand_index"],
                }
            )
        add("group", model, rows)
    for model, d in (
        (JEV, load("match-abtbuy")),
        (SECOND, next((x for x in runs("match-abtbuy") if "liquid" in str(x.get("model"))), None)),
    ):
        if d is None:
            continue
        r = d["runs"]
        rows = [{"name": "all pairs", "kind": "brute", "tokens": r["all_pairs"]["input_tokens"], "score": r["all_pairs"]["f1"]}]
        rows += [
            {
                "name": f"{k} nearest",
                "kind": "reshape",
                "tokens": r[f"neighbours_{k}"]["input_tokens"],
                "score": r[f"neighbours_{k}"]["f1"],
            }
            for k in (1, 3, 5, 10)
        ]
        if "with_fitted_plan" in r:
            rows.append(
                {
                    "name": "fitted plan",
                    "kind": "fitted",
                    "tokens": r["with_fitted_plan"]["input_tokens"],
                    "score": r["with_fitted_plan"]["f1"],
                }
            )
        add("match", model, rows)
    for model, d in (
        (JEV, load("onet-questions")),
        (SECOND, next((x for x in runs("onet-questions") if "liquid" in str(x.get("model"))), None)),
    ):
        if d is None:
            continue
        r = d["runs"]
        rows = [
            {
                "name": "1 per request",
                "kind": "brute",
                "tokens": r["pack_1_run_a"]["input_tokens"],
                "score": r["pack_1_run_a"]["agreement_with_reference"],
            }
        ]
        rows += [
            {
                "name": f"{n} per request",
                "kind": "reshape",
                "tokens": r[f"pack_{n}"]["input_tokens"],
                "score": r[f"pack_{n}"]["agreement_with_reference"],
            }
            for n in (5, 10, 25, 50)
        ]
        add("filter 2", model, rows)
    for model, d in (
        (JEV, load("when2call-pack")),
        (SECOND, next((x for x in runs("when2call-pack") if "liquid" in str(x.get("model"))), None)),
    ):
        if d is None:
            continue
        r = d["runs"]
        rows = [
            {
                "name": "1 per request",
                "kind": "brute",
                "tokens": r["pack_1_run_a"]["input_tokens"],
                "score": r["pack_1_run_a"]["accuracy_vs_gold"],
            }
        ]
        rows += [
            {
                "name": f"{n} per request",
                "kind": "reshape",
                "tokens": r[f"pack_{n}"]["input_tokens"],
                "score": r[f"pack_{n}"]["accuracy_vs_gold"],
            }
            for n in (5, 25)
        ]
        add("label 2", model, rows)
    ng = load("search-newsgroups")
    r = ng["runs"]
    flat = r["flat_choice_over_19_groups"]
    rows = [{"name": "flat Choice", "kind": "brute", "tokens": flat["input_tokens"], "score": flat["leaf_accuracy"]}]
    rows += [
        {
            "name": f"beam {b}",
            "kind": "reshape",
            "tokens": r[f"beam_{b}"]["input_tokens"],
            "score": r[f"beam_{b}"]["leaf_accuracy"],
        }
        for b in (1, 2, 3)
    ]
    rows.append(
        {
            "name": "fitted plan",
            "kind": "fitted",
            "tokens": r["with_fitted_plan"]["input_tokens"],
            "score": r["with_fitted_plan"]["leaf_accuracy"],
        }
    )
    add("search", JEV, rows)
    for model, d in (
        (JEV, next((x for x in runs("match-amazon-google-small") if "jev" in str(x.get("model"))), None)),
        (SECOND, next((x for x in runs("match-amazon-google-small") if "liquid" in str(x.get("model"))), None)),
    ):
        if d is None:
            continue
        r = d["runs"]
        rows = [{"name": "all pairs", "kind": "brute", "tokens": r["all_pairs"]["input_tokens"], "score": r["all_pairs"]["f1"]}]
        rows += [
            {
                "name": f"{k} nearest",
                "kind": "reshape",
                "tokens": r[f"neighbours_{k}"]["input_tokens"],
                "score": r[f"neighbours_{k}"]["f1"],
            }
            for k in (1, 3, 5, 10)
        ]
        if "with_fitted_plan" in r:
            rows.append(
                {
                    "name": "fitted plan",
                    "kind": "fitted",
                    "tokens": r["with_fitted_plan"]["input_tokens"],
                    "score": r["with_fitted_plan"]["f1"],
                }
            )
        add("match 2", model, rows)
    return groups


def halo_text(x: float, y: float, label: str, xs: alt.Scale, ys: alt.Scale, **kw: object) -> alt.LayerChart:
    """A label with a white outline so it stays readable over lines and points."""
    under = text(x, y, label, x_scale=xs, y_scale=ys, **kw).mark_text(
        stroke="white", strokeWidth=3, strokeJoin="round", opacity=1, **_mark_kw(kw)
    )
    over = text(x, y, label, x_scale=xs, y_scale=ys, **kw)
    return alt.layer(under, over)


def _mark_kw(kw: dict) -> dict:
    return {
        "align": kw.get("align", "left"),
        "baseline": "middle",
        "dx": kw.get("dx", 9),
        "dy": kw.get("dy", 0),
        "fontSize": kw.get("size", 11),
        "color": kw.get("color", INK),
        "fontWeight": kw.get("weight", "normal"),
        "lineBreak": "\n",
    }


# label offsets in pixels: (dx, dy, align) for each brute-force start label and each optimum label
START_OFFSET = {
    ("filter", JEV): (16, -4, "left"),
    ("label", JEV): (16, -4, "left"),
    ("rank", JEV): (16, 0, "left"),
    ("group", JEV): (0, 26, "center"),
    ("match", JEV): (0, -26, "center"),
    ("match 2", JEV): (0, -54, "center"),
    ("match 2", SECOND): (0, -30, "center"),
    ("search", JEV): (-16, 24, "right"),
    ("match", SECOND): (20, 30, "right"),
    ("filter", SECOND): (-14, 28, "right"),
    ("label", SECOND): (-18, -30, "right"),
    ("rank", SECOND): (16, 0, "left"),
    ("group", SECOND): (0, -28, "center"),
}
PICK_OFFSET = {
    ("filter", JEV): (0, -16, "center"),
    ("label", JEV): (0, 16, "center"),
    ("rank", JEV): (-10, -15, "right"),
    ("group", JEV): (0, -16, "center"),
    ("match", JEV): (0, 16, "center"),
    ("match 2", SECOND): (26, -18, "left"),
    ("match 2", JEV): (0, 18, "center"),
    ("label 2", JEV): (0, 20, "center"),
    ("filter 2", JEV): (0, -16, "center"),
    ("match", SECOND): (0, -16, "center"),
    ("filter", SECOND): (0, 16, "center"),
    ("label", SECOND): (0, -16, "center"),
    ("rank", SECOND): (-10, 14, "right"),
    ("group", SECOND): (-10, 20, "right"),
}


POINT_RADIUS = 6.8  # pixels: half the 120 px^2 reshape marker plus its white ring
SQUARE_RADIUS = 6.1  # pixels: half the side of the 120 px^2 square marker plus its ring
HEAD_GAP = -2.3
HEAD_TIP = 8.1  # pixels from the arrowhead's centre to its tip (260 px^2 triangle)


# label offsets for the one-model figures, where the model name is not in the label
START_ONE = {
    ("match 2", JEV): (0, -26, "center"),
    ("match", JEV): (-16, 30, "right"),
    ("group", JEV): (16, 28, "left"),
    ("group", SECOND): (0, 32, "center"),
    ("match 2", SECOND): (0, -28, "center"),
    ("label", SECOND): (0, -28, "center"),
}


def pareto_panel(ydom: tuple[float, float], h: int, top: bool, single: bool = False, only: str | None = None) -> alt.LayerChart:
    w = 760
    xdom = (3e3, 1e7)
    xs = alt.Scale(type="log", domain=list(xdom))
    ys = alt.Scale(domain=list(ydom))
    groups = [g for g in run_groups() if only is None or g["model"] == only]
    present = [k for k in PRIMS if any(g["prim"] == k for g in groups)]
    domain, range_ = present, [PRIMS[k] for k in present]

    lg0, lg1 = math.log10(xdom[0]), math.log10(xdom[1])

    def to_px(x: float, y: float) -> tuple[float, float]:
        return (math.log10(x) - lg0) / (lg1 - lg0) * w, (ydom[1] - y) / (ydom[1] - ydom[0]) * h

    def to_data(px: float, py: float) -> tuple[float, float]:
        return 10 ** (lg0 + px / w * (lg1 - lg0)), ydom[1] - py / h * (ydom[1] - ydom[0])

    def head_toward(x0: float, y0: float, x1: float, y1: float, radius: float) -> tuple[float, float, float, float]:
        """Arrowhead centre, its angle, and the arrow's visible end: the tip touches the edge of the point at (x1, y1)."""
        (ax, ay), (bx, by) = to_px(x0, y0), to_px(x1, y1)
        length = math.hypot(bx - ax, by - ay)
        ux, uy = (bx - ax) / length, (by - ay) / length
        back = radius + HEAD_GAP + HEAD_TIP  # from the target's centre to the head's centre
        hx, hy = bx - ux * back, by - uy * back
        angle = math.degrees(math.atan2(ux, -uy))
        return (*to_data(hx, hy), angle, length)

    color = alt.Color("prim:N", scale=alt.Scale(domain=domain, range=range_), legend=None)
    layers = []
    for g in groups:
        srt = sorted(g["rows"], key=lambda r: -r["tokens"])
        layers.append(
            alt.Chart(data([{"x": r["tokens"], "y": r["score"], "o": i, "prim": g["prim"]} for i, r in enumerate(srt)]))
            .mark_line(clip=True, strokeWidth=1.3, opacity=0.4, strokeDash=[1, 0] if only or g["model"] == JEV else [5, 3])
            .encode(x=alt.X("x:Q", scale=xs), y=alt.Y("y:Q", scale=ys), order="o:Q", color=color)
        )
    arrows, heads = [], []
    for g in groups:
        bf = next(r for r in g["rows"] if r["kind"] == "brute")
        pk = next((r for r in g["rows"] if r["pick"]), None)
        if pk:
            hx, hy, angle, length = head_toward(
                bf["tokens"], bf["score"], pk["tokens"], pk["score"], POINT_RADIUS if g["model"] == JEV else SQUARE_RADIUS
            )
            if length > POINT_RADIUS + 2 * HEAD_TIP:
                arrows.append({"x": bf["tokens"], "x2": hx, "y": bf["score"], "y2": hy, "prim": g["prim"], "model": g["model"]})
                heads.append({"x": hx, "y": hy, "angle": angle, "prim": g["prim"]})
    layers.append(
        alt.Chart(data(arrows))
        .mark_rule(clip=True, strokeWidth=2.8)
        .encode(
            x=alt.X("x:Q", scale=xs),
            x2="x2:Q",
            y=alt.Y("y:Q", scale=ys),
            y2="y2:Q",
            color=color,
            **(
                {}
                if only
                else {
                    "strokeDash": alt.StrokeDash(
                        "model:N", scale=alt.Scale(domain=[JEV, SECOND], range=[[1, 0], [5, 3]]), legend=None
                    )
                }
            ),
        )
    )
    pts = [
        {"x": r["tokens"], "y": r["score"], "prim": g["prim"], "model": g["model"], "size": 340 if r["kind"] == "brute" else 120}
        for g in groups
        for r in g["rows"]
    ]
    shape = alt.Shape(
        "model:N",
        scale=alt.Scale(domain=[JEV, SECOND], range=["circle", "square"]),
        legend=alt.Legend(title="model", orient="right", symbolStrokeColor=INK, symbolFillColor="#ffffff")
        if top and only is None
        else None,
    )
    layers.append(
        alt.Chart(data(pts))
        .mark_point(clip=True, filled=True, stroke="white", strokeWidth=1.4, opacity=0.95)
        .encode(
            x=alt.X(
                "x:Q",
                scale=xs,
                axis=alt.Axis(
                    title=None if top and not single else "total input tokens of the run (log scale; lower is cheaper)",
                    labels=single or not top,
                    ticks=single or not top,
                    values=[1e4, 3e4, 1e5, 3e5, 1e6, 3e6],
                    format="~s",
                ),
            ),
            y=alt.Y(
                "y:Q",
                scale=ys,
                axis=alt.Axis(
                    title="score against ground truth (higher is better)" if single else None,
                    format=".2f",
                    values=[0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
                    if single
                    else [0.90, 0.92, 0.94, 0.96, 0.98, 1.0]
                    if top
                    else [0.5, 0.6, 0.7, 0.8],
                ),
            ),
            color=alt.Color(
                "prim:N",
                scale=alt.Scale(domain=domain, range=range_),
                legend=alt.Legend(
                    title="primitive (dataset, metric)",
                    labelLimit=320,
                    orient="right",
                    labelExpr=LEGEND_EXPR,
                )
                if top
                else None,
            ),
            shape=shape,
            size=alt.Size("size:Q", scale=None),
        )
    )
    layers.append(
        alt.Chart(data([{"x": r["tokens"], "y": r["score"]} for g in groups for r in g["rows"] if r["kind"] == "brute"]))
        .mark_point(clip=True, shape="circle", size=560, filled=False, stroke=INK, strokeWidth=1.6)
        .encode(x=alt.X("x:Q", scale=xs), y=alt.Y("y:Q", scale=ys))
    )
    fit = [{"x": r["tokens"], "y": r["score"]} for g in groups for r in g["rows"] if r["kind"] == "fitted"]
    if fit:
        layers.append(
            alt.Chart(data(fit))
            .mark_point(clip=True, shape="diamond", size=300, filled=False, stroke=INK, strokeWidth=2)
            .encode(x=alt.X("x:Q", scale=xs), y=alt.Y("y:Q", scale=ys))
        )
    layers.append(
        alt.Chart(data(heads))
        .mark_point(clip=True, shape="triangle-up", size=260, filled=True, stroke="white", strokeWidth=1.2)
        .encode(x=alt.X("x:Q", scale=xs), y=alt.Y("y:Q", scale=ys), angle=alt.Angle("angle:Q", scale=None), color=color)
    )
    for g in groups:
        bf = next(r for r in g["rows"] if r["kind"] == "brute")
        pk = next((r for r in g["rows"] if r["pick"]), None)
        dx, dy, align = (START_ONE if only else START_OFFSET).get(
            (g["prim"], g["model"]), START_OFFSET.get((g["prim"], g["model"]), (16, 0, "left"))
        )
        layers.append(
            halo_text(
                bf["tokens"],
                bf["score"],
                f"{SERIES[g['prim']][0]}, {SERIES[g['prim']][1]}" + ("" if only else f", {g['model']}"),
                xs,
                ys,
                dx=dx,
                dy=dy,
                align=align,
                weight="bold",
                size=11,
                color=PRIMS[g["prim"]],
                clip=True,
            )
        )
        if pk:
            dx, dy, align = PICK_OFFSET.get((g["prim"], g["model"]), (0, -16, "center"))
            layers.append(
                halo_text(
                    pk["tokens"],
                    pk["score"],
                    pk["name"],
                    xs,
                    ys,
                    dx=dx,
                    dy=dy,
                    align=align,
                    size=10.5,
                    color=PRIMS[g["prim"]],
                    clip=True,
                )
            )
    return alt.layer(*layers).properties(width=w, height=h)


def pareto() -> None:
    for model, name, note in (
        (JEV, "pareto_jev", "jev-1.14.0"),
        (SECOND, "pareto_d12", "d1.2-ultra (Liquid AI, via OpenRouter), on smaller samples"),
    ):
        one = pareto_panel((0.64, 1.01), 560, True, single=True, only=model).properties(
            title=alt.TitleParams(
                f"{model}: the brute force, and the move to the cheapest reshape that keeps 97% of its score",
                subtitle=[
                    "Ringed marker: the brute force. Arrow: to the cheapest reshape within 3% of its score, labelled with its setting. Diamond: the setting the fit chose (the fitted run's tokens, without the one-off fit).",
                    f"{note}. Thin lines join each run's other reshapes. O*NET: agreement with a model-made reference. Newsgroups: flat Choice is the reference.",
                ],
            )
        )
        out(one.resolve_scale(color="independent", shape="independent"), name)


def match_fig() -> None:
    d = json.loads((RESULTS / "match-abtbuy.json").read_text())
    series = [("jev-1.14.0 (100 x 200)", d, BLUE, "circle")]
    for r in runs("match-abtbuy"):
        series.append((f"{r.get('model')} ({r.get('left')} x {r.get('right')})", r, GREEN, "square"))
    xs = alt.Scale(type="log", domain=[0.3, 150])
    ys = alt.Scale(domain=[93, 101.5])
    band = (
        alt.Chart(data([{"a": 93, "b": TOLERANCE * 100}]))
        .mark_rect(color=BAND, opacity=0.8)
        .encode(y=alt.Y("a:Q", scale=ys), y2="b:Q")
    )
    layers = [band]
    domain = [s[0] for s in series]
    rng = [s[2] for s in series]
    shapes = [s[3] for s in series]
    rows = []
    for name, r, _, _ in series:
        base = r["runs"]["all_pairs"]["f1"]
        for key, run in r["runs"].items():
            if key == "all_pairs":
                continue
            rows.append({"name": name, "x": run["share_of_all_pairs"] * 100, "y": run["f1"] / base * 100, "key": key})
    plain = [r for r in rows if r["key"] != "with_fitted_plan"]
    layers.append(
        alt.Chart(data(plain))
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("x:Q", scale=xs),
            y=alt.Y("y:Q", scale=ys),
            color=alt.Color(
                "name:N", scale=alt.Scale(domain=domain, range=rng), legend=alt.Legend(title=None, orient="bottom-right")
            ),
        )
    )
    layers.append(
        alt.Chart(data(plain))
        .mark_point(size=110, filled=True, stroke="white", strokeWidth=1.2)
        .encode(
            x=alt.X(
                "x:Q",
                scale=xs,
                axis=alt.Axis(
                    values=[0.5, 1, 2, 5, 10, 20, 50, 100],
                    labelExpr="datum.value + '%'",
                    title="share of all pairs judged (k = nearest candidates judged per left record)",
                ),
            ),
            y=alt.Y(
                "y:Q", scale=ys, axis=alt.Axis(title="F1 as a share of the same run's all-pairs F1 (%)", values=[94, 96, 98, 100])
            ),
            color=alt.Color("name:N", scale=alt.Scale(domain=domain, range=rng), legend=None),
            shape=alt.Shape("name:N", scale=alt.Scale(domain=domain, range=shapes), legend=None),
        )
    )
    fit = [r for r in rows if r["key"] == "with_fitted_plan"]
    if fit:
        layers.append(
            alt.Chart(data(fit))
            .mark_point(shape="diamond", size=320, filled=False, stroke=INK, strokeWidth=2)
            .encode(x=alt.X("x:Q", scale=xs), y=alt.Y("y:Q", scale=ys))
        )
    layers.append(
        alt.Chart(data([{"x": 100, "y": 100}]))
        .mark_point(shape=STAR, size=480, filled=True, color=INK)
        .encode(x=alt.X("x:Q", scale=xs), y=alt.Y("y:Q", scale=ys))
    )
    layers.append(text(100, 100, "brute force: every pair", dy=24, align="center", weight="bold", x_scale=xs, y_scale=ys))
    for r in plain:
        if r["name"].startswith("jev") and r["key"] in ("neighbours_1", "neighbours_3", "neighbours_10"):
            layers.append(
                text(
                    r["x"],
                    r["y"],
                    r["key"].replace("neighbours_", "k="),
                    dx=0,
                    dy=-16,
                    align="center",
                    x_scale=xs,
                    y_scale=ys,
                    size=10.5,
                )
            )
    chart = alt.layer(*layers).properties(
        width=560,
        height=330,
        title=alt.TitleParams(
            "Match: judging a few percent of the pairs finds the same matches as judging all of them",
            subtitle=[
                "Abt-Buy product listings, one-to-one. Diamond: the neighbour count the fit chose. Shaded: more than 3% below the brute force.",
                "Easy benchmark: the true partner is among the 5 nearest for every record.",
            ],
        ),
    )
    out(chart, "match")


def onet_fig() -> None:
    series = [(JEV, load("onet-questions"), BLUE, "circle", "solid")]
    series += [(SECOND, r, GREEN, "square", "dashed") for r in runs("onet-questions") if "liquid" in str(r.get("model"))]
    xs = alt.Scale(type="log", domain=[3.5, 80])
    ys = alt.Scale(domain=[-0.5, 15])
    rows, noise, share = [], [], []
    for name, d, _, _, _ in series:
        r = d["runs"]
        base = r["pack_1_run_a"]["input_tokens"]
        for key, run in r.items():
            if key in ("pack_1_run_a", "pack_1_run_b"):
                continue
            n = int(key.removeprefix("pack_"))
            rows.append({"model": name, "x": n, "y": run["flip_rate"] * 100})
            share.append(
                {"model": name, "x": n, "y": run["flip_rate"] * 100, "t": f"{run['input_tokens'] / base * 100:.0f}% of tokens"}
            )
        if "pack_1_run_b" in r:
            noise.append({"model": name, "y": r["pack_1_run_b"]["flip_rate"] * 100})
    domain = [s_[0] for s_ in series]
    color = alt.Color(
        "model:N",
        scale=alt.Scale(domain=domain, range=[s_[2] for s_ in series]),
        legend=alt.Legend(title=None, orient="top-left"),
    )
    layers = [
        alt.Chart(data(rows))
        .mark_line(strokeWidth=2)
        .encode(
            x=alt.X("x:Q", scale=xs),
            y=alt.Y("y:Q", scale=ys),
            color=color,
            strokeDash=alt.StrokeDash(
                "model:N",
                scale=alt.Scale(domain=domain, range=[s_[4] == "dashed" and [5, 3] or [1, 0] for s_ in series]),
                legend=None,
            ),
        ),
        alt.Chart(data(rows))
        .mark_point(size=120, filled=True, stroke="white", strokeWidth=1.2)
        .encode(
            x=alt.X(
                "x:Q",
                scale=xs,
                axis=alt.Axis(values=[5, 10, 25, 50], title="questions per request (about one document; 1 = brute force)"),
            ),
            y=alt.Y("y:Q", scale=ys, axis=alt.Axis(title="answers that differ from the brute force (%)", values=[0, 5, 10, 15])),
            color=color,
            shape=alt.Shape("model:N", scale=alt.Scale(domain=domain, range=[s_[3] for s_ in series]), legend=None),
        ),
    ]
    for n in noise:
        c = BLUE if n["model"] == JEV else GREEN
        layers.append(
            alt.Chart(data([{"y": n["y"]}]))
            .mark_rule(strokeDash=[2, 3], strokeWidth=1.6, color=c)
            .encode(y=alt.Y("y:Q", scale=ys))
        )
    for sh in share:
        if sh["x"] in (5, 50):
            layers.append(
                text(
                    sh["x"],
                    sh["y"],
                    sh["t"],
                    dx=0,
                    dy=-16 if sh["model"] == JEV else 16,
                    align="center",
                    size=10.5,
                    x_scale=xs,
                    y_scale=ys,
                )
            )
    chart = alt.layer(*layers).properties(
        width=560,
        height=330,
        title=alt.TitleParams(
            "Packing many questions about one document: safe on Jev, not on d1.2-ultra",
            subtitle=[
                "EvalSafe O*NET. Dotted lines: how much each model's answers differ between two identical brute-force runs.",
                "Jev's 50-question requests differ no more than that and cost a tenth of the tokens.",
            ],
        ),
    )
    out(chart, "onet")


def main() -> None:
    for fn in (pareto, filter_fig, match_fig, onet_fig, label_fig, rank_fig, group_fig, minimize_fig, search_fig):
        fn()
        print("drew", fn.__name__)


if __name__ == "__main__":
    main()
