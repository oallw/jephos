"""A Vega-Lite theme for the benchmark figures: a clean journal look on the colour-blind-safe Okabe-Ito palette.

White background, thin dark axes with outward ticks, light dashed grid, sans-serif type, left-aligned titles, and lowercase panel
letters. Semantic colours: the brute force is near-black, a reshape is blue, the starred (best non-brute-force) row is vermillion,
a second model is bluish green. The three hues pass the palette validator for scatter use.
"""

from __future__ import annotations

import altair as alt

INK = "#222222"
MUTED = "#5b5b5b"
GRID = "#e4e4e4"
BLUE = "#0072B2"
LIGHT_BLUE = "#7fb8dc"
DARK_BLUE = "#0a3d62"
VERMILLION = "#D55E00"
GREEN = "#009E73"
GREY = "#9a9a9a"
BAND = "#f6e3d8"  # the "more than 3% below the brute force" shading
FONT = "Helvetica Neue, Helvetica, Arial, Liberation Sans, sans-serif"

OKABE_ITO = ["#0072B2", "#D55E00", "#009E73", "#E69F00", "#CC79A7", "#56B4E9", "#F0E442", "#000000"]


def _theme() -> dict:
    axis = {
        "domainColor": INK,
        "domainWidth": 1,
        "tickColor": INK,
        "tickSize": 4,
        "tickWidth": 1,
        "labelColor": MUTED,
        "labelFont": FONT,
        "labelFontSize": 11,
        "labelPadding": 5,
        "titleColor": INK,
        "titleFont": FONT,
        "titleFontSize": 11.5,
        "titleFontWeight": "normal",
        "titlePadding": 9,
        "grid": True,
        "gridColor": GRID,
        "gridDash": [2, 3],
        "gridWidth": 1,
    }
    return {
        "config": {
            "background": "#ffffff",
            "font": FONT,
            "view": {"stroke": None},
            "axis": axis,
            "axisX": {"grid": False},
            "legend": {
                "labelFont": FONT,
                "labelFontSize": 11,
                "labelColor": INK,
                "titleFont": FONT,
                "titleFontSize": 11,
                "titleColor": MUTED,
                "symbolSize": 90,
                "orient": "bottom-right",
            },
            "title": {
                "font": FONT,
                "fontSize": 14,
                "fontWeight": "bold",
                "color": INK,
                "anchor": "start",
                "offset": 14,
                "subtitleFont": FONT,
                "subtitleColor": MUTED,
                "subtitleFontSize": 11.5,
            },
            "range": {"category": OKABE_ITO},
            "mark": {"font": FONT},
            "text": {"font": FONT, "fontSize": 11, "color": INK},
            "rule": {"color": INK},
            "point": {"filled": True, "opacity": 1},
        }
    }


@alt.theme.register("jephos", enable=True)
def jephos_theme() -> alt.theme.ThemeConfig:
    return alt.theme.ThemeConfig(_theme())


_STAR_POINTS = [
    (0, -1),
    (0.2245, -0.309),
    (0.9511, -0.309),
    (0.3633, 0.118),
    (0.5878, 0.809),
    (0, 0.382),
    (-0.5878, 0.809),
    (-0.3633, 0.118),
    (-0.9511, -0.309),
    (-0.2245, -0.309),
]
STAR = "M" + "L".join(f"{x},{y}" for x, y in _STAR_POINTS) + "Z"


def text(
    x: float,
    y: float,
    label: str,
    *,
    dx: float = 9,
    dy: float = 0,
    align: str = "left",
    size: float = 11,
    color: str = INK,
    weight: str = "normal",
    x_field: str = "x",
    y_field: str = "y",
    x_scale: alt.Scale | None = None,
    y_scale: alt.Scale | None = None,
    baseline: str = "middle",
    clip: bool = False,
) -> alt.Chart:
    """One text label next to a data point (offsets in pixels)."""
    return (
        alt.Chart(alt.Data(values=[{"x": x, "y": y, "t": label}]))
        .mark_text(
            align=align, baseline=baseline, dx=dx, dy=dy, fontSize=size, color=color, fontWeight=weight, lineBreak="\n", clip=clip
        )
        .encode(x=alt.X("x:Q", scale=x_scale or alt.Undefined), y=alt.Y("y:Q", scale=y_scale or alt.Undefined), text="t:N")
    )


def save(chart: alt.TopLevelMixin, path: str, scale: float = 2.0) -> None:
    chart.save(path, scale_factor=scale)
