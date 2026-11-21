"""Shared matplotlib style. Import this before plotting anything.

Palette
-------
Four categorical slots, assigned in fixed order and never cycled:

    1 blue    #2a78d6
    2 orange  #eb6834
    3 aqua    #1baf7a
    4 yellow  #eda100

Validated as a set: all four sit inside the lightness band, clear the chroma
floor, and the worst adjacent pair separates by Delta E 9.1 under protanopia and
22.9 under normal vision (OKLab x100; the targets are >=8 and >=15). A fifth arm
does NOT get a generated fifth hue -- fold it into the table or use small
multiples.

Aqua and yellow fall below 3:1 contrast against the paper surface, so every
chart that uses them ships VISIBLE VALUE LABELS. That is not decoration; it is
what makes the chart readable without relying on the fill color, and it is also
what a reader of a greyscale printout needs.

Sequential (heatmaps): one blue hue, light to dark. Never a rainbow -- a jet or
viridis-style multi-hue ramp makes non-adjacent values look related and invents
structure that is not in the data.
"""

from __future__ import annotations

from typing import Sequence

SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]
SERIES_NAMES = ["blue", "orange", "aqua", "yellow"]

# Blue ramp, step 100 -> 700, for sequential encoding.
SEQUENTIAL = ["#cde2fb", "#b7d3f6", "#9ec5f4", "#86b6ef", "#6da7ec", "#5598e7",
              "#3987e5", "#2a78d6", "#256abf", "#1c5cab", "#184f95", "#104281",
              "#0d366b"]

SURFACE = "#fcfcfb"
TEXT_PRIMARY = "#0b0b0b"
TEXT_SECONDARY = "#52514e"
TEXT_MUTED = "#8a8982"
GRID = "#e5e4df"

# Fixed arm -> slot mapping. Color follows the ENTITY, not its rank: if you
# drop an arm from a figure, the survivors keep their colors.
ARM_COLORS = {
    "b1": SERIES[0], "b1_unbiased": SERIES[0], "unbiased": SERIES[0],
    "b2": SERIES[1], "b2_prompt": SERIES[1], "prompt": SERIES[1],
    "b4": SERIES[2], "b4_fuzzy": SERIES[2], "fuzzy": SERIES[2],
    "adapter": SERIES[3], "ours": SERIES[3],
}
ARM_LABELS = {
    "b1": "B1 unbiased", "b2": "B2 prompt", "b4": "B4 fuzzy post-hoc",
    "adapter": "Adapter (ours)",
}


def color_for(arm: str, fallback_index: int = 0) -> str:
    return ARM_COLORS.get(arm, SERIES[fallback_index % len(SERIES)])


def label_for(arm: str) -> str:
    return ARM_LABELS.get(arm, arm)


def apply_style() -> None:
    """Paper-ready defaults: recessive axes, thin marks, no chartjunk."""
    import matplotlib as mpl

    mpl.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "savefig.bbox": "tight",
        "savefig.dpi": 300,
        "font.size": 9,
        "axes.titlesize": 10,
        "axes.labelsize": 9,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlepad": 10,
        "axes.labelcolor": TEXT_SECONDARY,
        "axes.edgecolor": GRID,
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "grid.alpha": 1.0,
        "xtick.color": TEXT_SECONDARY,
        "ytick.color": TEXT_SECONDARY,
        "xtick.direction": "out",
        "ytick.direction": "out",
        "xtick.major.size": 3,
        "ytick.major.size": 3,
        "text.color": TEXT_PRIMARY,
        "lines.linewidth": 2.0,
        "lines.markersize": 5.5,          # ~8px at 300dpi in a 3.3in column
        "legend.frameon": False,
        "legend.fontsize": 8,
        "legend.handlelength": 1.4,
        "figure.constrained_layout.use": True,
    })


def sequential_cmap(name: str = "sunoasr_blue"):
    """One-hue colormap from the blue ramp."""
    from matplotlib.colors import LinearSegmentedColormap
    return LinearSegmentedColormap.from_list(name, SEQUENTIAL)


def grid_y_only(ax) -> None:
    """Horizontal gridlines only. Vertical ones add nothing to a bar chart."""
    ax.grid(axis="y", visible=True)
    ax.grid(axis="x", visible=False)


def label_bars(ax, bars, values: Sequence[float], *, fmt: str = "{:.1f}",
               tops: Sequence[float] | None = None, pad: float = 3.0) -> None:
    """Visible value labels. REQUIRED wherever aqua or yellow is used.

    Text wears a text token, never the series color -- a colored bar beside a
    neutral number carries the identity; a colored number just gets harder to
    read.

    `tops` anchors each label above something other than the bar top. Pass the
    CI upper bounds when the chart has error bars, or the label lands on top of
    the error-bar cap and both become unreadable.
    """
    anchors = list(tops) if tops is not None else [b.get_height() for b in bars]
    for bar, v, top in zip(bars, values, anchors):
        if v is None or v != v:               # NaN
            continue
        y = top if (top is not None and top == top) else bar.get_height()
        ax.annotate(fmt.format(v),
                    xy=(bar.get_x() + bar.get_width() / 2, y),
                    xytext=(0, pad), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.5,
                    color=TEXT_SECONDARY)


def save(fig, path, *, also_csv=None) -> None:
    """Write the figure as PDF (vector, for LaTeX) and PNG (for slides).

    `also_csv` writes the underlying numbers next to it. Do it every time: a
    figure a reader cannot get the numbers out of is a figure they have to take
    on trust, and you will want the CSV yourself when a reviewer asks for one
    value six weeks from now.
    """
    from pathlib import Path
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"))
    fig.savefig(path.with_suffix(".png"))
    if also_csv is not None:
        import csv
        with open(path.with_suffix(".csv"), "w", newline="") as fh:
            w = csv.writer(fh)
            w.writerows(also_csv)
    print(f"wrote {path.with_suffix('.pdf')} (+ .png"
          f"{' + .csv' if also_csv is not None else ''})")
