"""Shared matplotlib style for every figure in the report.

One place, so the whole document looks like one document. Import it and call
`use()` once at the top of the notebook; do not restyle inside individual cells.

Design constraints, in order of priority:

1. **It has to print.** Everything is legible in greyscale, so the palette is
   ordered by lightness as well as by hue and no meaning is carried by colour
   alone. Bars are labelled with their values directly.
2. **No chartjunk.** No top/right spines, no vertical gridlines, no legends where
   a direct label will do, no 3D, no shadows, no background fill.
3. **Word-friendly output.** 300 dpi PNG for pasting, plus a PDF for anything that
   needs to stay vector. `savefig` is wrapped so both are always written together
   and named after the figure number.

The palette is the print-safe cousin of the website's teal-led `viz.css` ramp, so
a reader who has seen both does not experience them as two different projects.
"""

from __future__ import annotations

import pathlib

import matplotlib as mpl
import matplotlib.pyplot as plt

OUT = pathlib.Path(__file__).resolve().parent / "out"

# Ordered by lightness as well as hue: safe to read in greyscale, and safe for
# the common forms of colour vision deficiency. Assign in order, never cycle
# past the sixth.
PALETTE = [
    "#0f766e",  # 1 teal    — the default single-series colour
    "#b45309",  # 2 amber
    "#1e40af",  # 3 blue
    "#9d174d",  # 4 rose
    "#3f6212",  # 5 olive
    "#6b21a8",  # 6 violet
]

# For an ordered sequence (stages of a cascade, epochs, budgets) use the ramp
# rather than the nominal palette — the ordering is the information.
RAMP = ["#99f6e4", "#5eead4", "#2dd4bf", "#14b8a6", "#0d9488", "#0f766e", "#115e59"]

INK = "#1c1917"
INK_2 = "#57534e"
INK_3 = "#a8a29e"
RULE = "#e7e5e4"
EMPHASIS = "#9a3412"  # for the one bar a caption singles out


def use() -> None:
    """Apply the report style globally. Call once."""
    mpl.rcParams.update(
        {
            # Type. DejaVu ships with matplotlib so this renders identically on
            # any machine that opens the notebook.
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans"],
            "font.size": 10,
            "axes.titlesize": 11.5,
            "axes.titleweight": "semibold",
            "axes.labelsize": 10,
            "xtick.labelsize": 9.5,
            "ytick.labelsize": 9.5,
            "legend.fontsize": 9.5,
            # Colour.
            "text.color": INK,
            "axes.labelcolor": INK_2,
            "xtick.color": INK_2,
            "ytick.color": INK_2,
            "axes.edgecolor": RULE,
            "axes.prop_cycle": mpl.cycler(color=PALETTE),
            # Frame: bottom and left only.
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.spines.left": True,
            "axes.spines.bottom": True,
            "axes.linewidth": 0.8,
            # Grid: horizontal only, behind the data, barely there.
            "axes.grid": True,
            "axes.grid.axis": "x",
            "grid.color": RULE,
            "grid.linewidth": 0.8,
            "axes.axisbelow": True,
            # Ticks: short, outward, no minor ticks.
            "xtick.direction": "out",
            "ytick.direction": "out",
            "xtick.major.size": 3,
            "ytick.major.size": 0,
            "xtick.major.width": 0.8,
            # Output.
            "figure.dpi": 120,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.05,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "pdf.fonttype": 42,  # embed real text, not outlines
            "ps.fonttype": 42,
        }
    )


def save(fig, name: str) -> pathlib.Path:
    """Write `out/<name>.png` (300 dpi, for Word) and `out/<name>.pdf` (vector).

    `name` should be the figure number with underscores — `fig_1_1_cascade` — so
    the file name, the notebook cell and the `[FIGURE 1.1]` marker in the chapter
    markdown all say the same thing.
    """
    OUT.mkdir(parents=True, exist_ok=True)
    png = OUT / f"{name}.png"
    fig.savefig(png)
    fig.savefig(OUT / f"{name}.pdf")
    print(f"wrote {png.relative_to(OUT.parent.parent.parent)} (+ .pdf)")
    return png


def hbar(ax, labels, values, *, displays=None, colors=None, emphasis_index=None,
         value_pad=0.012, xmax_pad=1.18):
    """Horizontal bar chart with the value written at the end of each bar.

    Ranked horizontal bars beat vertical ones for named categories: the labels
    stay horizontal and readable at any length, and the eye compares bar ends
    along one line. The value labels mean the x-axis can then be dropped
    entirely, which is why `hide_xaxis` exists below.
    """
    n = len(labels)
    ypos = range(n)
    if colors is None:
        colors = [PALETTE[0]] * n
    if emphasis_index is not None:
        colors = list(colors)
        colors[emphasis_index] = EMPHASIS

    ax.barh(list(ypos), values, color=colors, height=0.68, zorder=3)
    ax.set_yticks(list(ypos))
    ax.set_yticklabels(labels)
    ax.invert_yaxis()  # first item at the top

    span = max(values)
    for y, v, d in zip(ypos, values, displays or [f"{v:g}" for v in values]):
        ax.text(v + span * value_pad, y, d, va="center", ha="left",
                fontsize=9.5, color=INK, fontweight="semibold")
    ax.set_xlim(0, span * xmax_pad)
    return ax


def hide_xaxis(ax) -> None:
    """Drop the x-axis once every bar carries its own value label."""
    ax.set_xticks([])
    ax.grid(False)
    ax.spines["bottom"].set_visible(False)


def note(fig, text: str, y: float = -0.02) -> None:
    """A short source/method line under the axes.

    The full caption lives in the chapter text, not in the image — a caption
    baked into a PNG cannot be edited in Word and will not match the final
    numbering.
    """
    fig.text(0.0, y, text, ha="left", va="top", fontsize=8, color=INK_3)


__all__ = [
    "use", "save", "hbar", "hide_xaxis", "note",
    "PALETTE", "RAMP", "INK", "INK_2", "INK_3", "RULE", "EMPHASIS", "OUT",
]
