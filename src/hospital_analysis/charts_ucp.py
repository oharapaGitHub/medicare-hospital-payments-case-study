"""Charts for notebook 11: uncompensated care payments (UCP).

Each function draws on an axis you pass in. The style follows the other notebooks: no box,
hairline grey axes, a light grid behind the marks, values written beside the marks, and a bold
finding as the figure title. The two payments differ in colour AND marker (total payment: a filled
blue circle; Medicare payment: a hollow orange square), so colour is never the only clue. Dropped
and new flags differ in colour and in direction (left and right); high and low flags differ by
hatching. Every colour that carries meaning has at least 3:1 contrast on white. Nothing here
names a hospital or shows a CCN [CMS Certification Number].
"""

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter

from hospital_analysis import ucp_check as uc

PAYMENT_NAMES = {"pay": "Total payment", "medicare": "Medicare payment"}
PAYMENT_COLOURS = {"pay": "#257de0", "medicare": "#c2531a"}
PAYMENT_MARKERS = {"pay": "o", "medicare": "s"}
DROPPED, NEW = "#666666", "#6a4ce2"
INK, INK_2, GREY, LIGHT, GRID = "#191919", "#555555", "#767676", "#c8c8c8", "#ebebeb"
HATCH = "////"
FLAG_COLUMNS = ("Dropped, high", "Dropped, low", "New, high", "New, low")
ON_WHITE = {"facecolor": "white", "edgecolor": "none", "pad": 1.5}


def _quiet(ax, grid_axis="x"):
    """Recessive chrome: no box, hairline axes, a light solid grid behind the marks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(LIGHT)
    ax.tick_params(colors=INK_2, labelcolor=INK_2, labelsize=10)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _plain(text):
    """Text with its dollar signs escaped, so matplotlib doesn't read "$1 to $499" as maths."""
    return str(text).replace("$", r"\$")


def _dollars(v, _=None):
    return f"${v:,.0f}" if v >= 0 else f"−${-v:,.0f}"


def headline(fig, text):
    """The finding, in words, as a bold title at the top left of the figure."""
    fig.suptitle(text, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    return fig


def _payment_handle(p):
    return Line2D(
        [],
        [],
        color=PAYMENT_COLOURS[p],
        marker=PAYMENT_MARKERS[p],
        markerfacecolor=PAYMENT_COLOURS[p] if p == "pay" else "white",
        linestyle="-",
        lw=1.5,
        label=PAYMENT_NAMES[p],
    )


# ---------------------------------------------------------------- the slope chart


def plot_slopes(slopes, placebo, ax):
    """A dot-and-interval chart of the stage-2 slope (dollars of intercept per UCP dollar), one
    row per variant, one dot per payment with its 95% interval. `slopes` has columns payment
    ("pay" or "medicare"), variant, slope, lo and hi; `placebo` maps a payment to the (mean, sd)
    of its shuffled-UCP slopes, drawn as a grey band of mean +/- 2 sd around 0. Lines at 0 (not
    inside) and 1 (fully inside) are labelled."""
    if not slopes["payment"].isin(PAYMENT_NAMES).all():
        raise ValueError("Expected payment pay or medicare")
    variants = list(dict.fromkeys(slopes["variant"]))
    y = {v: i for i, v in enumerate(variants)}
    offset = {"pay": -0.14, "medicare": 0.14}
    for p, g in slopes.groupby("payment", sort=False):
        yy = g["variant"].map(y).to_numpy() + offset[p]
        ax.hlines(yy, g["lo"], g["hi"], color=PAYMENT_COLOURS[p], lw=1.6)
        ax.scatter(
            g["slope"],
            yy,
            marker=PAYMENT_MARKERS[p],
            s=42,
            facecolor=PAYMENT_COLOURS[p] if p == "pay" else "white",
            edgecolor=PAYMENT_COLOURS[p],
            linewidth=1.5,
            zorder=3,
        )
    spread = max((2 * sd for _, sd in placebo.values()), default=0)
    if placebo:
        centre = float(np.mean([m for m, _ in placebo.values()]))
        ax.axvspan(centre - spread, centre + spread, color=GRID, zorder=0)
        ax.text(
            centre + spread,
            len(variants) - 0.35,
            " Placebo: UCP shuffled across\n hospitals (±2 standard deviations)",
            fontsize=9,
            color=INK_2,
            va="bottom",
        )
    for x, words in ((0, "0 = not inside"), (1, "1 = UCP fully inside")):
        ax.axvline(x, color=GREY, lw=1, ls="--", zorder=1)
        ax.text(x, -0.75, words, ha="center", va="bottom", fontsize=9.5, color=INK, bbox=ON_WHITE)
    ax.set_yticks(range(len(variants)), [_plain(v) for v in variants])
    ax.get_yticklabels()[0].set_fontweight("bold")  # the main test, the headline row
    ax.set_ylim(len(variants) + 0.4, -0.9)
    lo = min(-0.15, slopes["lo"].min() - 0.05)
    ax.set_xlim(lo, max(1.3, slopes["hi"].max() + 0.05))
    ax.set_xlabel("Rise in the hospital's flat amount per stay, in dollars per UCP dollar")
    ax.legend(
        handles=[_payment_handle(p) for p in PAYMENT_NAMES],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2,
        frameon=False,
        fontsize=10,
    )
    _quiet(ax, "x")
    return ax


# ---------------------------------------------------------------- the intercept chart


def plot_intercepts(each, bands, ax, title, xmax=10_000, ylim=None):
    """One grey dot per hospital: its UCP per claim (across) and its flat amount per stay after
    allowing for its slope (up). Large dots are each band's averages (from banded_intercepts);
    the dashed line rises one dollar per UCP dollar from the no-UCP band's average. The vertical
    scale is `ylim` if given (so that panels can share it), else set from that average. Hospitals
    above `xmax`, and those beyond the vertical scale, are counted in a note, not drawn."""
    start = float(bands["mean_intercept"].iloc[0])
    span = max(xmax, 1.0)
    lo, hi = ylim if ylim is not None else (start - 0.45 * span, start + 1.25 * span)
    in_x = each["u"] <= xmax
    off = int((~in_x).sum())
    beyond = int((in_x & ((each["after_a"] < lo) | (each["after_a"] > hi))).sum())
    shown = each[in_x]
    ax.scatter(shown["u"], shown["after_a"], s=6, color=LIGHT, alpha=0.7, lw=0, zorder=1)
    in_view = bands[bands["mean_ucp"] <= xmax]
    ax.plot(
        in_view["mean_ucp"],
        in_view["mean_intercept"],
        "o",
        color=INK,
        markersize=7,
        zorder=3,
    )
    ax.plot([0, xmax], [start, start + xmax], ls="--", color=INK_2, lw=1.6)
    ax.set_xlim(0, xmax)
    ax.set_ylim(lo, hi)
    parts = [f"{off} hospitals above {_dollars(xmax)}"] if off else []
    if beyond:
        parts.append(f"{beyond}{'' if off else ' hospitals'} beyond the vertical scale")
    if parts:
        ax.text(
            0.98,
            0.03,
            f"{' and '.join(parts)} are off the chart",
            transform=ax.transAxes,
            ha="right",
            fontsize=9,
            color=INK_2,
        )
    ax.xaxis.set_major_formatter(FuncFormatter(_dollars))
    ax.yaxis.set_major_formatter(FuncFormatter(_dollars))
    ax.set_xlabel("UCP per claim, calendar 2024 (Impact Files)")
    ax.set_ylabel("Flat amount per stay, after allowing for\nthe hospital's slope (dollars)")
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=INK)
    ax.legend(
        handles=[
            Line2D([], [], marker="o", ls="", color=GREY, label="One hospital"),
            Line2D([], [], marker="o", ls="", color=INK, label="Average for a band of UCP"),
            Line2D([], [], ls="--", color=INK_2, label="Rises one dollar per UCP dollar"),
        ],
        loc="upper left",
        frameon=False,
        fontsize=9,
    )
    _quiet(ax, "both")
    return ax


# ---------------------------------------------------------------- the distribution chart


def plot_ucp_distribution(ucp, ax, marks=(10_000,)):
    """A histogram of UCP per claim on a log scale, for hospitals with some UCP; the hospitals with
    none are counted in a note. Lines mark the quartiles of ALL hospitals (none counted as $0),
    explained in a box at the top right, and each value in `marks` gets a dashed line and a note,
    staggered down the chart, counting the hospitals above it."""
    some = ucp[ucp > 0]
    none = int((ucp <= 0).sum())
    bins = np.logspace(np.log10(some.min()), np.log10(some.max()), 45)
    ax.hist(some, bins=bins, color=PAYMENT_COLOURS["pay"], edgecolor="white", linewidth=0.4)
    ax.set_xscale("log")
    top = ax.get_ylim()[1]
    ax.set_ylim(0, top * 1.1)
    q = ucp.quantile([0.25, 0.5, 0.75])
    for level, median in zip(q, (False, True, False), strict=True):
        ax.axvline(level, color=INK, lw=1.6 if median else 1, ls="-" if median else ":")
    ax.text(
        0.99,
        0.97,
        f"All {len(ucp):,} hospitals (none counted as $0):\n"
        f"solid line: median {_dollars(q[0.5])}\n"
        f"dotted lines: 25th percentile {_dollars(q[0.25])},\n"
        f"75th percentile {_dollars(q[0.75])}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=9.5,
        color=INK,
        bbox={"facecolor": "white", "edgecolor": LIGHT, "pad": 4},
    )
    for i, m in enumerate(sorted(marks)):
        above = int((ucp > m).sum())
        ax.axvline(m, color=GREY, lw=1, ls="--")
        ax.text(m, top * (0.62 - 0.14 * i), f" {above} hospitals above {_dollars(m)}",
                fontsize=9.5, color=INK, va="top", bbox=ON_WHITE)  # fmt: skip
    ax.text(
        0.01,
        0.97,
        f"{none:,} hospitals with no UCP\n(not shown: a log scale has no $0)",
        transform=ax.transAxes,
        fontsize=9.5,
        color=INK,
        va="top",
    )
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _dollars(v)))
    ax.set_xlabel("UCP per claim, calendar 2024 (log scale: each step is ten times the last)")
    ax.set_ylabel("Hospitals")
    _quiet(ax, "y")
    return ax


# ---------------------------------------------------------------- the flag-change chart


def flag_table(changes, ucp):
    """Dropped and new flags (from ucp_check.flag_changes) counted by their hospital's UCP band
    (rows, every band) and by change and side (columns FLAG_COLUMNS). A hospital missing from
    `ucp` has none."""
    moved = changes[changes["change"] != "unchanged"]
    band = uc.ucp_band(moved["ccn"].map(ucp).fillna(0.0).to_numpy())
    column = moved["change"].str.capitalize() + ", " + moved["side"]
    table = pd.crosstab(band.to_numpy(), column.to_numpy())
    return table.reindex(index=list(uc.FLAG_BANDS), columns=list(FLAG_COLUMNS), fill_value=0)


def plot_flag_changes(table, ax, title):
    """Horizontal bars, one row per UCP band: dropped flags to the left (grey), new flags to the
    right (violet); high flags solid, low flags hatched. Each side is labelled with its total."""
    y = np.arange(len(table))
    left = np.zeros(len(table))
    right = np.zeros(len(table))
    for column in FLAG_COLUMNS:
        values = table[column].to_numpy(float)
        dropped = column.startswith("Dropped")
        colour = DROPPED if dropped else NEW
        low = column.endswith("low")
        start = left if dropped else right
        ax.barh(
            y,
            -values if dropped else values,
            left=-start if dropped else start,
            height=0.62,
            color="white" if low else colour,
            edgecolor=colour,
            hatch=HATCH if low else None,
            linewidth=1,
        )
        start += values
    reach = max(left.max(), right.max(), 1)
    for yi, d, n in zip(y, left, right, strict=True):
        ax.text(
            -d - reach * 0.03,
            yi,
            f"{d:,.0f} dropped",
            ha="right",
            va="center",
            fontsize=9,
            color=INK,
        )
        ax.text(n + reach * 0.03, yi, f"{n:,.0f} new", ha="left", va="center", fontsize=9, color=INK)  # fmt: skip
    ax.axvline(0, color=INK, lw=0.8)
    ax.set_xlim(-reach * 1.45, reach * 1.45)
    ax.set_yticks(y, [_plain(b) for b in table.index])
    ax.set_ylim(len(table) - 0.4, -1.1)
    ax.text(-reach * 0.03, -0.85, "← Dropped flags", ha="right", fontsize=9.5, color=DROPPED,
            weight="bold")  # fmt: skip
    ax.text(reach * 0.03, -0.85, "New flags →", ha="left", fontsize=9.5, color=NEW,
            weight="bold")  # fmt: skip
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{abs(v):,.0f}"))
    ax.set_xlabel("Flagged rows (one hospital, one type of stay)")
    ax.set_title(title, loc="left", fontsize=11.5, fontweight="bold", color=INK)
    _quiet(ax, "x")
    return ax


def flag_legend(fig):
    """One legend below the panels, by pattern (solid = high flag, hatched = low flag, in neutral
    ink so that grey is never read as "high") and by colour (grey = dropped, violet = new)."""
    handles = [
        Patch(facecolor=INK_2, edgecolor=INK_2,
              label="Solid: high flag (adjusted ratio 1.5 or more against both benchmarks)"),
        Patch(facecolor="white", edgecolor=INK_2, hatch=HATCH,
              label="Hatched: low flag (adjusted ratio two-thirds or less against both)"),
        Patch(facecolor=DROPPED, edgecolor=DROPPED, label="Grey: dropped"),
        Patch(facecolor=NEW, edgecolor=NEW, label="Violet: new"),
    ]  # fmt: skip
    fig.legend(handles=handles, loc="outside lower center", ncol=2, frameon=False, fontsize=10)
    return fig
