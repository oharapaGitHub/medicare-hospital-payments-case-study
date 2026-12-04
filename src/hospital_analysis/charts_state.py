"""Charts for notebook 09: does a hospital's state explain its payments?

Colours come from a palette checked for colour-blind readers. Red and blue mean only "above" and
"below the chance range", always with a different marker shape too, so colour is never the only
clue. Dark ink marks a value with nothing special about it; greys are context. Every colour that
carries meaning has at least 3:1 contrast against white, or a text label beside it. Nothing here
names a hospital or shows a CCN [CMS Certification Number].
"""

import textwrap

import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FixedLocator, FuncFormatter, PercentFormatter
from matplotlib.transforms import blended_transform_factory

from hospital_analysis.state_check import point_gain

BLUE, LIGHT_BLUE, NAVY = "#257de0", "#84b9f3", "#0e3d7e"
RED = "#ec4647"
INK = "#3d3d3d"  # a value with nothing special about it (10.9:1 on white)
GREY = "#8a8a8a"  # neutral marks that carry meaning (3.5:1 on white)
RANGE_GREY = "#949494"  # chance ranges (3.0:1 on white)
LIGHT_GREY, PALE = "#efefef", "#dcdcdc"  # grid lines and decoration only
TEXT, TEXT_2 = "#191919", "#666666"
_WHITE_BOX = {"boxstyle": "round,pad=0.15", "fc": "white", "ec": "none"}

STATE_NAMES = {
    "AL": "Alabama", "AK": "Alaska", "AZ": "Arizona", "AR": "Arkansas", "CA": "California",
    "CO": "Colorado", "CT": "Connecticut", "DE": "Delaware", "DC": "District of Columbia",
    "FL": "Florida", "GA": "Georgia", "HI": "Hawaii", "ID": "Idaho", "IL": "Illinois",
    "IN": "Indiana", "IA": "Iowa", "KS": "Kansas", "KY": "Kentucky", "LA": "Louisiana",
    "ME": "Maine", "MD": "Maryland", "MA": "Massachusetts", "MI": "Michigan", "MN": "Minnesota",
    "MS": "Mississippi", "MO": "Missouri", "MT": "Montana", "NE": "Nebraska", "NV": "Nevada",
    "NH": "New Hampshire", "NJ": "New Jersey", "NM": "New Mexico", "NY": "New York",
    "NC": "North Carolina", "ND": "North Dakota", "OH": "Ohio", "OK": "Oklahoma", "OR": "Oregon",
    "PA": "Pennsylvania", "RI": "Rhode Island", "SC": "South Carolina", "SD": "South Dakota",
    "TN": "Tennessee", "TX": "Texas", "UT": "Utah", "VT": "Vermont", "VA": "Virginia",
    "WA": "Washington", "WV": "West Virginia", "WI": "Wisconsin", "WY": "Wyoming",
}  # fmt: skip

_RATIO_TICKS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5, 1.75, 2.0)
_SIDES = {  # where -> (colour, marker, legend label)
    "above": (RED, "^", "Above the chance range"),
    "within": (INK, "o", "Within the chance range"),
    "below": (BLUE, "v", "Below the chance range"),
}


def state_label(code, hospitals=None):
    """A state's full name, with its number of hospitals in brackets if given."""
    name = STATE_NAMES.get(code, code)
    return name if hospitals is None else f"{name} ({hospitals})"


def headline(fig, title, subtitle=None):
    """Put the finding (title) and what is plotted (subtitle) at the top left of the figure, and
    leave room for them."""
    width = max(int(fig.get_figwidth() * 10), 40)
    title = textwrap.fill(title, width)
    lines = title.count("\n") + 1
    fig.text(0.01, 0.995, title, ha="left", va="top", fontsize=13, weight="bold", color=TEXT)
    if subtitle:
        sub = textwrap.fill(subtitle, int(width * 1.2))
        lines_sub = sub.count("\n") + 1
        y = 0.995 - (lines * 0.26 + 0.08) / fig.get_figheight()
        fig.text(0.01, y, sub, ha="left", va="top", fontsize=10.5, color=TEXT_2)
    else:
        lines_sub = 0
    used = (lines * 0.26 + lines_sub * 0.22 + 0.25) / fig.get_figheight()
    fig.tight_layout(rect=(0, 0, 1, 1 - used))


def panel(ax, text):
    """A bold panel title at the top left of an axes (for side-by-side panels)."""
    ax.set_title(text, loc="left", fontsize=11.5, weight="bold", color=TEXT)
    return ax


def _tidy(ax, grid_axis="x"):
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(PALE)
    ax.tick_params(colors=TEXT_2, length=0)
    ax.grid(axis=grid_axis, color=LIGHT_GREY, linewidth=1)
    ax.set_axisbelow(True)


def _ratio_axis(ax, lo, hi):
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [t for t in _RATIO_TICKS if lo <= t <= hi]
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(FixedLocator([]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.2f}".rstrip("0").rstrip(".")))


def _legend_below(ax, handles, ncol=1):
    """A legend under the axes' x-axis label, so it never covers data."""
    ax.legend(
        handles=handles, loc="upper left", bbox_to_anchor=(0, 0), borderaxespad=3.4, ncol=ncol,
        frameon=False, fontsize=9,
    )  # fmt: skip


def _label(ax, text, xy, dx=8, ha="left", **kw):
    """A value label beside a mark, on a white background so lines and bars don't cross it."""
    ax.annotate(
        text, xy, xytext=(dx, 0), textcoords="offset points", ha=ha, va="center",
        fontsize=kw.pop("fontsize", 9), color=TEXT, bbox=_WHITE_BOX, zorder=5, **kw,
    )  # fmt: skip


def shared_xlim(values, ratio=True, per=1, clip=None):
    """One pair of x limits for panels that must share a scale. `values` is a list of arrays: logs
    shown as ratios (ratio=True), or rates multiplied by `per`. Ratios get room on the right for
    labels; rates start a little below 0 so a dot at 0 isn't cut off, and with `clip` stop just
    past it, leaving room for the off-scale value."""
    v = np.concatenate([np.asarray(x, dtype=float) for x in values])
    if ratio:
        x = np.exp(v)
        return float(x.min() / 1.06), float(x.max() * 1.12)
    x = v * per
    low = min(x.min(), 0)
    clipped = clip is not None and x.max() > clip
    right = min(x.max(), clip) if clip is not None else x.max()
    span = right - low
    return float(low - 0.025 * span), float(right + (0.3 if clipped else 0.06) * span)


# ---------------------------------------------------------------- step 1


def plot_state_counts(counts, ax, small=10):
    """Horizontal bars: hospitals analysed per state, largest at the top. Maryland is shown with
    its hospitals in the file, in grey and hatched, as left out. States with fewer than `small`
    hospitals are a lighter blue, and a thin line marks the cut-off. Other states with no hospital
    analysed are skipped."""
    md = counts.index == "MD"
    shown = counts[(counts["hospitals analysed"] > 0) | md]
    value = np.where(shown.index == "MD", shown["hospitals in file"], shown["hospitals analysed"])
    order = np.argsort(-value, kind="stable")
    shown, value = shown.iloc[order], value[order]
    y = np.arange(len(shown))[::-1]
    labels = []
    for yi, code, v in zip(y, shown.index, value, strict=True):
        if code == "MD":
            ax.barh(yi, v, height=0.7, color=LIGHT_GREY, edgecolor=GREY, hatch="///", lw=0)
            _label(ax, "left out: sets its own rates", (v, yi), dx=4)
            labels.append("Maryland (left out)")
        else:
            ax.barh(yi, v, height=0.7, color=BLUE if v >= small else LIGHT_BLUE)
            labels.append(state_label(code, int(v)))
    ax.axvline(small, color=INK, lw=1, ls=(0, (2, 2)), zorder=3)
    ax.text(
        small, len(shown) - 0.3, f"{small} hospitals", ha="left", va="bottom", fontsize=9,
        color=TEXT, bbox=_WHITE_BOX,
    )  # fmt: skip
    ax.set_yticks(y, labels, fontsize=8.5)
    ax.set_ylim(-0.7, len(shown) + 0.4)
    ax.set_xlabel("Hospitals analysed")
    _tidy(ax)
    ax.legend(
        handles=[
            Patch(color=BLUE, label=f"{small} or more hospitals"),
            Patch(color=LIGHT_BLUE, label=f"fewer than {small} hospitals: read with care"),
            Patch(facecolor=LIGHT_GREY, edgecolor=GREY, hatch="///", label="Maryland (in file)"),
        ],
        loc="lower right",
        frameon=False,
    )
    return ax


# ---------------------------------------------------------------- dot plots with chance ranges


def plot_state_dots(
    table,
    ax,
    ratio=True,
    per=1,
    xlabel="",
    label_states=(),
    order=None,
    clip=None,
    legend=True,
    xlim=None,
    ref_label=None,
    ref_value=None,
    strict=(),
    cutoffs=None,
):
    """One row per state (in the table's order, first at the bottom): a grey bar for the range
    that 95 per cent of random sets of hospitals of the same size fall in, and a mark for the
    state. Marks above the range are red triangles pointing up, below are blue triangles pointing
    down, within are dark circles.

    - `ratio`: values are logs shown as ratios on a log scale; otherwise they are multiplied by
      `per` and shown on a plain scale.
    - `label_states` get their value printed beside the mark, on a white background.
    - `order` (first at the bottom) and `xlim` let two panels share one order and one scale.
    - `clip` (plain scale only): a value beyond it is drawn at the edge as a right-pointing mark,
      with a break mark on the axis and its real value beside it.
    - `ref_label`: label the vertical reference line with its value. The line is at `ref_value`
      (in table units) if given, otherwise at the typical random set (the middle of the ranges).
    - `strict`: states also outside the strict 99.8 per cent range, ringed.
    - `cutoffs` (ratios): dotted lines for the size the draft state check needs.
    - `legend` False (for a second panel) draws no legend.
    """

    def show(v):
        return np.exp(v) if ratio else np.asarray(v, dtype=float) * per

    def place(v):
        v = np.asarray(v, dtype=float)
        return v if clip is None else np.minimum(v, clip)

    if order is not None:
        table = table.loc[list(order)]
    n = len(table)
    y = np.arange(n)
    if xlim is None:
        xlim = shared_xlim(
            [table[c] for c in ("low", "high", "value")], ratio=ratio, per=per, clip=clip
        )
    ax.hlines(
        y, place(show(table["low"])), place(show(table["high"])), color=RANGE_GREY, lw=5,
        capstyle="round", zorder=1,
    )  # fmt: skip
    ref = show(ref_value) if ref_value is not None else float(np.median(show(table["middle"])))
    ax.axvline(ref, color=INK, lw=1, zorder=2)
    if ref_label:
        ax.text(
            ref, n - 0.1, f"{ref_label}: {ref:.2f}" if ratio else f"{ref_label}: {ref:.1f}",
            ha="center", va="center", fontsize=8.5, color=TEXT, bbox=_WHITE_BOX, zorder=5,
        )  # fmt: skip
    if cutoffs:
        for c in cutoffs:
            ax.axvline(c, color=INK, lw=1, ls=(0, (1, 2)), zorder=2)
    x = show(table["value"])
    off = np.zeros(n, bool) if clip is None else x > clip
    for where, (colour, marker, _) in _SIDES.items():
        pick = (table["where"] == where).to_numpy()
        for edge, mk in ((False, marker), (True, ">")):
            sel = pick & (off == edge)
            if sel.any() or not edge:
                ax.scatter(
                    place(x)[sel], y[sel], s=52 if mk == "o" else 90, marker=mk, color=colour,
                    edgecolors="white", linewidths=1.5, zorder=3,
                )  # fmt: skip
    if off.any():
        ax.text(
            clip + 0.04 * (xlim[1] - xlim[0]), 0, "//", transform=blended_transform_factory(ax.transData, ax.transAxes),
            ha="center", va="center", fontsize=10, color=INK, bbox=_WHITE_BOX, zorder=6,
        )  # fmt: skip
    rings = [table.index.get_loc(c) for c in strict]
    if rings:
        ax.scatter(
            place(x)[rings], y[rings], s=190, facecolors="none", edgecolors=INK, linewidths=1.2,
            zorder=4,
        )  # fmt: skip
    for code in label_states:
        i = table.index.get_loc(code)
        v = float(x.iloc[i] if hasattr(x, "iloc") else x[i])
        if off[i]:
            _label(ax, f"{v:.1f} (off the scale)", (clip, i), dx=9)
        else:  # a ringed mark needs a wider gap, so the label clears the ring
            _label(ax, f"{v:.2f}" if ratio else f"{v:.1f}", (v, i), dx=15 if i in rings else 8)
    ax.set_yticks(
        y,
        [state_label(c, int(h)) for c, h in zip(table.index, table["hospitals"], strict=True)],
        fontsize=8.5,
    )
    ax.set_ylim(-0.7, n + 0.5)
    if ratio:
        _ratio_axis(ax, *xlim)
    else:
        ax.set_xlim(*xlim)
        if clip is not None:  # nothing beyond the clip is on this scale, so no ticks there
            ax.xaxis.set_major_locator(FixedLocator([t for t in ax.get_xticks() if t <= clip]))
    ax.set_xlabel(xlabel)
    _tidy(ax)
    handles = [
        Line2D([], [], color=RANGE_GREY, lw=5, label="Chance range: where 95 per cent of random "
               "sets of hospitals of the same size fall (not an error bar)"),
    ] + [
        Line2D([], [], ls="", marker=m, color=c, markersize=8, label=lab)
        for c, m, lab in _SIDES.values()
    ]  # fmt: skip
    if rings:
        handles.append(
            Line2D([], [], ls="", marker="o", markersize=13, markerfacecolor="none",
                   markeredgecolor=INK, label="Ringed: also outside the strict 99.8 per cent range")
        )  # fmt: skip
    if cutoffs:
        handles.append(
            Line2D([], [], color=INK, lw=1, ls=(0, (1, 2)), label="Dotted: size the draft state "
                   f"check needs ({' and '.join(f'{c:g}' for c in cutoffs)})")
        )  # fmt: skip
    if legend:
        _legend_below(ax, handles)
    return ax


# ---------------------------------------------------------------- step 3: overlap


def _share_text(v):
    text = f"{v:.0%}"
    return f"{v:.1%}" if text == "100%" and v < 1 else text


def plot_between_shares(shares, ax, highlight=(), groups=None):
    """Horizontal bars, first at the top: the share of each measure's spread that lies between
    states. With `groups` ({heading: [names]}), bars come in groups with a heading row; bars in
    the first group are light blue (dark blue if named in `highlight`), later groups neutral grey.
    Shares that round to 100 per cent but aren't are shown to one decimal place."""
    groups = groups or {None: list(shares.index)}
    y, ticks, labels = 0.0, [], []
    for g, (heading, names) in enumerate(groups.items()):
        if heading:
            ax.text(0, y, heading, transform=blended_transform_factory(ax.transAxes, ax.transData),
                    ha="left", va="center", fontsize=10.5, weight="bold", color=TEXT)  # fmt: skip
            y -= 1
        for name in names:
            v = float(shares[name])
            colour = (BLUE if name in highlight else LIGHT_BLUE) if g == 0 else GREY
            ax.barh(y, v, height=0.6, color=colour)
            _label(ax, _share_text(v), (v, y), dx=4, fontsize=10)
            ticks.append(y)
            labels.append(name)
            y -= 1
        y -= 0.4
    ax.set_yticks(ticks, labels, fontsize=10)
    ax.set_ylim(y + 0.6, 0.6)
    ax.set_xlim(0, 1.1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Share of the measure's spread across hospitals that lies between states")
    _tidy(ax)
    return ax


def plot_dumbbell(
    before, after, hospitals, ax, order=None, legend=True, label_states=(), xlim=None
):
    """One row per state, sorted by `after` (highest at the top): a hollow grey dot before the CMS
    factors and a dark dot after, joined by a line. Values are logs shown as ratios on a log scale;
    both should be measured so that 1 means typical. The line is darker where the after dot is
    further from 1 than the before dot (the CMS factors expect less, or more, than the state's
    hospitals are paid). `label_states` get "before → after" printed. `order` (first at the
    bottom) and `xlim` let two panels share one order and one scale."""
    order = after.sort_values().index if order is None else list(order)
    b, a = np.exp(before[order]), np.exp(after[order])
    y = np.arange(len(order))
    away = np.abs(np.log(a)) > np.abs(np.log(b))
    for yi, x0, x1, out in zip(y, b, a, away, strict=True):
        ax.plot([x0, x1], [yi, yi], color=RANGE_GREY if out else PALE, lw=2.6 if out else 2,
                solid_capstyle="round", zorder=1)  # fmt: skip
    ax.axvline(1, color=INK, lw=1, zorder=0)
    ax.scatter(a, y, s=48, color=INK, edgecolors="white", linewidths=1.5, zorder=3)
    ax.scatter(b, y, s=40, facecolors="white", edgecolors=GREY, linewidths=1.5, zorder=2)
    for code in label_states:
        i = order.index(code) if isinstance(order, list) else order.get_loc(code)
        _label(ax, f"{b.iloc[i]:.2f} → {a.iloc[i]:.2f}", (max(b.iloc[i], a.iloc[i]), i))
    ax.set_yticks(y, [state_label(c, int(hospitals[c])) for c in order], fontsize=8.5)
    ax.set_ylim(-0.7, len(order) - 0.3)
    if xlim is None:
        xlim = shared_xlim([before[order], after[order]])
    _ratio_axis(ax, *xlim)
    ax.set_xlabel("State's typical payment ratio (1 = typical; log scale)")
    _tidy(ax)
    if legend:
        _legend_below(
            ax,
            [
                Line2D([], [], ls="", marker="o", markerfacecolor="white", markeredgecolor=GREY,
                       markersize=7, label="Before: compared with other hospitals' payments"),
                Line2D([], [], ls="", marker="o", color=INK, markersize=7,
                       label="After: compared with the level the CMS factors expect"),
                Line2D([], [], color=RANGE_GREY, lw=2.6, label="Darker line: the after dot is "
                       "further from 1 than the before dot"),
            ],
        )  # fmt: skip
    return ax


# ---------------------------------------------------------------- step 4: models


def plot_model_fit(models, axes, legend=True, titles=None, ceiling=None, compare=None):
    """Two panels of horizontal bars, one row per model (first at the top): the share explained
    in sample (blue) and out of sample (navy, labelled). Left: the spread of hospital levels
    (R-squared); right: the spread of every row's payment ratio.

    - `titles`: (left, right) panel titles.
    - `ceiling`: a line on the right panel at the most any hospital-level fit could explain.
    - `compare` (model a, model b): print model b's out-of-sample gain over model a, in
      percentage points worked out from the rounded labels.
    - `legend` False draws no legend (for all but one row of panels).
    """
    panels = (
        ("r2", "cv_r2", "Share of the spread in hospitals' payment levels explained"),
        ("row_share", "cv_row_share", "Share of the spread in every row's payment ratio explained"),
    )
    y = np.arange(len(models))[::-1]
    for ax, (ins, outs, xlabel) in zip(axes, panels, strict=True):
        ax.barh(y + 0.19, models[ins], height=0.36, color=BLUE)
        ax.barh(y - 0.19, models[outs], height=0.36, color=NAVY)
        for yi, v in zip(y, models[outs], strict=True):
            _label(ax, f"{v:.1%}", (v, yi - 0.19), dx=4, fontsize=9.5)
        if compare is not None:
            i = list(models.index).index(compare[1])
            g = point_gain(models.loc[compare[0], outs], models.loc[compare[1], outs])
            v = models.loc[compare[1], outs]
            if ceiling is not None and ax is axes[1]:  # clear of the ceiling line
                v, dx = max(v, ceiling), 6
            else:
                dx = 44
            _label(ax, f"(+{g:.1f} points)", (v, y[i] - 0.19), dx=dx, fontsize=9.5,
                   weight="bold")  # fmt: skip
        ax.set_yticks(y, list(models.index), fontsize=9.5)
        ax.set_xlim(0, 1)
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
        ax.set_xlabel(xlabel)
        _tidy(ax)
    if ceiling is not None:
        axes[1].axvline(ceiling, color=INK, lw=1, ls=(0, (3, 2)))
        axes[1].text(
            ceiling, len(models) - 0.45, f"most any hospital-level fit\ncould explain: {ceiling:.1%}",
            ha="center", va="bottom", fontsize=8.5, color=TEXT, bbox=_WHITE_BOX,
        )  # fmt: skip
        for ax in axes:
            ax.set_ylim(-0.7, len(models) + 0.5)
    if titles:
        for ax, t in zip(axes, titles, strict=True):
            panel(ax, t)
    if legend:
        _legend_below(
            axes[0],
            [
                Patch(color=BLUE, label="In sample (fitted and scored on the same hospitals)"),
                Patch(color=NAVY, label="Out of sample (each hospital predicted by a fit that "
                      "never saw it)"),
            ],
        )  # fmt: skip
    return axes
