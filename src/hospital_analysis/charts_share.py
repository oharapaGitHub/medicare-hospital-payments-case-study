"""Charts for notebook 03: where the between-hospital share of the spread comes from.

Each function draws on an axis you pass in. The style follows the other notebooks: no box,
hairline grey axes, a light grid behind the marks and values written beside the marks.
Between-hospital spread is blue and within-hospital spread dark orange, a colour-blind-safe pair
that carries white text at 4.5:1 or more; a part that is *not* explained is also hatched,
so colour is never the only clue. Nothing here names a hospital or shows a CCN [CMS
Certification Number].
"""

import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch
from matplotlib.ticker import PercentFormatter

BETWEEN, WITHIN = "#1f6fc5", "#a8440f"
INK, INK_2, LIGHT, GRID, BAND = "#191919", "#555555", "#c8c8c8", "#ebebeb", "#dfe9f6"
COLOURS = {"between": BETWEEN, "within": WITHIN}
HATCH = "////"
STEP = 0.24  # vertical gap between stacked labels of narrow parts, in bar units


def _num(v, digits=2):
    """A number with a true minus sign (−), as typeset text uses."""
    return f"{v:.{digits}f}".replace("-", "−")


def _quiet(ax, grid_axis="x"):
    """Recessive chrome: no box, hairline axes, a light grid behind the marks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(LIGHT)
    ax.tick_params(colors=INK_2, labelcolor=INK_2, labelsize=10)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def plot_toy(toy, ax):
    """The made-up example: one column per row (A1, A2, ... grouped by hospital), the row's x as
    a dot, the overall average m as a dashed line and each hospital's average h as a short solid
    line. Beside each dot, a blue segment from m to h (the row's between-hospital distance) and an
    orange segment from h to x (its within-hospital distance). `toy` has columns hospital and x,
    with each hospital's rows together."""
    hospitals = list(dict.fromkeys(toy["hospital"]))
    if toy["hospital"].tolist() != sorted(
        toy["hospital"], key=hospitals.index
    ) or hospitals != sorted(hospitals):
        raise ValueError("Expected the rows sorted by hospital")
    x = toy["x"].to_numpy(dtype=float)
    m = x.mean()
    h = toy.groupby("hospital")["x"].transform("mean").to_numpy()
    pos = np.arange(len(toy), dtype=float)
    span = max(abs(x - m).max(), 0.1)
    labels = []
    for name in hospitals:
        k = int((toy["hospital"] == name).sum())
        labels += [f"{name}{i}" for i in range(1, k + 1)]
    ax.scatter(pos, x, s=60, color=INK, zorder=4)
    ax.axhline(
        m, color=INK_2, linestyle="--", linewidth=1.2, label=f"m: overall average ({_num(m)})"
    )
    for name in hospitals:
        idx = pos[(toy["hospital"] == name).to_numpy()]
        level = h[int(idx[0])]
        ax.plot([idx[0] - 0.35, idx[-1] + 0.35], [level, level], color=INK, linewidth=2)
        own = x[(toy["hospital"] == name).to_numpy()]
        above = level >= m  # label beyond the hospital's farthest dot, away from the average
        ax.text(
            idx.mean(),
            own.max() + 0.12 * span if above else own.min() - 0.12 * span,
            f"Hospital {name} average h = {_num(level)}",
            ha="center",
            va="bottom" if above else "top",
            color=INK,
            fontsize=10,
        )
    between = [[(p - 0.12, m), (p - 0.12, hv)] for p, hv in zip(pos, h, strict=True)]
    within = [[(p + 0.12, hv), (p + 0.12, xv)] for p, hv, xv in zip(pos, h, x, strict=True)]
    ax.add_collection(LineCollection(between, colors=BETWEEN, linewidths=3))
    ax.add_collection(LineCollection(within, colors=WITHIN, linewidths=3))
    ax.set_xticks(pos, labels)
    ax.set_xlim(-0.7, len(toy) - 0.3)
    ax.set_ylim(m - span * 1.6, m + span * 1.6)
    ax.set_ylabel("x = log(payment ratio)")
    ax.set_xlabel("Rows (hospital and type of stay)")
    _quiet(ax, grid_axis="y")
    handles = [
        ax.lines[0],
        Patch(color=BETWEEN, label="h − m: between hospitals"),
        Patch(color=WITHIN, label="x − h: within the hospital"),
    ]
    ax.legend(handles=handles, loc="upper left", frameon=False, fontsize=9)
    return ax


def plot_budget(bars, ax):
    """One horizontal bar per entry of `bars` ({bar label: [(text, share, "between" or "within",
    explained)]}), each adding up to 1. Blue is between hospitals, orange within; a part with
    explained False is hatched and paler. Wide parts are labelled inside, narrow parts below."""
    for label, parts in bars.items():
        if any(kind not in COLOURS for _, _, kind, _ in parts):
            raise ValueError("Each part must be between or within")
        if not np.isclose(sum(v for _, v, _, _ in parts), 1):
            raise ValueError(f"The parts of {label!r} don't add up to 100%")
    names = list(bars)
    deepest = 0.0
    for y, name in enumerate(names):
        left = 0.0
        below = 0
        for text, value, kind, explained in bars[name]:
            colour = COLOURS[kind]
            ax.barh(
                y,
                value,
                left=left,
                height=0.55,
                color=colour if explained else "white",
                edgecolor=colour,
                hatch=None if explained else HATCH,
                linewidth=1.2,
            )
            label = f"{text}\n{value:.1%}"
            if value >= 0.12:
                box = None if explained else {"facecolor": "white", "edgecolor": "none", "pad": 1}
                ax.text(
                    left + value / 2,
                    y,
                    label,
                    ha="center",
                    va="center",
                    fontsize=10,
                    color="white" if explained else INK,
                    bbox=box,
                )
            else:
                ax.annotate(
                    label.replace("\n", " "),
                    xy=(left + value / 2, y + 0.28),
                    xytext=(left + value / 2, y + 0.36 + STEP * below),
                    ha="right" if below % 2 == 0 else "left",  # alternate, so leaders can't cross
                    va="top",
                    fontsize=9,
                    color=INK,
                    arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.8},
                )
                below += 1
                deepest = max(deepest, y + 0.36 + STEP * below + 0.1)
            left += value
    ax.set_yticks(range(len(names)), names)
    ax.set_ylim(max(len(names) - 0.4, deepest + 0.1), -0.6)
    ax.set_xlim(0, 1)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Share of all the spread (variance) of x = log(payment ratio)")
    _quiet(ax, grid_axis=None)
    ax.tick_params(axis="y", labelsize=11, labelcolor=INK, length=0)
    ax.spines["left"].set_visible(False)
    return ax


def plot_sensitivity(
    table, ax, reference, interval=None, reference_label=None, interval_label=None
):
    """Dot chart: one row per check (the table's index, top to bottom), a dot at its share
    (column share) with the value written beside it, a solid line at the headline `reference`
    and, if given, a pale band for its bootstrap `interval` (low, high). An optional column group
    starts a new block, with the group's name as a small bold heading in a slot of its own.
    `reference_label` and `interval_label`, if given, are written above the line and the band."""
    groups = table["group"].tolist() if "group" in table else [None] * len(table)
    y, headings, slot = [], [], -1
    for i, g in enumerate(groups):
        if g is not None and (i == 0 or g != groups[i - 1]):
            slot += 1
            headings.append((slot, g))
        slot += 1
        y.append(slot)
    y = np.array(y, dtype=float)
    if interval is not None:
        ax.axvspan(*interval, color=BAND, linewidth=0, zorder=0)
    ax.axvline(reference, color=INK_2, linewidth=1.2, zorder=1)
    shares = table["share"].to_numpy(dtype=float)
    ax.hlines(y, reference, shares, color=LIGHT, linewidth=1.5, zorder=2)
    ax.scatter(shares, y, s=50, color=BETWEEN, zorder=3)
    for yi, v in zip(y, shares, strict=True):
        right = v >= reference
        ax.text(
            v + (0.006 if right else -0.006),
            yi,
            f"{v:.1%}",
            ha="left" if right else "right",
            va="center",
            fontsize=10,
            color=INK,
        )
    for yi, g in headings:
        ax.text(
            -0.01,
            yi + 0.15,
            g,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=10,
            color=INK,
            fontweight="bold",
        )
    if reference_label is not None:
        ax.text(
            reference,
            -0.9,
            f"{reference_label} {reference:.1%}",
            ha="center",
            va="bottom",
            fontsize=9,
            color=INK,
        )
    if interval is not None and interval_label is not None:
        ax.text(
            interval[1] + 0.004,
            -0.9,
            interval_label,
            ha="left",
            va="bottom",
            fontsize=9,
            color=INK_2,
        )
    ax.set_yticks(y, list(table.index))
    ax.set_ylim(slot + 0.6, -0.6)
    lo, hi = min(shares.min(), reference), max(shares.max(), reference)
    ax.set_xlim(lo - 0.05, hi + 0.05)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Share of the spread that lies between hospitals")
    _quiet(ax, grid_axis="x")
    ax.tick_params(axis="y", labelcolor=INK_2, length=0)
    return ax


def plot_hospital_strips(rows, hospitals, ax, low=1 / 1.5, high=1.5, cap=4.0):
    """One line per hospital (bottom to top in the order given): a dot per type of stay at its
    payment ratio, on a log scale, and a black mark at the hospital's middle (median) ratio.
    `rows` has columns ccn and ratio. The lines at `low`, 1 and `high` are labelled on the
    chart. Ratios above `cap` are drawn at the cap as a right-pointing marker, with a note giving
    the largest one, so one extreme hospital can't stretch the axis."""
    dots, beyond, middles = [], [], []
    for y, h in enumerate(hospitals):
        r = rows.loc[rows["ccn"] == h, "ratio"].to_numpy(dtype=float)
        if len(r) == 0:
            raise ValueError(f"No rows for {h}")
        dots += [(v, y) for v in r if v <= cap]
        beyond += [(v, y) for v in r if v > cap]
        middles.append((min(float(np.exp(np.median(np.log(r)))), cap), y))
    dots = np.array(dots, dtype=float).reshape(-1, 2)
    ax.scatter(dots[:, 0], dots[:, 1], s=9, alpha=0.45, color=BETWEEN, linewidths=0, zorder=2)
    middles = np.array(middles)
    ax.scatter(middles[:, 0], middles[:, 1], marker="|", s=300, color=INK, zorder=3)
    if beyond:
        ys = [y for _, y in beyond]
        ax.scatter([cap] * len(ys), ys, marker=">", s=40, color=BETWEEN, zorder=3)
        top = max(v for v, _ in beyond)
        ax.text(
            cap * 0.97,
            max(ys) - 0.45,
            f"off the scale:\nup to {top:.1f}",
            ha="right",
            va="top",
            fontsize=9,
            color=INK,
        )
    # Labels above the top line: low to the left of its line, high to the right, 1 one level up.
    for x, style, text, ha, level in (
        (low, "--", f"{low:.2f}: counted as low ", "right", 0.2),
        (1.0, ":", "1: paid like peers", "center", 0.9),
        (high, "--", f" {high:g}: counted as high", "left", 0.2),
    ):
        ax.axvline(x, color=INK_2, linestyle=style, linewidth=1)
        ax.text(x, len(hospitals) + level, text, ha=ha, va="bottom", fontsize=9, color=INK)
    ax.set_xscale("log")
    lo = min(0.25, float(dots[:, 0].min()) * 0.9) if len(dots) else 0.25
    ax.set_xlim(lo, cap * 1.08)
    ticks = [t for t in (0.25, 0.5, low, 1, high, 2, 4) if lo <= t <= cap]
    ax.set_xticks(ticks, [f"{t:.2f}".rstrip("0").rstrip(".") for t in ticks])
    ax.minorticks_off()
    ax.set_ylim(-0.8, len(hospitals) + 1.6)
    ax.set_yticks([])
    ax.set_xlabel("Payment ratio (log scale: 0.5 and 2 are the same distance from 1)")
    ax.set_ylabel(f"{len(hospitals)} hospitals, one per line")
    _quiet(ax, grid_axis=None)
    return ax
