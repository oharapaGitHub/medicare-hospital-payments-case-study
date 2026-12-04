"""Charts that tell the hospital-wide story. Each draws on an axis you pass in."""

import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, LogLocator, PercentFormatter

LOW, HIGH = 1 / 1.5, 1.5
TICKS = [0.25, 0.5, LOW, 1, HIGH, 2, 4]
TICK_LABELS = ["0.25", "0.5", "0.67", "1", "1.5", "2", "4"]
NAMES = {"ccn": ("hospitals", "types of stay"), "drg": ("types of stay", "hospitals")}

# Colours for the notebook 04 charts: one blue for what is kept, a grey for what is left out.
KEPT, EARLIER, LEFT_OUT = "#257de0", "#9dc8f7", "#c2c2c2"
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"

# The words for each chart in notebook 04: what is ranked (one, many), what is counted (one, many).
WORDS = {
    "drg": {
        "one": "type of stay",
        "many": "types of stay",
        "per_one": "hospital",
        "per": "hospitals",
        "y": "Number of hospitals that treat this type of stay",
        "middle": "Middle type of stay",
    },
    "ccn": {
        "one": "hospital",
        "many": "hospitals",
        "per_one": "type of stay",
        "per": "types of stay",
        "y": "Number of types of stay this hospital treats",
        "middle": "Middle hospital",
    },
}


def _plural(k, one, many):
    return f"{k:,} {one if k == 1 else many}"


def _ordinal(k):
    suffix = "th" if 10 <= k % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(k % 10, "th")
    return f"{k:,}{suffix}"


def _rank_ticks(n):
    """Tick positions (from 0) and labels (1st, 500th, ...) for n things ranked from 1."""
    step = next(s for s in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000) if n / s <= 7)
    ranks = [1, *range(step, n + 1, step)]
    return [r - 1 for r in ranks], [_ordinal(r) for r in ranks]


def _quiet(ax):
    """Recessive chrome: no box, hairline grey axes and ticks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(LEFT_OUT)
    ax.tick_params(colors=INK_2, labelcolor=INK_2)
    ax.xaxis.label.set_color(INK)
    ax.yaxis.label.set_color(INK)


def presence_matrix(rows):
    """Return 1 where a hospital (ccn) has a type of stay (drg), busiest first, ties by name."""
    if rows.duplicated(["ccn", "drg"]).any():
        raise ValueError("A hospital and type of stay appear more than once")
    m = pd.crosstab(rows["ccn"], rows["drg"])
    hospitals = sorted(m.index, key=lambda h: (-m.loc[h].sum(), h))
    stays = sorted(m.columns, key=lambda d: (-m[d].sum(), d))
    return m.loc[hospitals, stays]


def count_per(rows, column):
    """Types of stay per hospital (column 'ccn'), or hospitals per type of stay ('drg')."""
    if column not in NAMES:
        raise ValueError("Expected ccn or drg")
    return rows.groupby(column).size()


def count_stages(stages):
    """Rows, hospitals (ccn) and types of stay (drg) at each named step, in the order given."""
    return pd.DataFrame(
        {
            name: {
                "Rows": len(rows),
                "Hospitals": rows["ccn"].nunique(),
                "Types of stay": rows["drg"].nunique(),
            }
            for name, rows in stages.items()
        }
    ).T


def plot_funnel(table, axes):
    """One panel per column of `table` (from count_stages): a bar per step, first step at the
    top, each labelled with its count. The last step (what is analysed) is the darker blue."""
    colours = [EARLIER] * (len(table) - 1) + [KEPT]
    y = np.arange(len(table))
    for i, (ax, column) in enumerate(zip(axes, table.columns, strict=True)):
        values = table[column].to_numpy()
        ax.barh(y, values, height=0.6, color=colours)
        for yi, v in zip(y, values, strict=True):
            ax.annotate(
                f"{v:,}",
                xy=(v, yi),
                xytext=(4, 0),
                textcoords="offset points",
                va="center",
                color=INK,
                fontsize=10,
            )
        if i == 0:
            ax.set_yticks(y, list(table.index))
        else:
            ax.tick_params(labelleft=False)
        ax.set_ylim(len(table) - 0.5, -0.5)
        ax.set_xlim(0, values.max() * 1.45)
        ax.set_xticks([])
        ax.set_title(column, color=INK, loc="left", fontsize=11)
        _quiet(ax)
        ax.spines["bottom"].set_visible(False)
        ax.tick_params(left=False)
    return axes


def plot_presence(matrix, ax, kept=None, minimum=None):
    """Draw the hospital x type-of-stay grid (blue = the hospital treats it). With `kept`, a
    labelled line marks the last kept hospital and the hospitals below it are greyed out."""
    if kept is not None and minimum is None:
        raise ValueError("Give the minimum number of types of stay with a cut-off")
    n_hospitals, n_stays = matrix.shape
    ax.imshow(
        matrix.to_numpy(),
        aspect="auto",
        interpolation="antialiased",
        cmap=ListedColormap(["#ffffff", KEPT]),
        vmin=0,
        vmax=1,
    )
    ax.set_xlabel(f"{n_stays:,} types of stay, ranked: most hospitals on the left")
    ax.set_ylabel(f"{n_hospitals:,} hospitals, ranked: most types of stay at the top")
    ax.set_xticks(*_rank_ticks(n_stays))
    ax.set_yticks(*_rank_ticks(n_hospitals))
    _quiet(ax)
    if kept is not None:
        ax.axhline(kept - 0.5, color=INK, linewidth=1.5)
        ax.axhspan(kept - 0.5, n_hospitals - 0.5, color=LEFT_OUT, alpha=0.45, linewidth=0)
        box = {"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 2}
        x = n_stays - 0.5 - n_stays * 0.01
        ax.text(
            x,
            kept - 0.5 - n_hospitals * 0.01,
            f"▲ {_plural(kept, 'hospital', 'hospitals')} kept: "
            f"{minimum} or more types of stay each",
            ha="right",
            va="bottom",
            color=INK,
            bbox=box,
        )
        ax.text(
            x,
            kept - 0.5 + n_hospitals * 0.01,
            f"▼ {_plural(n_hospitals - kept, 'hospital', 'hospitals')} left out: "
            f"fewer than {minimum} types of stay",
            ha="right",
            va="top",
            color=INK,
            bbox=box,
        )
    return ax


def plot_counts(counts, ax, minimum, column):
    """Rank chart: one bar per hospital (column 'ccn') or type of stay ('drg'), tallest first, on
    a log scale. Bars below the minimum are grey; the minimum, how many are kept and left out,
    and the middle (median) are written on the chart."""
    if column not in WORDS:
        raise ValueError("Expected ccn or drg")
    if counts.empty:
        raise ValueError("Expected at least one count")
    w = WORDS[column]
    values = counts.sort_values(ascending=False, kind="stable").to_numpy()
    n = len(values)
    keep = values >= minimum
    k = int(keep.sum())
    x = np.arange(n)
    ax.bar(x, values, width=1.0, color=np.where(keep, KEPT, LEFT_OUT), linewidth=0)
    ax.set_yscale("log")
    top = values.max() * 4
    ax.set_ylim(0.8, top)
    ax.set_xlim(-0.5, n - 0.5)
    ticks = [t for t in (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000) if t < top]
    ax.set_yticks(ticks, [f"{t:,}" for t in ticks])
    ax.minorticks_off()
    ax.set_xticks(*_rank_ticks(n))
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)
    ax.set_ylabel(f"{w['y']}\n(log scale: 1, 10, 100, 1,000 are evenly spaced)")
    ax.set_xlabel(f"{n:,} {w['many']}, ranked from most {w['per']} (left) to fewest (right)")
    _quiet(ax)

    ax.axhline(minimum, color=INK, linewidth=1.2)
    ax.text(
        n - 0.5,
        minimum * 1.1,
        f"Minimum: {_plural(minimum, w['per_one'], w['per'])}",
        ha="right",
        va="bottom",
        color=INK,
        fontweight="bold",
    )
    ax.text(
        k / 2,
        minimum**0.5,  # halfway up to the minimum on the log scale, inside the blue bars
        f"{_plural(k, w['one'], w['many'])} kept",
        ha="center",
        va="center",
        color="white",
        fontweight="bold",
    )
    ax.text(
        k + (n - k) / 2,
        minimum * 4,
        f"{_plural(n - k, w['one'], w['many'])} left out:\nfewer than {minimum} {w['per']} each",
        ha="center",
        va="bottom",
        color=INK,
    )
    ax.axvline(k - 0.5, color=INK_2, linewidth=1)  # between the last kept and the first left out

    middle = float(np.median(values))
    ax.plot(
        [(n - 1) / 2],
        [middle],
        "o",
        color=INK,
        markersize=7,
        markeredgecolor="white",
        markeredgewidth=2,
    )
    ax.annotate(
        f"{w['middle']}: {_plural_g(middle, w['per_one'], w['per'])}\n(half are above, half below)",
        xy=((n - 1) / 2, middle),
        xytext=(18, 28),
        textcoords="offset points",
        color=INK,
        arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 1},
    )
    return ax


def _plural_g(v, one, many):
    return f"{v:,g} {one if v == 1 else many}"


def _log_axis(ax, label):
    ax.set_xscale("log")
    ax.set_xticks(TICKS, TICK_LABELS)
    ax.minorticks_off()
    ax.set_xlabel(label)


def plot_strips(ratios, hospitals, ax):
    """One line per hospital: a dot per type of stay, and a mark at its middle (log median)."""
    for y, h in enumerate(hospitals):
        r = ratios.loc[ratios["ccn"] == h, "ratio"]
        if r.empty:
            raise ValueError(f"No rows for {h}")
        ax.scatter(r, np.full(len(r), y), s=8, alpha=0.4, color="tab:blue")
        ax.scatter([np.exp(np.log(r).median())], [y], marker="|", s=300, color="black")
    for x, style in ((LOW, "--"), (1, ":"), (HIGH, "--")):
        ax.axvline(x, color="grey", linestyle=style)
    _log_axis(ax, "Payment ratio (log scale: 0.5 and 2 are the same distance from 1)")
    ax.set_yticks([])
    return ax


def plot_middle_ratios(middle, ax):
    """Histogram of each hospital's middle payment ratio, with the two hospital-wide lines."""
    ax.hist(middle, bins=np.geomspace(middle.min(), middle.max(), 60), color="tab:blue")
    for x in (LOW, HIGH):
        ax.axvline(x, color="red", linestyle="--")
    _log_axis(ax, "Hospital's middle payment ratio (log scale)")
    ax.set_ylabel("Hospitals")
    ax.set_title(
        f"{len(middle):,} hospitals: {(middle <= LOW).sum():,} at 0.67 or less, "
        f"{(middle >= HIGH).sum():,} at 1.5 or more"
    )
    return ax


def plot_spread(log_ratio, hospital, axes):
    """Left: every row's ratio. Right: each row replaced by its hospital's average. Returns
    the share of the spread that is between hospitals."""
    average = log_ratio.groupby(hospital).transform("mean")
    share = average.var(ddof=0) / log_ratio.var(ddof=0)
    bins = np.linspace(min(log_ratio.min(), -1.5), max(log_ratio.max(), 1.5), 80)
    left, right = axes
    for ax, values, title in (
        (left, log_ratio, "Every row's payment ratio: all the spread"),
        (
            right,
            average,
            f"Each row set to its hospital's average: {share:.1%} of the spread is left",
        ),
    ):
        ax.hist(values, bins=bins, color="tab:blue")
        ax.set_title(title)
        ticks = np.log(TICKS)
        ax.set_xticks(ticks, TICK_LABELS)
        ax.set_xlabel("Payment ratio (log scale)")
    left.set_ylabel("Rows")
    return share


def plot_shares(labels, shares, ax):
    """Horizontal bars of shares between 0 and 1, each labelled as a percentage."""
    ax.barh(labels, shares, color="tab:blue")
    for y, v in enumerate(shares):
        ax.text(v + 0.01, y, f"{v:.1%}", va="center")
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of the spread that comes from which hospital it is")
    return ax


# Charts for notebook 05: the peer level and small groups.

WIDE_TICKS = [*TICKS, 8, 16]
WIDE_LABELS = [*TICK_LABELS, "8", "16"]


def _ticks_in(values):
    """The wide ticks and their labels that fall within the values' range."""
    pairs = [
        (t, label)
        for t, label in zip(WIDE_TICKS, WIDE_LABELS, strict=True)
        if values.min() <= t <= values.max()
    ]
    return [t for t, _ in pairs], [label for _, label in pairs]


def plot_log_histogram(
    values, ax, xlabel, ylabel, title, marks=(LOW, 1, HIGH), ticks=None, log_y=False
):
    """Histogram of ratios on a log scale, with a dashed line at each mark. With log_y, the counts
    are on a log scale too, so a handful of rows in the tails still show."""
    ax.hist(values, bins=np.geomspace(values.min(), values.max(), 60), color="tab:blue")
    if log_y:
        ax.set_yscale("log")
    for x in marks:
        ax.axvline(x, color="red" if x != 1 else "grey", linestyle="--" if x != 1 else ":")
    ax.set_xscale("log")
    if ticks is None:
        ax.set_xticks(*_ticks_in(values))
    else:
        ax.set_xticks(list(ticks), [f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlim(values.min(), values.max())
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    return ax


def plot_peer_levels(pays, levels, ax, title, relative_to=None):
    """Histogram of hospitals' average payments on a log scale, so one very high payment doesn't
    squash the rest, with one labelled line per peer level. With `relative_to` (the median), every
    payment and level is shown divided by it, with no dollar figures."""
    if relative_to is not None:
        pays = pays / relative_to
        levels = {k: v / relative_to for k, v in levels.items()}
    ax.hist(pays, bins=np.geomspace(pays.min(), pays.max(), 40), color="tab:blue", alpha=0.7)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(subs=(1, 2, 5)))
    if relative_to is None:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"${v:,.0f}"))
    else:
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.minorticks_off()
    styles = ["-", "--", ":", "-."]
    colours = ["tab:red", "tab:orange", "black", "tab:green"]
    for i, (label, value) in enumerate(levels.items()):
        text = f"${value:,.0f}" if relative_to is None else f"{value:.2f} times the median"
        ax.axvline(
            value,
            color=colours[i % 4],
            linestyle=styles[i % 4],
            linewidth=2,
            label=f"{label}: {text}",
        )
    ax.legend()
    if relative_to is None:
        ax.set_xlabel("Hospital's average payment per stay (dollars, log scale)")
    else:
        ax.set_xlabel("Hospital's average payment ÷ median of all hospitals (log scale)")
    ax.set_ylabel("Hospitals")
    ax.set_title(title)
    return ax


def plot_bars(table, ax, ylabel, title, fmt="{:,.0f}", xlabel=None):
    """Grouped bars: one group per row of `table`, one bar per column, each labelled."""
    width = 0.8 / len(table.columns)
    x = np.arange(len(table))
    for i, column in enumerate(table.columns):
        values = table[column].to_numpy(dtype=float)
        ax.bar(x + (i - (len(table.columns) - 1) / 2) * width, values, width, label=column)
        for xi, v in zip(x + (i - (len(table.columns) - 1) / 2) * width, values, strict=True):
            if not np.isnan(v):
                ax.text(xi, v, fmt.format(v), ha="center", va="bottom", fontsize=9)
    ax.set_xticks(x, [str(i) for i in table.index])
    ax.legend(loc="upper left", bbox_to_anchor=(1.01, 1), frameon=False)
    if "%" in fmt:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylabel(ylabel)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    ax.set_title(title)
    ax.margins(y=0.15)
    return ax


def plot_crosstab(table, ax, title):
    """Grid of counts: rows are one way of flagging, columns another; each cell shows its count.
    The colour is on a log scale so small counts still show."""
    counts = table.to_numpy()
    shade = np.log1p(counts)
    ax.imshow(shade, cmap="Blues", aspect="auto")
    for (r, c), v in np.ndenumerate(counts):
        dark = shade[r, c] > shade.max() * 0.6
        ax.text(c, r, f"{v:,}", ha="center", va="center", color="white" if dark else "black")
    ax.set_xticks(range(counts.shape[1]), [str(c) for c in table.columns])
    ax.set_yticks(range(counts.shape[0]), [str(i) for i in table.index])
    ax.set_xlabel(table.columns.name)
    ax.set_ylabel(table.index.name)
    ax.set_title(title)
    return ax


def plot_ratio_vs_discharges(n, ratio, ax, title):
    """One dot per row: its discharges across, its adjusted ratio up, with the flag lines."""
    ax.scatter(n, ratio, s=3, alpha=0.15, color="tab:blue")
    for y, style in ((LOW, "--"), (1, ":"), (HIGH, "--")):
        ax.axhline(y, color="red" if y != 1 else "grey", linestyle=style)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ticks = [t for t in (11, 20, 50, 100, 200, 500, 1000, 2000, 5000) if t <= n.max()]
    ax.set_xticks(ticks, [f"{t:,}" for t in ticks])
    ax.set_yticks(*_ticks_in(ratio))
    ax.minorticks_off()
    ax.set_xlabel("Discharges (stays) behind the row's average (log scale)")
    ax.set_ylabel("Adjusted ratio (log scale)")
    ax.set_title(title)
    return ax


def plot_robust_distances(z, ax, title, ks=(2.5, 3, 4), log_y=False):
    """Histogram of each row's robust distance from its type of stay's median (in scaled MADs
    [median absolute deviations]), with a pair of lines at minus and plus k for each cut-off, one
    style per cut-off. Rows with no distance (a MAD of 0) aren't drawn. With log_y, the counts are
    on a log scale, so a handful of rows in the tails still show."""
    z = z.dropna()
    ax.hist(z, bins=np.linspace(z.min(), z.max(), 80), color="tab:blue", alpha=0.8)
    if log_y:
        ax.set_yscale("log")
    ax.axvline(0, color="grey", linestyle=":", label="Median (0)")
    styles = ["--", "-", "-.", ":"]
    colours = ["tab:orange", "tab:red", "tab:purple", "black"]
    for i, k in enumerate(ks):
        beyond = int((z.abs() > k).sum())
        label = f"k = {k:g}: {beyond:,} {'row' if beyond == 1 else 'rows'} beyond"
        for sign in (-1, 1):
            ax.axvline(
                sign * k,
                color=colours[i % 4],
                linestyle=styles[i % 4],
                linewidth=1.5,
                label=label if sign == 1 else None,
            )
    ax.legend(loc="upper right")
    ax.set_xlabel("Distance from the median log payment, in scaled MADs (MAD × 1.4826)")
    ax.set_ylabel("Rows (log scale)" if log_y else "Rows")
    ax.set_title(title)
    return ax


# Panels lined up under the grid (notebook 04): one position per type of stay or per hospital.

DOLLAR_TICKS = [1_000, 2_000, 5_000, 10_000, 20_000, 50_000, 100_000, 200_000, 500_000]
COUNT_TICKS = [10, 100, 1_000, 10_000, 100_000, 1_000_000]


def stay_summary(rows, order, column="pay"):
    """For each type of stay (drg), in `order`: the spread of hospitals' average payments
    (`column`, total payment `pay` by default; each hospital counts once: 10th, 25th, 50th, 75th
    and 90th percentiles), the total Medicare discharges (`n`) and the number of hospitals."""
    missing = [d for d in order if d not in set(rows["drg"])]
    if missing:
        raise ValueError(f"No rows for {missing[0]}")
    g = rows.groupby("drg")
    quantiles = g[column].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).unstack()
    quantiles.columns = ["p10", "p25", "median", "p75", "p90"]
    out = quantiles.assign(discharges=g["n"].sum(), hospitals=g["ccn"].nunique())
    return out.loc[list(order)]


def _log_ticks(ax, values, ticks, fmt):
    low, high = values.min() / 1.3, values.max() * 1.3
    ax.set_yscale("log")
    ax.set_ylim(low, high)
    shown = [t for t in ticks if low <= t <= high]
    ax.set_yticks(shown, [fmt(t) for t in shown])
    ax.minorticks_off()
    ax.grid(axis="y", color=GRID, linewidth=1)
    ax.set_axisbelow(True)


PAYMENT_LABEL = "Hospital's average total payment per stay\n(all payers, log scale)"


def plot_payment_bands(summary, ax, ylabel=PAYMENT_LABEL):
    """One column per type of stay (in the summary's order): a grey whisker from the 10th to the
    90th percentile of hospitals' average payments, a blue band from the 25th to the 75th, and a
    dark dot at the middle (median). Log scale in dollars."""
    x = np.arange(len(summary))
    ax.vlines(x, summary["p10"], summary["p90"], color="#9c9c9c", linewidth=0.8)
    ax.bar(
        x,
        summary["p75"] - summary["p25"],
        bottom=summary["p25"],
        width=0.8,
        color=EARLIER,
        linewidth=0,
    )
    ax.scatter(x, summary["median"], s=3, color=INK, zorder=3, linewidths=0)
    ax.set_xlim(-0.5, len(summary) - 0.5)
    _log_ticks(
        ax,
        pd.concat([summary["p10"], summary["p90"]]),
        DOLLAR_TICKS,
        lambda t: f"${t:,.0f}",
    )
    ax.set_ylabel(ylabel)
    handles = [
        Line2D([], [], color=INK, marker="o", linestyle="", markersize=4),
        Patch(color=EARLIER),
        Line2D([], [], color="#9c9c9c", linewidth=2),
    ]
    ax.legend(
        handles,
        [
            "Middle hospital (median)",
            "Middle half of hospitals (25th to 75th percentile)",
            "Middle 80 per cent of hospitals (10th to 90th percentile)",
        ],
        loc="upper left",
        frameon=False,
        fontsize=9,
        labelcolor=INK,
    )
    _quiet(ax)
    return ax


def plot_totals(totals, ax, ylabel, kept=None):
    """One bar per position, in the order given (log scale). With `kept`, bars after the first
    `kept` are grey, to match the cut-off in the chart above."""
    x = np.arange(len(totals))
    colours = [KEPT if kept is None or i < kept else LEFT_OUT for i in x]
    ax.bar(x, totals.to_numpy(), width=1.0, color=colours, linewidth=0)
    ax.set_xlim(-0.5, len(totals) - 0.5)
    _log_ticks(ax, totals, [1, *COUNT_TICKS], lambda t: f"{t:,}")
    ax.set_ylim(bottom=max(totals.min() / 1.3, 0.8))
    ax.set_ylabel(ylabel)
    _quiet(ax)
    return ax
