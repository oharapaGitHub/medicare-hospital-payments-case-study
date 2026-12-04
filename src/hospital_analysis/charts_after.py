"""Charts for notebook 08: extremes judged before and after allowing for each hospital's level.

Each function draws on an axis you pass in. Colours: one per version, in a fixed order (blue,
dark orange, teal), checked for colour-blind separation and at least 3:1 contrast on white; each
version also has its own line style, marker or (for version (b)) hatching, so colour is never
the only clue. Values are written on or beside the marks; notes go in titles or empty space."""

import numpy as np
from matplotlib import patheffects
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, PercentFormatter

COLOURS = {"before": "#257de0", "cms": "#a8440f", "typical": "#009a7a"}
STYLES = {"before": "-", "cms": "--", "typical": "-."}
MARKERS = {"before": "o", "cms": "s", "typical": "^"}
HATCH = "//"  # on version (b)'s bars, so it differs from "before" in more than colour
LABELS = {
    "before": "Before",
    "cms": "After (a): CMS-expected level",
    "typical": "After (b): typical payment ratio",
}
SHORT = {"before": "before", "cms": "after (a)", "typical": "after (b)"}
OTHER, INK, INK_2, GRID = "#b8b8b8", "#191919", "#555555", "#e7e7e7"
LOW, HIGH = 1 / 1.5, 1.5
RATIO_TICKS = (0.25, 0.33, 0.5, 0.67, 0.8, 1, 1.25, 1.5, 2, 3, 4, 8, 16, 32)
WIDE_TICKS = (0.25, 0.5, 0.67, 1, 1.5, 2, 4, 8, 16)  # for wide ranges, so labels don't touch
# Neutral colours for things that aren't versions (so they can't be mistaken for one).
NEUTRAL, ACCENT = "#4d4d4d", "#6a4ce2"
ON_WHITE = {"facecolor": "white", "edgecolor": "none", "pad": 1}


def _quiet(ax, grid_axis="y"):
    """Recessive chrome: no box, hairline axes, a light solid grid behind the marks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(OTHER)
    ax.tick_params(colors=INK_2, labelcolor=INK_2, labelsize=10)
    ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _ratio_axis(axis, lo, hi, choices=RATIO_TICKS):
    """Log scale with plain ratio ticks (0.5, 1, 2 ...) between lo and hi."""
    ticks = [t for t in choices if lo <= t <= hi]
    axis.set_ticks(ticks, [f"{t:g}" for t in ticks])
    axis.set_minor_formatter(FuncFormatter(lambda *_: ""))


def _title(ax, title):
    ax.set_title(title, loc="left", fontsize=12, color=INK)


def _version_handle(v, kind):
    if kind == "bar":
        return Patch(
            facecolor=COLOURS[v],
            hatch=HATCH if v == "typical" else None,
            edgecolor="white",
            label=LABELS[v],
        )
    return Line2D(
        [], [], color=COLOURS[v], linestyle=STYLES[v], marker=MARKERS[v], lw=2, label=LABELS[v]
    )


def version_legend(fig, versions, kind, extra=None, hollow=None):
    """One legend for the whole figure, below the panels: one entry per version, drawn as a bar
    (kind "bar") or a line with its marker (kind "line"), plus an optional (label, colour) line
    and an optional hollow grey circle (the random benchmark) with the label `hollow`."""
    handles = [_version_handle(v, kind) for v in versions]
    if extra is not None:
        label, colour = extra
        handles.append(Line2D([], [], color=colour, lw=1.5, label=label))
    if hollow is not None:
        handles.append(
            Line2D(
                [],
                [],
                marker="o",
                linestyle="",
                markerfacecolor="none",
                markeredgecolor=INK_2,
                markersize=8,
                label=hollow,
            )
        )
    fig.legend(
        handles=handles, loc="outside lower center", ncol=len(handles), frameon=False, fontsize=10
    )
    return fig


def plot_share_vs_level(profile, ax, title, version, ylabel=True, xlabel=None):
    """One dot per hospital: its middle payment ratio across (log scale) and the share of its
    rows that are extreme up. A dotted line marks 1.5 ("paid 1.5 times its peers or more"). The
    title's second line counts hospitals extreme on every row, and gives the middle share of rows
    extreme at hospitals paid 1.5 times or more and at the others."""
    ax.scatter(
        profile["middle ratio"],
        profile["extreme share"],
        s=12,
        alpha=0.7,
        color=COLOURS[version],
        marker=MARKERS[version],
        edgecolor="none",
    )
    ax.set_xscale("log")
    _ratio_axis(ax.xaxis, profile["middle ratio"].min(), profile["middle ratio"].max(), WIDE_TICKS)
    ax.axvline(HIGH, color=INK_2, linestyle=":", linewidth=1)
    ax.text(HIGH * 1.04, 1.06, "1.5× peers", color=INK_2, fontsize=9, va="center")
    every = int((profile["extreme share"] == 1).sum())
    note = (
        f"{every:,} hospital{'s' if every != 1 else ''} extreme on every row"
        if every
        else "No hospital extreme on every row"
    )
    high = profile["middle ratio"] >= HIGH
    if high.any():
        shares = (
            f"middle share extreme: paid 1.5× or more "
            f"{profile.loc[high, 'extreme share'].median():.0%}; "
            f"others {profile.loc[~high, 'extreme share'].median():.0%}"
        )
    else:
        shares = "no hospital paid 1.5× or more"
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_ylim(-0.03, 1.12)
    ax.set_xlabel(xlabel or "Hospital's middle payment ratio\n(log scale; 1 = paid like its peers)")
    ax.set_ylabel("Share of the hospital's rows that are extreme" if ylabel else "")
    _quiet(ax, "both")
    ax.set_title(f"{title}\n{note}\n{shares}", loc="left", fontsize=10.5, color=INK)
    return ax


def plot_strip(ratios, cuts, extreme, marked, ax, title):
    """One line per version for one type of stay: each hospital's payment ÷ the median hospital's
    (on the "after" lines, after the version's level is taken out; log scale), the version's two
    cut-offs (labelled to one decimal), the extreme hospitals filled in the version's colour and
    shape and, on every line, the hospitals that are extreme BEFORE ringed in black."""
    versions = list(ratios)
    for y, v in enumerate(versions):
        r = ratios[v]
        jitter = (np.arange(len(r)) % 5 - 2) * 0.05
        ax.scatter(r, y + jitter, s=14, color=OTHER, edgecolor="none", alpha=0.8)
        e = extreme[v]
        ax.scatter(
            r[e], y + jitter[e.to_numpy()], s=34, color=COLOURS[v], marker=MARKERS[v], zorder=3
        )
        m = r.index.isin(marked)
        ax.scatter(
            r[m], y + jitter[m], s=80, facecolor="none", edgecolor=INK, linewidth=1, zorder=4
        )
        for x in cuts[v]:
            ax.plot([x, x], [y - 0.3, y + 0.3], color=COLOURS[v], linewidth=3, zorder=0.5)
            ax.text(x, y + 0.42, f"×{x:.1f}", color=INK, fontsize=9, ha="center")
    ax.set_xscale("log")
    every = np.concatenate(
        [ratios[v].to_numpy() for v in versions] + [list(cuts[v]) for v in versions]
    )
    _ratio_axis(ax.xaxis, every.min(), every.max())
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="",
            markerfacecolor="none",
            markeredgecolor=INK,
            markersize=9,
            label="Extreme before (ringed on every line)",
        )
    ] + [
        Line2D(
            [],
            [],
            marker=MARKERS[v],
            linestyle="",
            color=COLOURS[v],
            markersize=7,
            label=f"Extreme {SHORT[v]} (filled)",
        )
        for v in versions
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.2),
        ncol=4,
        frameon=False,
        fontsize=9,
    )
    ax.set_yticks(range(len(versions)), [LABELS[v] for v in versions])
    ax.set_ylim(len(versions) - 0.4, -0.6)
    ax.set_xlabel(
        "Payment ÷ the median hospital's (on the 'after' lines, after taking out the hospital's "
        "level); log scale. Short bars = cut-offs."
    )
    _quiet(ax, "x")
    _title(ax, title)
    return ax


def plot_cut_off_ranges(multiples, ax, title, k=3):
    """For each version, the payment multiple a row must pass to be extreme high at k rulers: a
    dot at the middle type of stay, labelled with the ruler in per cent, and a line covering the
    middle 80% of types of stay (10th to 90th percentile), labelled with its two ends."""
    versions = list(multiples)
    for y, v in enumerate(versions):
        m = multiples[v]
        lo, mid, hi = m.quantile([0.1, 0.5, 0.9])
        ruler = mid ** (1 / k) - 1
        ax.plot([lo, hi], [y, y], color=COLOURS[v], linewidth=2, linestyle=STYLES[v])
        ax.scatter([mid], [y], s=60, color=COLOURS[v], marker=MARKERS[v], zorder=3)
        ax.text(
            mid,
            y - 0.24,
            f"×{mid:.2f} ({k} rulers of about +{ruler:.0%})",
            ha="center",
            fontsize=10,
            color=INK,
        )
        ax.text(
            hi * 1.02,
            y,
            f"middle 80% of types of stay: ×{lo:.2f} to ×{hi:.2f}",
            va="center",
            fontsize=9,
            color=INK_2,
        )
    ax.set_xscale("log")
    _ratio_axis(ax.xaxis, 1, 4)
    ax.set_xlim(1, 5)
    ax.set_yticks(range(len(versions)), [LABELS[v] for v in versions])
    ax.set_ylim(len(versions) - 0.5, -0.7)
    ax.set_xlabel(
        f"Payment ÷ expected payment above which a row is extreme high at k = {k} (log scale)"
    )
    _quiet(ax, "x")
    _title(ax, title)
    return ax


def plot_grouped_bars(
    table, ax, ylabel, title, fmt="{:,.0f}", ylim=None, reference=None, legend=True, xlabel=None
):
    """Grouped bars: one group per row of `table`, one bar per version (column), each labelled on
    a white background; version (b)'s bars are hatched. The legend, if wanted, sits below the
    chart. With `reference` (value, label), a dotted line in front of the bars (behind the value
    labels), named in the legend."""
    width = 0.8 / len(table.columns)
    x = np.arange(len(table))
    for i, v in enumerate(table.columns):
        pos = x + (i - (len(table.columns) - 1) / 2) * width
        values = table[v].to_numpy(dtype=float)
        ax.bar(
            pos,
            values,
            width * 0.92,
            color=COLOURS[v],
            label=LABELS[v],
            hatch=HATCH if v == "typical" else None,
            edgecolor="white",
            zorder=2,
        )
        for xi, val in zip(pos, values, strict=True):
            ax.text(
                xi,
                val,
                fmt.format(val),
                ha="center",
                va="bottom",
                fontsize=9,
                color=INK,
                bbox=ON_WHITE,
                zorder=3,
            )
    if reference is not None:
        value, label = reference
        ax.axhline(
            value,
            color=INK_2,
            linestyle=":",
            linewidth=1.8,
            zorder=2.5,
            path_effects=[patheffects.withStroke(linewidth=4, foreground="white")],
            label=f"{label}: {fmt.format(value)}",
        )
    ax.set_xticks(x, [str(i) for i in table.index])
    if legend:
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.16),
            ncol=len(table.columns) + (reference is not None),
            frameon=False,
        )
    if "%" in fmt:
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    else:
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylabel(ylabel)
    if xlabel is not None:
        ax.set_xlabel(xlabel)
    if ylim is not None:
        ax.set_ylim(*ylim)
    else:
        ax.margins(y=0.15)
    _quiet(ax)
    _title(ax, title)
    return ax


def plot_curves(curves, ax, title, benchmarks=None, legend=False):
    """Concentration curves: hospitals ranked from most extreme rows to fewest, the share of
    hospitals across and the share of extreme rows up. The grey diagonal is "evenly spread"; a
    dotted line at 10% of hospitals, a marker per version there, and, if given, a hollow grey
    marker for the random benchmark (same number of rows per hospital). The shares are written in
    the empty lower right, below the diagonal."""
    if not curves:
        raise ValueError("Expected at least one version")
    ax.plot([0, 1], [0, 1], color=OTHER, linewidth=1, label="Evenly spread across hospitals")
    ax.axvline(0.1, color=INK_2, linestyle=":", linewidth=1)
    lines = ["Share held by the top 10% of hospitals:"]
    for v, c in curves.items():
        ax.plot(
            c["hospitals"],
            c["rows"],
            color=COLOURS[v],
            linestyle=STYLES[v],
            linewidth=2,
            label=LABELS[v],
        )
        at = float(np.interp(0.1, c["hospitals"], c["rows"]))
        lines.append(f"{LABELS[v]}: {at:.0%}")
        ax.scatter([0.1], [at], color=COLOURS[v], marker=MARKERS[v], s=40, zorder=3)
    if benchmarks:
        lo, hi = min(benchmarks.values()), max(benchmarks.values())
        middle = float(np.median(list(benchmarks.values())))
        ax.scatter(
            [0.1], [middle], s=60, facecolors="none", edgecolors=INK_2, linewidths=1.5, zorder=3
        )
        span = f"{lo:.0%}" if round(lo, 2) == round(hi, 2) else f"{lo:.0%} to {hi:.0%}"
        lines.append(f"If as many rows were picked at random\n(hollow circle): about {span}")
    for i, text in enumerate(lines):
        ax.text(0.5, 0.4 - 0.065 * i, text, fontsize=10, color=INK, va="top")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Share of analysed hospitals, those with most extreme rows first")
    ax.set_ylabel("Share of all extreme rows they hold")
    if legend:
        ax.legend(loc="lower right", frameon=False)
    _quiet(ax, "both")
    _title(ax, title)
    return ax


GROUPS = (
    Patch(color=NEUTRAL, label="On the 'before' list"),
    Patch(color=ACCENT, label="New: joined after (a) or (b)"),
)


def group_legend(fig):
    """One legend below the figure naming the overlap chart's two groups."""
    fig.legend(handles=list(GROUPS), loc="outside lower center", ncol=2, frameon=False)
    return fig


def plot_overlap(counts, ax, title, n_before, note=None, xlabel="Extreme rows", legend=True):
    """Horizontal bars in the order given: the first `n_before` combinations are rows on the
    "before" list (dark grey), the rest rows that joined after (a) or (b) (violet). Each bar is
    labelled with its count; an optional note goes in the top right."""
    if not 0 < n_before < len(counts):
        raise ValueError("Expected n_before between 1 and one less than the number of bars")
    y = np.arange(len(counts))
    colours = [NEUTRAL] * n_before + [ACCENT] * (len(counts) - n_before)
    ax.barh(y, counts.to_numpy(), color=colours, height=0.6)
    for yi, v in zip(y, counts.to_numpy(), strict=True):
        ax.text(v, yi, f" {v:,}", va="center", fontsize=10, color=INK)
    ax.set_yticks(y, list(counts.index))
    ax.invert_yaxis()
    if note is not None:
        ax.text(
            0.98, 0.95, note, transform=ax.transAxes, ha="right", va="top", fontsize=10, color=INK
        )
    if legend:
        ax.legend(
            handles=list(GROUPS),
            loc="upper center",
            bbox_to_anchor=(0.5, -0.2),
            ncol=2,
            frameon=False,
        )
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.margins(x=0.15)
    ax.set_xlabel(xlabel)
    _quiet(ax, "x")
    _title(ax, title)
    return ax


def plot_stacked(table, ax, ylabel, title, notes=None):
    """Stacked bars: one bar per row of `table` (the versions), one segment per column (first
    column dark grey, second violet), with each bar's total, and its note if given, on top."""
    shades = (NEUTRAL, ACCENT)
    x = np.arange(len(table))
    bottom = np.zeros(len(table))
    for col, shade in zip(table.columns, shades, strict=False):
        values = table[col].to_numpy(dtype=float)
        ax.bar(x, values, 0.6, bottom=bottom, color=shade, label=col, edgecolor="white")
        bottom += values
    notes = notes or [""] * len(table)
    for xi, total, note in zip(x, bottom, notes, strict=True):
        label = f"{total:,.0f}" + (f"\n{note}" if note else "")
        ax.text(xi, total, label, ha="center", va="bottom", fontsize=10, color=INK)
    ax.set_xticks(x, [str(i) for i in table.index])
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_ylim(0, bottom.max() * 1.22)
    ax.set_ylabel(ylabel)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)
    _quiet(ax)
    _title(ax, title)
    return ax


def plot_moves(moves, ax, title, xlabel=True, ylabel=True):
    """One dot per row whose rule B result changes: its adjusted ratio before across and after
    up (both log scale), coloured and shaped by whether it starts or stops firing. Dotted flag
    lines at 0.67 and 1.5 on both axes, a faint "no change" diagonal, and the four corners where
    rows cross a flag line named in words."""
    looks = {
        "stops firing": (NEUTRAL, "o", "Stops firing"),
        "starts firing": (ACCENT, "s", "Starts firing"),
    }
    ax.plot([0.5, 2], [0.5, 2], color=OTHER, linewidth=1, label="No change (after = before)")
    for status, (colour, marker, label) in looks.items():
        m = moves[moves["status"] == status]
        ax.scatter(
            m["adjusted before"],
            m["adjusted after"],
            s=28,
            color=colour,
            marker=marker,
            alpha=0.75,
            label=f"{label} ({len(m):,})",
        )
    for v in (LOW, HIGH):
        ax.axvline(v, color=INK_2, linestyle=":", linewidth=1)
        ax.axhline(v, color=INK_2, linestyle=":", linewidth=1)
    corners = (
        (1.2, 1.75, "high after,\nnot before"),
        (1.75, 1.2, "high before,\nnot after"),
        (0.56, 0.85, "low before,\nnot after"),
        (0.85, 0.56, "low after,\nnot before"),
    )
    for x, y, text in corners:
        ax.text(x, y, text, fontsize=9, color=INK_2, ha="center", va="center")
    ax.set_xscale("log")
    ax.set_yscale("log")
    for axis in (ax.xaxis, ax.yaxis):
        _ratio_axis(axis, 0.5, 2)
    ax.set_xlim(0.5, 2)
    ax.set_ylim(0.5, 2)
    ax.set_xlabel("Adjusted ratio before (log scale)" if xlabel else "")
    ax.set_ylabel("Adjusted ratio after (log scale)" if ylabel else "")
    ax.legend(loc="upper left", frameon=False, fontsize=9)
    _quiet(ax, "both")
    _title(ax, title)
    return ax
