"""Tests for the notebook 08 charts. Made-up data only."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import pytest
from matplotlib.colors import to_hex, to_rgb

from hospital_analysis import charts_after as ca

VERSIONS = ("before", "cms", "typical")


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


def texts(ax):
    return [t.get_text() for t in ax.texts]


def legend_texts(holder):
    return [t.get_text() for t in holder.get_legend().get_texts()]


def contrast_with_white(colour):
    """WCAG [Web Content Accessibility Guidelines] contrast ratio of a colour against white."""

    def channel(c):
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(c) for c in to_rgb(colour))
    return 1.05 / (0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05)


# ---------------------------------------------------------------- colours


def test_every_version_has_its_own_colour_style_marker_and_name():
    assert set(ca.COLOURS) == set(VERSIONS) == set(ca.STYLES) == set(ca.LABELS)
    assert set(ca.MARKERS) == set(ca.SHORT) == set(VERSIONS)
    assert len(set(ca.COLOURS.values())) == 3


def test_every_version_colour_has_at_least_3_to_1_contrast_on_white():
    for colour in ca.COLOURS.values():
        assert contrast_with_white(colour) >= 3


def test_version_legend_puts_one_shared_legend_below_the_panels():
    fig, _ = plt.subplots(1, 2, layout="constrained")
    ca.version_legend(fig, VERSIONS, "bar", extra=("Evenly spread", ca.OTHER))
    assert len(fig.legends) == 1
    got = [t.get_text() for t in fig.legends[0].get_texts()]
    assert got == [ca.LABELS[v] for v in VERSIONS] + ["Evenly spread"]
    plt.close(fig)
    fig, _ = plt.subplots()
    ca.version_legend(fig, VERSIONS, "line")
    assert len(fig.legends[0].get_texts()) == 3
    plt.close(fig)
    fig, _ = plt.subplots()
    ca.version_legend(fig, VERSIONS, "line", hollow="Random pick")
    assert [t.get_text() for t in fig.legends[0].get_texts()][-1] == "Random pick"
    plt.close(fig)


def test_group_legend_names_the_two_overlap_groups_once_for_the_figure():
    fig, axes = plt.subplots(1, 2, layout="constrained")
    for a in axes:
        ca.plot_overlap(pd.Series({"x": 1, "y": 2}), a, "t", n_before=1, legend=False)
        assert a.get_legend() is None
    ca.group_legend(fig)
    got = [t.get_text() for t in fig.legends[0].get_texts()]
    assert got == ["On the 'before' list", "New: joined after (a) or (b)"]
    plt.close(fig)


# ---------------------------------------------------------------- share against level


def test_share_vs_level_puts_the_notes_in_the_title_not_over_the_dots(ax):
    profile = pd.DataFrame(
        {"middle ratio": [0.8, 1.0, 2.0], "rows": [10, 20, 10], "extreme share": [0, 0.1, 1.0]},
        index=list("abc"),
    )
    ca.plot_share_vs_level(profile, ax, "A title", "before")
    title = ax.get_title(loc="left")
    assert title.startswith("A title\n")
    assert "1 hospital extreme on every row" in title
    # Middle share at hospitals paid 1.5 times or more (c: 100%) and at the others (a, b: 5%).
    assert title.split("\n")[2] == "middle share extreme: paid 1.5× or more 100%; others 5%"
    assert texts(ax) == ["1.5× peers"]  # the only text inside the plot labels the dotted line
    dots = ax.collections[0]
    assert len(dots.get_offsets()) == 3
    assert dots.get_alpha() == pytest.approx(0.7)
    assert dots.get_sizes()[0] == 12
    assert ax.get_xscale() == "log"


def test_share_vs_level_handles_no_hospital_on_every_row_and_none_paid_more(ax):
    profile = pd.DataFrame(
        {"middle ratio": [0.8, 1.2], "rows": [10, 10], "extreme share": [0, 0.5]}, index=list("ab")
    )
    ca.plot_share_vs_level(profile, ax, "t", "typical", ylabel=False, xlabel="Custom label")
    title = ax.get_title(loc="left")
    assert "No hospital extreme on every row" in title
    assert "no hospital paid 1.5× or more" in title
    assert ax.get_ylabel() == ""
    assert ax.get_xlabel() == "Custom label"


# ---------------------------------------------------------------- one type of stay


def test_strip_labels_both_cut_offs_and_has_a_legend_entry_per_version(ax):
    idx = list("abcd")
    ratios = {v: pd.Series([0.8, 1.0, 1.1, 3.0], index=idx) for v in VERSIONS}
    cuts = {v: (0.5, 2.0) for v in VERSIONS}
    extreme = {v: pd.Series([False, False, False, True], index=idx) for v in VERSIONS}
    ca.plot_strip(ratios, cuts, extreme, pd.Index(["d"]), ax, "Strip")
    assert [t.get_text() for t in ax.get_yticklabels()] == [ca.LABELS[v] for v in VERSIONS]
    assert len(ax.collections) == 3 * 3  # every dot, the extreme ones, the ringed ones
    assert texts(ax).count("×0.5") == 3 and texts(ax).count("×2.0") == 3
    cut_bars = [line for line in ax.lines if line.get_linewidth() == 3]
    assert len(cut_bars) == 6
    # The cut-off bars sit behind every hospital's mark, ringed or not.
    assert max(b.get_zorder() for b in cut_bars) < min(c.get_zorder() for c in ax.collections)
    legend = legend_texts(ax)
    assert legend[0] == "Extreme before (ringed on every line)"
    assert legend[1:] == [f"Extreme {ca.SHORT[v]} (filled)" for v in VERSIONS]


# ---------------------------------------------------------------- the ruler


def test_cut_off_ranges_show_the_ruler_in_per_cent_and_the_middle_80_per_cent(ax):
    multiples = {v: pd.Series([1.2, 1.4, 2.0]) for v in VERSIONS}
    ca.plot_cut_off_ranges(multiples, ax, "Ruler")
    # 1.4 = (1 + 12%) cubed, roughly: three rulers of about +12%.
    assert texts(ax).count("×1.40 (3 rulers of about +12%)") == 3
    notes = [t for t in texts(ax) if t.startswith("middle 80%")]
    assert notes == ["middle 80% of types of stay: ×1.24 to ×1.88"] * 3


# ---------------------------------------------------------------- grouped bars


def test_grouped_bars_label_every_bar_and_hatch_version_b(ax):
    table = pd.DataFrame({v: [1, 2] for v in VERSIONS}, index=["k = 3", "k = 4"])
    ca.plot_grouped_bars(table, ax, "Rows", "Bars", xlabel="Cut-off")
    assert len(ax.patches) == 6
    assert texts(ax).count("2") == 3
    hatches = [p.get_hatch() for p in ax.patches]
    assert hatches == [None, None, None, None, ca.HATCH, ca.HATCH]
    assert ax.get_xlabel() == "Cut-off"
    assert ax.get_legend().get_bbox_to_anchor().y0 < ax.get_window_extent().y0  # below the axes


def test_grouped_bars_can_leave_the_legend_out_and_show_percentages(ax):
    table = pd.DataFrame({v: [0.5] for v in VERSIONS}, index=["Q19"])
    ca.plot_grouped_bars(table, ax, "Share", "Bars", fmt="{:.0%}", ylim=(0, 1), legend=False)
    assert texts(ax) == ["50%"] * 3
    assert ax.get_ylim() == (0, 1)
    assert ax.get_legend() is None


def test_grouped_bars_draw_the_reference_line_behind_the_bars(ax):
    table = pd.DataFrame({v: [0.5] for v in VERSIONS}, index=["High"])
    ca.plot_grouped_bars(table, ax, "Share", "Bars", fmt="{:.0%}", reference=(0.2, "All rows"))
    (line,) = ax.lines
    # In front of the bars, so it shows where the eye checks it, but behind the value labels.
    assert min(p.get_zorder() for p in ax.patches) < line.get_zorder()
    assert line.get_zorder() < min(t.get_zorder() for t in ax.texts)
    assert line.get_path_effects()  # a white halo, so it shows on dark bars too
    assert "All rows: 20%" in legend_texts(ax)
    assert all(t.get_bbox_patch() is not None for t in ax.texts)  # labels sit on white


# ---------------------------------------------------------------- concentration curves


def test_curves_write_the_shares_away_from_the_diagonal_and_mark_the_random_benchmark(ax):
    curve = pd.DataFrame({"hospitals": [0, 0.1, 1], "rows": [0, 0.9, 1]})
    ca.plot_curves(
        {v: curve for v in VERSIONS}, ax, "Curves", benchmarks={v: 0.33 for v in VERSIONS}
    )
    assert len(ax.lines) == 3 + 1 + 1  # versions, evenly spread, the 10% line
    assert any("90%" in t for t in texts(ax))
    assert "If as many rows were picked at random\n(hollow circle): about 33%" in texts(ax)
    # The note block sits in the empty lower right, below the diagonal.
    for t in ax.texts:
        x, y = t.get_position()
        assert x >= 0.5 and y < x
    hollow = [c for c in ax.collections if len(c.get_facecolors()) == 0]
    assert len(hollow) == 1  # the random benchmark at the 10% line
    assert ax.get_legend() is None  # the notebook adds one legend for both panels


def test_curves_can_round_a_benchmark_range_and_keep_their_own_legend(ax):
    curve = pd.DataFrame({"hospitals": [0, 0.1, 1], "rows": [0, 0.9, 1]})
    ca.plot_curves(
        {"before": curve, "cms": curve},
        ax,
        "C",
        benchmarks={"before": 0.36, "cms": 0.32},
        legend=True,
    )
    assert "If as many rows were picked at random\n(hollow circle): about 32% to 36%" in texts(ax)
    assert ax.get_legend() is not None


def test_curves_without_a_benchmark_write_only_the_shares(ax):
    curve = pd.DataFrame({"hospitals": [0, 0.1, 1], "rows": [0, 0.5, 1]})
    ca.plot_curves({"before": curve}, ax, "C")
    assert texts(ax) == ["Share held by the top 10% of hospitals:", "Before: 50%"]


def test_curves_need_at_least_one_version(ax):
    with pytest.raises(ValueError, match="at least one"):
        ca.plot_curves({}, ax, "Curves")


# ---------------------------------------------------------------- overlap


def test_overlap_keeps_the_given_order_and_shades_the_two_groups(ax):
    counts = pd.Series({"All three": 5, "Before only": 2, "(a) only, new": 7})
    ca.plot_overlap(counts, ax, "Overlap", n_before=2, note="A note", xlabel="Pool rows")
    assert [t.get_text() for t in ax.get_yticklabels()] == list(counts.index)
    colours = [to_hex(p.get_facecolor()) for p in ax.patches]
    assert colours == [ca.NEUTRAL, ca.NEUTRAL, ca.ACCENT]
    assert "5" in [t.strip() for t in texts(ax)]
    assert "A note" in texts(ax)
    assert legend_texts(ax) == ["On the 'before' list", "New: joined after (a) or (b)"]
    assert ax.get_xlabel() == "Pool rows"


def test_overlap_without_a_note(ax):
    ca.plot_overlap(pd.Series({"x": 1, "y": 2}), ax, "t", n_before=1)
    assert [t.strip() for t in texts(ax)] == ["1", "2"]


def test_overlap_needs_a_group_split_inside_the_bars(ax):
    with pytest.raises(ValueError, match="n_before"):
        ca.plot_overlap(pd.Series({"x": 1}), ax, "t", n_before=2)


# ---------------------------------------------------------------- stacked bars


def test_stacked_bars_label_each_total_and_its_note(ax):
    table = pd.DataFrame({"Also": [10, 9], "New": [0, 2]}, index=["Before", "After"])
    ca.plot_stacked(table, ax, "Rows", "Stacked", notes=["", "−1 stopped · +2 new"])
    assert len(ax.patches) == 4
    assert {"10", "11\n−1 stopped · +2 new"} <= set(texts(ax))


def test_stacked_bars_without_notes(ax):
    table = pd.DataFrame({"Also": [10], "New": [1]}, index=["Before"])
    ca.plot_stacked(table, ax, "Rows", "Stacked")
    assert texts(ax) == ["11"]


# ---------------------------------------------------------------- rows that move


def test_moves_have_a_no_change_line_and_named_corners(ax):
    moves = pd.DataFrame(
        {
            "status": ["stops firing", "starts firing"],
            "adjusted before": [1.5, 1.45],
            "adjusted after": [1.45, 1.52],
        }
    )
    ca.plot_moves(moves, ax, "Moves")
    assert len(ax.collections) == 2
    assert ax.get_xscale() == ax.get_yscale() == "log"
    assert len(ax.lines) == 5  # two flag lines each way, and the no-change line
    assert "No change (after = before)" in legend_texts(ax)
    for corner in (
        "high after,\nnot before",
        "high before,\nnot after",
        "low before,\nnot after",
        "low after,\nnot before",
    ):
        assert corner in texts(ax)


def test_moves_can_leave_out_inner_axis_labels(ax):
    moves = pd.DataFrame(
        {"status": ["stops firing"], "adjusted before": [0.66], "adjusted after": [0.7]}
    )
    ca.plot_moves(moves, ax, "Moves", xlabel=False, ylabel=False)
    assert ax.get_xlabel() == "" and ax.get_ylabel() == ""
