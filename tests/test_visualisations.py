"""Tests for the charts that show which types of stay each hospital has."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from hospital_analysis.visualisations import (
    count_per,
    count_stages,
    plot_counts,
    plot_funnel,
    plot_middle_ratios,
    plot_payment_bands,
    plot_presence,
    plot_spread,
    plot_strips,
    plot_totals,
    presence_matrix,
    stay_summary,
)

# Made-up rows: hospital h1 has 3 types of stay, h2 has 2, h3 has 1.
ROWS = pd.DataFrame(
    {"ccn": ["h1", "h1", "h1", "h2", "h2", "h3"], "drg": ["a", "b", "c", "a", "b", "a"]}
)


def test_presence_matrix_marks_each_row_once_and_sorts_busiest_first():
    m = presence_matrix(ROWS)
    assert list(m.index) == ["h1", "h2", "h3"]
    assert list(m.columns) == ["a", "b", "c"]
    assert m.to_numpy().tolist() == [[1, 1, 1], [1, 1, 0], [1, 0, 0]]


def test_presence_matrix_breaks_ties_by_name_so_the_order_is_fixed():
    rows = pd.DataFrame({"ccn": ["z", "y"], "drg": ["q", "p"]})
    m = presence_matrix(rows)
    assert list(m.index) == ["y", "z"] and list(m.columns) == ["p", "q"]


def test_presence_matrix_rejects_repeated_rows():
    with pytest.raises(ValueError, match="more than once"):
        presence_matrix(pd.concat([ROWS, ROWS.head(1)]))


def test_count_per_counts_types_of_stay_per_hospital_and_hospitals_per_type():
    assert count_per(ROWS, "ccn").to_dict() == {"h1": 3, "h2": 2, "h3": 1}
    assert count_per(ROWS, "drg").to_dict() == {"a": 3, "b": 2, "c": 1}


def test_count_per_rejects_an_unknown_column():
    with pytest.raises(ValueError, match="ccn or drg"):
        count_per(ROWS, "state")


def _texts(ax):
    """All the words written on the chart, with line breaks read as spaces."""
    return " | ".join(t.get_text().replace("\n", " ") for t in ax.texts)


def test_plot_presence_draws_the_matrix_with_plain_labels_and_a_labelled_cut_off():
    fig, ax = plt.subplots()
    m = presence_matrix(ROWS)
    plot_presence(m, ax, kept=2, minimum=2)
    image = ax.get_images()[0].get_array()
    assert np.array_equal(np.asarray(image), m.to_numpy())
    assert "3 hospitals" in ax.get_ylabel() and "most types of stay at the top" in ax.get_ylabel()
    assert "3 types of stay" in ax.get_xlabel() and "most hospitals on the left" in ax.get_xlabel()
    line = ax.get_lines()[0]
    assert line.get_ydata()[0] == pytest.approx(1.5)  # between the 2nd and 3rd hospital
    # the cut-off and the left-out band are named on the chart itself
    assert "2 hospitals kept: 2 or more types of stay each" in _texts(ax)
    assert "1 hospital left out: fewer than 2 types of stay" in _texts(ax)
    plt.close(fig)


def test_plot_presence_numbers_hospitals_and_types_of_stay_from_one():
    fig, ax = plt.subplots()
    plot_presence(presence_matrix(ROWS), ax)
    assert ax.get_yticklabels()[0].get_text() == "1st"
    assert ax.get_xticklabels()[0].get_text() == "1st"
    plt.close(fig)


def test_plot_presence_without_a_cut_off_draws_no_line_or_label():
    fig, ax = plt.subplots()
    plot_presence(presence_matrix(ROWS), ax)
    assert ax.get_lines() == [] and "left out" not in _texts(ax)
    plt.close(fig)


def test_plot_presence_needs_the_minimum_with_a_cut_off():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="minimum"):
        plot_presence(presence_matrix(ROWS), ax, kept=2)
    plt.close(fig)


def test_plot_counts_draws_one_bar_per_type_of_stay_ranked_and_greys_those_left_out():
    fig, ax = plt.subplots()
    counts = count_per(ROWS, "drg")  # a: 3 hospitals, b: 2, c: 1
    plot_counts(counts, ax, minimum=2, column="drg")
    assert [p.get_height() for p in ax.patches] == [3, 2, 1]  # most hospitals first
    kept, out = ax.patches[0].get_facecolor(), ax.patches[2].get_facecolor()
    assert kept == ax.patches[1].get_facecolor() and kept != out
    assert ax.get_yscale() == "log"
    assert ax.get_ylabel().startswith("Number of hospitals that treat this type of stay")
    assert ax.get_xlabel().startswith("3 types of stay, ranked")
    line = ax.get_lines()[0]
    assert line.get_ydata()[0] == 2  # the minimum, across the chart
    texts = _texts(ax)
    assert "Minimum: 2 hospitals" in texts
    assert "2 types of stay kept" in texts
    assert "1 type of stay left out: fewer than 2 hospitals each" in texts
    assert "Middle type of stay: 2 hospitals" in texts
    plt.close(fig)


def test_plot_counts_words_the_chart_for_hospitals_too():
    fig, ax = plt.subplots()
    counts = count_per(ROWS, "ccn")  # h1: 3 types of stay, h2: 2, h3: 1
    plot_counts(counts, ax, minimum=3, column="ccn")
    assert ax.get_ylabel().startswith("Number of types of stay this hospital treats")
    assert ax.get_xlabel().startswith("3 hospitals, ranked")
    texts = _texts(ax)
    assert "1 hospital kept" in texts
    assert "2 hospitals left out: fewer than 3 types of stay each" in texts
    assert "Middle hospital: 2 types of stay" in texts
    plt.close(fig)


def test_plot_counts_writes_the_kept_label_in_white_inside_the_blue_bars_below_the_minimum():
    fig, ax = plt.subplots()
    plot_counts(count_per(ROWS, "drg"), ax, minimum=2, column="drg")
    label = next(t for t in ax.texts if t.get_text().endswith("kept"))
    assert label.get_position()[1] < 2 and label.get_color() == "white"
    plt.close(fig)


def test_plot_counts_rejects_an_empty_series_or_unknown_column():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="at least one"):
        plot_counts(pd.Series(dtype=int), ax, minimum=1, column="drg")
    with pytest.raises(ValueError, match="ccn or drg"):
        plot_counts(count_per(ROWS, "drg"), ax, minimum=1, column="state")
    plt.close(fig)


def test_count_stages_counts_rows_hospitals_and_types_of_stay_at_each_step():
    stages = {"All": ROWS, "Without h3": ROWS[ROWS["ccn"] != "h3"]}
    table = count_stages(stages)
    assert list(table.index) == ["All", "Without h3"]
    assert list(table.columns) == ["Rows", "Hospitals", "Types of stay"]
    assert table.to_numpy().tolist() == [[6, 3, 3], [5, 2, 3]]


def test_plot_funnel_draws_one_labelled_panel_per_count():
    table = count_stages({"All": ROWS, "Without h3": ROWS[ROWS["ccn"] != "h3"]})
    fig, axes = plt.subplots(1, 3)
    plot_funnel(table, axes)
    for ax, column in zip(axes, table.columns, strict=True):
        assert ax.get_title(loc="left") == column
        assert [p.get_width() for p in ax.patches] == table[column].tolist()
    assert [t.get_text() for t in axes[0].get_yticklabels()] == ["All", "Without h3"]
    assert axes[0].yaxis_inverted()  # the first step at the top
    assert [t.get_text() for t in axes[0].texts] == ["6", "5"]
    plt.close(fig)


# Made-up payment ratios: hospital x is steadily low, hospital y steadily high.
RATIOS = pd.DataFrame({"ccn": ["x", "x", "y", "y"], "ratio": [0.8, 0.9, 1.6, 1.8]})


def test_plot_strips_draws_one_line_per_hospital_with_its_middle_and_the_lines():
    fig, ax = plt.subplots()
    plot_strips(RATIOS, ["x", "y"], ax)
    dots = ax.collections
    assert len(dots) == 4  # each hospital: its rows, then its middle mark
    assert np.allclose(dots[0].get_offsets()[:, 0], [0.8, 0.9])
    assert np.allclose(dots[1].get_offsets()[:, 0], [np.sqrt(0.8 * 0.9)])
    assert np.allclose(dots[3].get_offsets()[:, 0], [np.sqrt(1.6 * 1.8)])
    assert sorted(line.get_xdata()[0] for line in ax.get_lines()) == pytest.approx([2 / 3, 1, 1.5])
    assert ax.get_xscale() == "log"
    plt.close(fig)


def test_plot_strips_rejects_a_hospital_with_no_rows():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="No rows for z"):
        plot_strips(RATIOS, ["z"], ax)
    plt.close(fig)


def test_plot_middle_ratios_counts_every_hospital_and_marks_both_lines():
    fig, ax = plt.subplots()
    middle = pd.Series([0.5, 0.9, 1.0, 1.2, 2.0])
    plot_middle_ratios(middle, ax)
    assert sum(p.get_height() for p in ax.patches) == 5
    assert sorted(line.get_xdata()[0] for line in ax.get_lines()) == pytest.approx([2 / 3, 1.5])
    assert "1 at 0.67 or less" in ax.get_title() and "1 at 1.5 or more" in ax.get_title()
    plt.close(fig)


def test_plot_spread_shows_rows_and_hospital_averages_with_the_share():
    fig, (left, right) = plt.subplots(1, 2)
    log_ratio = pd.Series(np.log([0.8, 0.9, 1.6, 1.8]))
    hospital = pd.Series(["x", "x", "y", "y"])
    share = plot_spread(log_ratio, hospital, (left, right))
    average = log_ratio.groupby(hospital).transform("mean")
    assert share == pytest.approx(average.var(ddof=0) / log_ratio.var(ddof=0))
    assert sum(p.get_height() for p in left.patches) == 4
    assert sum(p.get_height() for p in right.patches) == 4
    assert f"{share:.1%}" in right.get_title()
    plt.close(fig)


def test_plot_shares_draws_one_labelled_bar_per_share():
    from hospital_analysis.visualisations import plot_shares

    fig, ax = plt.subplots()
    plot_shares(["all", "some"], [0.766, 0.699], ax)
    assert [p.get_width() for p in ax.patches] == pytest.approx([0.766, 0.699])
    assert [t.get_text() for t in ax.texts] == ["76.6%", "69.9%"]
    assert ax.get_xlim() == (0, 1)
    plt.close(fig)


# Charts for notebook 05: the peer level and small groups.


def test_plot_log_histogram_counts_every_value_marks_the_lines_and_labels_the_chart():
    from hospital_analysis.visualisations import plot_log_histogram

    fig, ax = plt.subplots()
    values = pd.Series([0.5, 0.9, 1.0, 1.1, 2.0])
    plot_log_histogram(values, ax, "Adjusted ratio", "Rows", "What to see")
    assert sum(p.get_height() for p in ax.patches) == 5
    assert sorted(line.get_xdata()[0] for line in ax.get_lines()) == pytest.approx([2 / 3, 1, 1.5])
    assert ax.get_xscale() == "log"
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_title()) == (
        "Adjusted ratio",
        "Rows",
        "What to see",
    )
    plt.close(fig)


def test_plot_log_histogram_takes_its_own_lines_and_ticks():
    from hospital_analysis.visualisations import plot_log_histogram

    fig, ax = plt.subplots()
    plot_log_histogram(
        pd.Series([0.95, 1.0, 1.2]), ax, "x", "y", "t", marks=(1,), ticks=(0.9, 1, 1.25)
    )
    assert [line.get_xdata()[0] for line in ax.get_lines()] == [1]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["0.9", "1", "1.25"]
    plt.close(fig)


def test_plot_peer_levels_shows_every_hospital_and_one_labelled_line_per_level():
    from hospital_analysis.visualisations import plot_peer_levels

    fig, ax = plt.subplots()
    pays = pd.Series([10_000.0, 20_000, 30_000, 90_000])
    plot_peer_levels(pays, {"Weighted average": 40_000, "Median": 25_000}, ax, "Title")
    assert sum(p.get_height() for p in ax.patches) == 4
    assert [line.get_xdata()[0] for line in ax.get_lines()] == [40_000, 25_000]
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend == ["Weighted average: $40,000", "Median: $25,000"]
    assert ax.get_ylabel() == "Hospitals" and ax.get_title() == "Title"
    assert ax.get_xscale() == "log"  # one very high payment must not squash the rest
    assert "log scale" in ax.get_xlabel()
    plt.close(fig)


def test_plot_bars_draws_one_labelled_bar_per_cell_grouped_by_row():
    from hospital_analysis.visualisations import plot_bars

    fig, ax = plt.subplots()
    table = pd.DataFrame({"High": [914, 932], "Low": [665, 548]}, index=["weighted", "mean"])
    plot_bars(table, ax, "Rows flagged", "Title")
    assert [p.get_height() for p in ax.patches] == [914, 932, 665, 548]
    assert [t.get_text() for t in ax.texts] == ["914", "932", "665", "548"]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["weighted", "mean"]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["High", "Low"]
    assert ax.get_ylabel() == "Rows flagged" and ax.get_title() == "Title"
    plt.close(fig)


def test_plot_bars_formats_values_and_skips_missing_ones():
    from hospital_analysis.visualisations import plot_bars

    fig, ax = plt.subplots()
    table = pd.DataFrame({"Share": [0.0123, np.nan]}, index=["a", "b"])
    plot_bars(table, ax, "Share", "t", fmt="{:.1%}", xlabel="Band")
    assert [t.get_text() for t in ax.texts] == ["1.2%"]
    assert ax.get_xlabel() == "Band"
    plt.close(fig)


def test_plot_crosstab_writes_each_count_in_its_cell():
    from hospital_analysis.visualisations import plot_crosstab

    fig, ax = plt.subplots()
    table = pd.DataFrame(
        [[10, 2], [3, 12_345]],
        index=pd.Index(["high", "normal"], name="Before"),
        columns=pd.Index(["high", "normal"], name="After"),
    )
    plot_crosstab(table, ax, "Title")
    assert [t.get_text() for t in ax.texts] == ["10", "2", "3", "12,345"]
    assert [t.get_text() for t in ax.get_yticklabels()] == ["high", "normal"]
    assert [t.get_text() for t in ax.get_xticklabels()] == ["high", "normal"]
    assert (ax.get_xlabel(), ax.get_ylabel(), ax.get_title()) == ("After", "Before", "Title")
    plt.close(fig)


def test_plot_ratio_vs_discharges_puts_each_row_on_log_axes_with_the_flag_lines():
    from hospital_analysis.visualisations import plot_ratio_vs_discharges

    fig, ax = plt.subplots()
    n, ratio = pd.Series([11, 50, 200]), pd.Series([1.6, 1.0, 0.9])
    plot_ratio_vs_discharges(n, ratio, ax, "Title")
    assert np.allclose(ax.collections[0].get_offsets(), np.c_[n, ratio])
    assert sorted(line.get_ydata()[0] for line in ax.get_lines()) == pytest.approx([2 / 3, 1, 1.5])
    assert ax.get_xscale() == "log" and ax.get_yscale() == "log"
    assert ax.get_title() == "Title"
    plt.close(fig)


def test_plot_log_histogram_can_count_on_a_log_scale_and_fits_the_data():
    from hospital_analysis.visualisations import plot_log_histogram

    fig, ax = plt.subplots()
    values = pd.Series([0.5, 0.9, 1.0, 1.1, 2.0])
    plot_log_histogram(values, ax, "x", "y", "t", log_y=True)
    assert ax.get_yscale() == "log"  # so a few rows in the tails still show
    assert ax.get_xlim() == pytest.approx((0.5, 2.0))
    plt.close(fig)


def test_plot_bars_shows_percentages_on_the_axis_and_keeps_the_legend_off_the_bars():
    from matplotlib.ticker import PercentFormatter

    from hospital_analysis.visualisations import plot_bars

    fig, ax = plt.subplots()
    plot_bars(pd.DataFrame({"Share": [0.5, 0.25]}, index=["a", "b"]), ax, "y", "t", fmt="{:.0%}")
    assert isinstance(ax.yaxis.get_major_formatter(), PercentFormatter)
    assert ax.get_legend().get_bbox_to_anchor().x0 > ax.bbox.x1 - 1  # outside, to the right
    plt.close(fig)


def test_plot_ratio_vs_discharges_labels_discharges_as_plain_numbers():
    from hospital_analysis.visualisations import plot_ratio_vs_discharges

    fig, ax = plt.subplots()
    plot_ratio_vs_discharges(pd.Series([11, 50, 300]), pd.Series([1.6, 1.0, 0.9]), ax, "t")
    assert [t.get_text() for t in ax.get_xticklabels()] == ["11", "20", "50", "100", "200"]
    plt.close(fig)


# Where things are drawn, not only what is drawn.


def test_plot_crosstab_puts_each_count_in_its_own_cell():
    from hospital_analysis.visualisations import plot_crosstab

    fig, ax = plt.subplots()
    table = pd.DataFrame(
        [[1, 2, 3], [4, 5, 6]],
        index=pd.Index(["r0", "r1"], name="Rows"),
        columns=pd.Index(["c0", "c1", "c2"], name="Columns"),
    )
    plot_crosstab(table, ax, "t")
    where = {t.get_text(): t.get_position() for t in ax.texts}
    for (r, c), v in np.ndenumerate(table.to_numpy()):
        assert where[f"{v:,}"] == pytest.approx((c, r))  # across = column, down = row
    plt.close(fig)


def test_plot_bars_puts_each_label_on_top_of_its_own_bar():
    from hospital_analysis.visualisations import plot_bars

    fig, ax = plt.subplots()
    table = pd.DataFrame({"A": [1, 20, 300], "B": [4000, 5, 60]}, index=["x", "y", "z"])
    plot_bars(table, ax, "y", "t")
    labels = {t.get_text(): t.get_position() for t in ax.texts}
    for bar in ax.patches:
        h = bar.get_height()
        x, y = labels[f"{h:,.0f}"]
        assert x == pytest.approx(bar.get_x() + bar.get_width() / 2) and y == pytest.approx(h)
    plt.close(fig)


def _line_styles(lines, at, axis="x"):
    for line in lines:
        value = (line.get_xdata() if axis == "x" else line.get_ydata())[0]
        if value == pytest.approx(at):
            return line.get_linestyle(), line.get_color()
    raise AssertionError(f"No line at {at}")


@pytest.mark.parametrize("which", ["histogram", "scatter"])
def test_flag_lines_look_different_from_the_line_at_one(which):
    from hospital_analysis.visualisations import plot_log_histogram, plot_ratio_vs_discharges

    fig, ax = plt.subplots()
    ratio = pd.Series([0.5, 1.0, 2.0])
    if which == "histogram":
        plot_log_histogram(ratio, ax, "x", "y", "t")
        axis = "x"
    else:
        plot_ratio_vs_discharges(pd.Series([11, 50, 300]), ratio, ax, "t")
        axis = "y"
    low, high, one = (_line_styles(ax.get_lines(), v, axis) for v in (2 / 3, 1.5, 1))
    assert low == high and low[0] == "--" and low[1] == "red"
    assert one != low and one[0] == ":"
    plt.close(fig)


def test_new_log_charts_label_ratios_above_four_and_only_ticks_in_range():
    from hospital_analysis.visualisations import plot_log_histogram, plot_ratio_vs_discharges

    fig, (left, right) = plt.subplots(1, 2)
    ratio = pd.Series([0.9, 1.0, 20.0])
    plot_log_histogram(ratio, left, "x", "y", "t")
    assert [t.get_text() for t in left.get_xticklabels()] == ["1", "1.5", "2", "4", "8", "16"]
    plot_ratio_vs_discharges(pd.Series([11, 50, 300]), ratio, right, "t")
    assert {"8", "16"} <= {t.get_text() for t in right.get_yticklabels()}
    plt.close(fig)


def test_plot_peer_levels_can_show_payments_relative_to_a_level_with_no_dollars():
    from hospital_analysis.visualisations import plot_peer_levels

    fig, ax = plt.subplots()
    pays = pd.Series([10_000.0, 20_000, 25_000, 750_000])
    plot_peer_levels(
        pays, {"Weighted average": 40_000, "Median": 25_000}, ax, "Title", relative_to=25_000
    )
    assert sum(p.get_height() for p in ax.patches) == 4
    assert [line.get_xdata()[0] for line in ax.get_lines()] == pytest.approx([1.6, 1.0])
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend == ["Weighted average: 1.60 times the median", "Median: 1.00 times the median"]
    assert "÷ median" in ax.get_xlabel()
    fig.canvas.draw()
    shown = " ".join(t.get_text() for t in ax.get_xticklabels()) + ax.get_xlabel()
    assert "$" not in shown and ax.patches[-1].get_x() < 30 < ax.patches[-1].get_x() * 2
    plt.close(fig)


# Method (iv): how far each row is from its type of stay's median, in scaled MADs.


def test_plot_robust_distances_counts_every_row_and_draws_a_pair_of_lines_per_cut_off():
    from hospital_analysis.visualisations import plot_robust_distances

    fig, ax = plt.subplots()
    z = pd.Series([-5.0, -1, 0, 0.5, 1, 2.7, 3.5, 9, np.nan])  # NaN: a type of stay with MAD 0
    plot_robust_distances(z, ax, "t")
    assert sum(p.get_height() for p in ax.patches) == 8  # the NaN isn't drawn
    styles = {}
    for line in ax.get_lines():
        x = line.get_xdata()[0]
        styles.setdefault(abs(x), set()).add((line.get_linestyle(), line.get_color()))
    assert set(styles) == {0, 2.5, 3, 4}  # the median and each cut-off, on both sides
    assert all(len(s) == 1 for s in styles.values())  # both sides of a cut-off look the same
    assert len({next(iter(s)) for s in styles.values()}) == 4  # each cut-off looks different
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend == [
        "Median (0)",
        "k = 2.5: 4 rows beyond",
        "k = 3: 3 rows beyond",
        "k = 4: 2 rows beyond",
    ]
    assert "scaled MAD" in ax.get_xlabel() and ax.get_title() == "t"
    plt.close(fig)


def test_plot_robust_distances_takes_other_cut_offs_and_a_log_count_axis():
    from hospital_analysis.visualisations import plot_robust_distances

    fig, ax = plt.subplots()
    plot_robust_distances(pd.Series([-2.0, 0, 1, 6]), ax, "t", ks=(5,), log_y=True)
    assert sorted(abs(line.get_xdata()[0]) for line in ax.get_lines()) == [0, 5, 5]
    assert ax.get_yscale() == "log"
    assert [t.get_text() for t in ax.get_legend().get_texts()][1] == "k = 5: 1 row beyond"
    plt.close(fig)


def test_plot_funnel_keeps_the_step_names_when_the_panels_share_an_axis():
    table = count_stages({"All": ROWS, "Without h3": ROWS[ROWS["ccn"] != "h3"]})
    fig, axes = plt.subplots(1, 3, sharey=True)
    plot_funnel(table, axes)
    fig.canvas.draw()
    assert [t.get_text() for t in axes[0].get_yticklabels()] == ["All", "Without h3"]
    plt.close(fig)


# Panels lined up under the grid: payments and discharges per type of stay, discharges per hospital.
PAID = pd.DataFrame(
    {
        "ccn": ["h1", "h2", "h3", "h4", "h5", "h1", "h2"],
        "drg": ["a", "a", "a", "a", "a", "b", "b"],
        "n": [11, 12, 13, 14, 50, 20, 30],
        "pay": [1000.0, 2000, 3000, 4000, 5000, 8000, 9000],
    }
)


def test_stay_summary_gives_payment_spread_and_discharges_in_the_order_asked():
    s = stay_summary(PAID, order=["b", "a"])
    assert list(s.index) == ["b", "a"]
    a = s.loc["a"]
    # each hospital counts once: the spread is across the five hospitals' averages
    assert (a["p10"], a["p25"], a["median"], a["p75"], a["p90"]) == pytest.approx(
        (1400, 2000, 3000, 4000, 4600)
    )
    assert a["discharges"] == 100 and a["hospitals"] == 5
    assert s.loc["b", "discharges"] == 50 and s.loc["b", "median"] == pytest.approx(8500)


def test_stay_summary_rejects_a_type_of_stay_with_no_rows():
    with pytest.raises(ValueError, match="No rows for z"):
        stay_summary(PAID, order=["a", "z"])


def test_plot_payment_bands_draws_a_band_whiskers_and_middle_per_type_of_stay():
    s = stay_summary(PAID, order=["b", "a"])
    fig, ax = plt.subplots()
    plot_payment_bands(s, ax)
    bands = ax.patches
    assert [p.get_y() for p in bands] == pytest.approx(s["p25"].tolist())
    assert [p.get_y() + p.get_height() for p in bands] == pytest.approx(s["p75"].tolist())
    whiskers = ax.collections[0].get_segments()
    assert [w[0][1] for w in whiskers] == pytest.approx(s["p10"].tolist())
    assert [w[1][1] for w in whiskers] == pytest.approx(s["p90"].tolist())
    middles = ax.collections[1].get_offsets()
    assert np.allclose(middles[:, 0], [0, 1]) and np.allclose(middles[:, 1], s["median"])
    assert ax.get_yscale() == "log"
    assert "$" in ax.get_yticklabels()[0].get_text()
    assert ax.get_ylabel().startswith("Hospital's average total payment per stay")
    assert ax.get_legend() is not None  # band, whiskers and middle are named
    plt.close(fig)


def test_stay_summary_can_summarise_another_payment_column():
    rows = PAID.assign(medicare=PAID["pay"] / 2)
    s = stay_summary(rows, order=["a", "b"], column="medicare")
    assert s.loc["a", "median"] == pytest.approx(1500)
    assert s.loc["b", "median"] == pytest.approx(4250)
    assert s.loc["a", "discharges"] == 100  # stays are counted the same way


def test_plot_payment_bands_takes_a_y_axis_label():
    s = stay_summary(PAID, order=["b", "a"])
    fig, ax = plt.subplots()
    plot_payment_bands(s, ax, ylabel="Medicare payment per stay")
    assert ax.get_ylabel() == "Medicare payment per stay"
    plt.close(fig)


def test_plot_totals_draws_one_bar_per_position_and_greys_after_the_kept_ones():
    fig, ax = plt.subplots()
    plot_totals(pd.Series([100, 50, 20]), ax, "Medicare stays", kept=2)
    assert [p.get_height() for p in ax.patches] == [100, 50, 20]
    assert [p.get_x() + p.get_width() / 2 for p in ax.patches] == pytest.approx([0, 1, 2])
    colours = [p.get_facecolor() for p in ax.patches]
    assert colours[0] == colours[1] != colours[2]
    assert ax.get_yscale() == "log" and ax.get_ylabel().startswith("Medicare stays")
    assert ax.get_xlim() == pytest.approx((-0.5, 2.5))
    plt.close(fig)


def test_plot_totals_without_a_cut_off_colours_every_bar_the_same():
    fig, ax = plt.subplots()
    plot_totals(pd.Series([3, 2]), ax, "Stays")
    assert len({p.get_facecolor() for p in ax.patches}) == 1
    plt.close(fig)


def test_plot_robust_distances_draws_each_cut_off_once_on_each_side():
    from hospital_analysis.visualisations import plot_robust_distances

    fig, ax = plt.subplots()
    plot_robust_distances(pd.Series([-5.0, -1, 0, 1, 9]), ax, "t")
    assert sorted(line.get_xdata()[0] for line in ax.get_lines()) == [-4, -3, -2.5, 0, 2.5, 3, 4]
    plt.close(fig)
