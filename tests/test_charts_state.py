"""Tests for the charts used in notebook 09 (payments by state)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import PathCollection

from hospital_analysis import charts_state as cs


@pytest.fixture(autouse=True)
def close_figures():
    yield
    plt.close("all")


def texts(ax):
    return [t.get_text() for t in ax.texts]


# ---------------------------------------------------------------- labels


def test_state_label_gives_the_full_name_and_optional_count():
    assert cs.state_label("WY") == "Wyoming"
    assert cs.state_label("DC", 6) == "District of Columbia (6)"
    assert cs.state_label("ZZ") == "ZZ"  # unknown codes are shown as they are


def test_every_state_and_dc_has_a_name():
    assert len(cs.STATE_NAMES) == 51
    assert cs.STATE_NAMES["MD"] == "Maryland"


def test_headline_sets_a_finding_title_and_a_plain_subtitle():
    fig, _ = plt.subplots()
    cs.headline(fig, "The finding in words", "What is plotted, with units")
    found = [t.get_text() for t in fig.texts]
    assert "The finding in words" in found
    assert "What is plotted, with units" in found


def test_headline_without_subtitle():
    fig, _ = plt.subplots()
    cs.headline(fig, "Only a title")
    assert [t.get_text() for t in fig.texts] == ["Only a title"]


# ---------------------------------------------------------------- step 1: counts


def counts_fixture():
    return pd.DataFrame(
        {
            "hospitals in file": [20, 8, 5, 3],
            "rows in file": [900, 300, 200, 50],
            "hospitals analysed": [18, 7, 0, 0],
            "rows analysed": [850, 280, 0, 0],
            "status": ["analysed", "analysed", "left out: sets its own rates", "no hospital"],
        },
        index=["CA", "WY", "MD", "ZZ"],
    )


def test_plot_state_counts_draws_a_bar_per_state_and_marks_maryland():
    _, ax = plt.subplots()
    cs.plot_state_counts(counts_fixture(), ax, small=10)
    assert len(ax.patches) == 3  # the state with no file hospitals analysed and not MD is skipped
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels[0] == "California (18)"  # largest at the top
    assert "Maryland (left out)" in labels
    assert any("left out" in t for t in texts(ax))
    assert "fewer than 10" in ax.get_legend().get_texts()[1].get_text()
    assert ax.get_xlabel() == "Hospitals analysed"


# ---------------------------------------------------------------- dot plots with chance ranges


def table_fixture():
    return pd.DataFrame(
        {
            "hospitals": [40, 6, 20],
            "value": [np.log(0.9), np.log(1.0), np.log(1.5)],
            "low": [np.log(0.95)] * 3,
            "middle": [0.0] * 3,
            "high": [np.log(1.05)] * 3,
            "where": ["below", "within", "above"],
        },
        index=["TX", "VT", "WY"],
    )


def test_plot_state_dots_on_a_ratio_scale_labels_and_colours_each_side():
    _, ax = plt.subplots()
    cs.plot_state_dots(table_fixture(), ax, xlabel="Ratio", label_states=["WY"])
    dots = [c for c in ax.collections if isinstance(c, PathCollection)]
    assert sum(len(c.get_offsets()) for c in dots) == 3
    assert ax.get_xscale() == "log"
    assert [t.get_text() for t in ax.get_yticklabels()] == [
        "Texas (40)",
        "Vermont (6)",
        "Wyoming (20)",
    ]
    assert any(t.startswith("1.50") for t in texts(ax))  # the labelled state's ratio
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any("chance" in t for t in legend)
    assert any("Above" in t for t in legend) and any("Below" in t for t in legend)
    x = np.concatenate([c.get_offsets()[:, 0] for c in dots])
    assert sorted(x) == pytest.approx([0.9, 1.0, 1.5])


def test_plot_state_dots_on_a_plain_scale_for_rates():
    t = table_fixture().assign(
        value=[0.002, 0.01, 0.03], low=[0.005] * 3, middle=[0.01] * 3, high=[0.02] * 3
    )
    _, ax = plt.subplots()
    cs.plot_state_dots(t, ax, ratio=False, per=1000, xlabel="Per 1,000 rows", label_states=["WY"])
    assert ax.get_xscale() == "linear"
    assert any(t_.startswith("30") for t_ in texts(ax))
    dots = [c for c in ax.collections if isinstance(c, PathCollection)]
    x = np.concatenate([c.get_offsets()[:, 0] for c in dots])
    assert sorted(x) == pytest.approx([2, 10, 30])


# ---------------------------------------------------------------- step 3: overlap


def test_plot_between_shares_draws_a_bar_per_measure_with_its_percentage():
    shares = pd.Series({"Wage index": 0.93, "Teaching add-on (IME)": 0.13})
    _, ax = plt.subplots()
    cs.plot_between_shares(shares, ax, highlight=["Wage index"])
    assert len(ax.patches) == 2
    assert "93%" in texts(ax) and "13%" in texts(ax)
    assert ax.get_xlim()[1] >= 1


def test_plot_dumbbell_joins_each_states_before_and_after():
    before = pd.Series({"WY": np.log(1.2), "CA": np.log(1.2), "AR": np.log(0.75)})
    after = pd.Series({"WY": np.log(1.5), "CA": np.log(1.01), "AR": np.log(0.9)})
    hospitals = pd.Series({"WY": 7, "CA": 215, "AR": 30})
    _, ax = plt.subplots()
    cs.plot_dumbbell(before, after, hospitals, ax)
    assert len(ax.lines) >= 3  # one joining line per state, plus the reference line
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels[-1] == "Wyoming (7)"  # sorted by the level after CMS, highest at the top
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert len(legend) == 3  # before, after, and the darker line for states moving away from 1
    assert ax.get_xscale() == "log"


# ---------------------------------------------------------------- step 4: models


def test_plot_model_fit_draws_in_and_out_of_sample_bars_for_both_measures():
    models = pd.DataFrame(
        {
            "r2": [0.69, 0.74],
            "cv_r2": [0.68, 0.72],
            "row_share": [0.59, 0.63],
            "cv_row_share": [0.59, 0.62],
        },
        index=["CMS factors", "CMS factors + state"],
    )
    _, (a, b) = plt.subplots(1, 2)
    cs.plot_model_fit(models, (a, b))
    assert len(a.patches) == 4 and len(b.patches) == 4
    assert "72.0%" in texts(a) and "62.0%" in texts(b)
    top = a.get_yticklabels()[int(np.argmax(a.get_yticks()))].get_text()
    assert top == "CMS factors"  # first model at the top
    legend = [t.get_text() for t in a.get_legend().get_texts()]  # one legend, under the left
    assert any("Out of sample" in t for t in legend)
    assert b.get_legend() is None


def test_panel_puts_a_bold_title_on_the_left_of_an_axes():
    _, ax = plt.subplots()
    cs.panel(ax, "Total payment")
    assert ax.get_title(loc="left") == "Total payment"


def test_plot_state_dots_can_follow_a_given_order():
    _, ax = plt.subplots()
    cs.plot_state_dots(table_fixture(), ax, order=["WY", "TX", "VT"])
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels == ["Wyoming (20)", "Texas (40)", "Vermont (6)"]


def test_plot_dumbbell_can_follow_a_given_order():
    before = pd.Series({"WY": 0.1, "CA": 0.0})
    after = pd.Series({"WY": 0.2, "CA": 0.0})
    _, ax = plt.subplots()
    cs.plot_dumbbell(before, after, pd.Series({"WY": 7, "CA": 215}), ax, order=["WY", "CA"])
    assert [t.get_text() for t in ax.get_yticklabels()] == ["Wyoming (7)", "California (215)"]


def test_plot_state_dots_can_clip_a_far_value_and_still_print_it():
    t = table_fixture().assign(
        value=[0.002, 0.01, 0.09], low=[0.005] * 3, middle=[0.01] * 3, high=[0.02] * 3
    )
    _, ax = plt.subplots()
    cs.plot_state_dots(t, ax, ratio=False, per=1000, label_states=["WY"], clip=40)
    assert 40 < ax.get_xlim()[1] <= 60  # room for the value beside the edge marker
    assert "90.0 (off the scale)" in texts(ax)
    assert "//" in texts(ax)  # a break mark on the axis at the clip
    edge = [c for c in ax.collections if isinstance(c, PathCollection) and len(c.get_offsets())]
    assert any(c.get_offsets()[0, 0] == pytest.approx(40) for c in edge)
    dots = [c for c in ax.collections if isinstance(c, PathCollection)]
    x = np.concatenate([c.get_offsets()[:, 0] for c in dots])
    assert max(x) == pytest.approx(40)


def test_plot_state_dots_puts_the_legend_below_the_plot():
    _, ax = plt.subplots()
    cs.plot_state_dots(table_fixture(), ax)
    assert ax.get_legend()._loc == 2  # "upper left", anchored under the axes


def test_second_panels_can_leave_the_legend_out():
    _, (a, b) = plt.subplots(1, 2)
    cs.plot_state_dots(table_fixture(), a)
    cs.plot_state_dots(table_fixture(), b, legend=False)
    assert a.get_legend() is not None and b.get_legend() is None
    before = pd.Series({"WY": 0.1, "CA": 0.0})
    cs.plot_dumbbell(before, before, pd.Series({"WY": 7, "CA": 215}), b, legend=False)
    assert b.get_legend() is None


# ---------------------------------------------------------------- after the UX and HCI reviews


def test_plot_state_counts_marks_the_small_state_cut_off():
    _, ax = plt.subplots()
    cs.plot_state_counts(counts_fixture(), ax, small=10)
    assert "10 hospitals" in texts(ax)
    assert any(line.get_xdata()[0] == 10 for line in ax.lines)


def test_shared_xlim_gives_two_panels_one_scale():
    lo, hi = cs.shared_xlim([np.log([0.8, 1.5]), np.log([0.9, 1.7])])
    assert lo == pytest.approx(0.8 / 1.06) and hi == pytest.approx(1.7 * 1.12)
    lo, hi = cs.shared_xlim([np.array([0.002, 0.03]), np.array([0.09])], ratio=False, per=1000)
    assert lo < 0 and hi > 90  # starts a little below 0, so dots at 0 aren't cut off
    lo, hi = cs.shared_xlim([np.array([0.0, 0.09])], ratio=False, per=1000, clip=40)
    assert lo < 0 and 40 < hi <= 60


def test_plot_state_dots_uses_given_limits_and_labels_its_reference_line():
    _, ax = plt.subplots()
    cs.plot_state_dots(table_fixture(), ax, xlim=(0.7, 1.8), ref_label="typical random set")
    assert ax.get_xlim() == pytest.approx((0.7, 1.8))
    assert "typical random set: 1.00" in texts(ax)
    t = table_fixture().assign(value=[0.002, 0.01, 0.03], low=0.005, middle=0.01, high=0.02)
    _, ax2 = plt.subplots()
    cs.plot_state_dots(t, ax2, ratio=False, per=1000, ref_label="national rate", ref_value=0.0103)
    assert "national rate: 10.3" in texts(ax2)
    assert ax2.get_xlim()[0] < 0


def test_plot_state_dots_rings_states_outside_the_strict_range_and_marks_cut_offs():
    _, ax = plt.subplots()
    cs.plot_state_dots(table_fixture(), ax, strict=["WY"], cutoffs=(0.8, 1.25))
    rings = [
        c
        for c in ax.collections
        if isinstance(c, PathCollection) and len(c.get_offsets()) and c.get_facecolors().size == 0
    ]
    assert len(rings) == 1 and rings[0].get_offsets()[0, 0] == pytest.approx(1.5)
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any("99.8" in t for t in legend)
    assert any("state check" in t for t in legend)
    assert {0.8, 1.25} <= {round(line.get_xdata()[0], 2) for line in ax.lines}


def test_every_value_label_has_a_white_background():
    _, ax = plt.subplots()
    cs.plot_state_dots(table_fixture(), ax, label_states=["WY", "TX"], ref_label="typical")
    labels = [t for t in ax.texts if t.get_text()[:1].isdigit() or ":" in t.get_text()]
    assert labels and all(t.get_bbox_patch() is not None for t in labels)


def test_plot_between_shares_groups_bars_and_keeps_99_9_per_cent():
    shares = pd.Series({"Wage index": 0.93, "Cost of living": 0.999, "Payment level": 0.35})
    groups = {
        "CMS policy factors": ["Wage index", "Cost of living"],
        "Payment levels": ["Payment level"],
    }
    _, ax = plt.subplots()
    cs.plot_between_shares(shares, ax, highlight=["Wage index"], groups=groups)
    assert "99.9%" in texts(ax) and "93%" in texts(ax)
    assert "CMS policy factors" in texts(ax) and "Payment levels" in texts(ax)
    colours = {p.get_y(): p.get_facecolor() for p in ax.patches}
    lowest = colours[min(colours)]
    assert matplotlib.colors.to_hex(lowest) == cs.GREY  # payment levels drawn in neutral grey


def test_plot_dumbbell_uses_dark_grey_after_dots_labels_states_and_shares_limits():
    before = pd.Series({"WY": np.log(1.2), "CA": np.log(1.2), "AR": np.log(0.75)})
    after = pd.Series({"WY": np.log(1.5), "CA": np.log(1.01), "AR": np.log(0.9)})
    hospitals = pd.Series({"WY": 7, "CA": 215, "AR": 30})
    _, ax = plt.subplots()
    cs.plot_dumbbell(before, after, hospitals, ax, label_states=["WY"], xlim=(0.6, 2.0))
    assert ax.get_xlim() == pytest.approx((0.6, 2.0))
    assert "1.20 → 1.50" in texts(ax)
    filled = [c for c in ax.collections if c.get_facecolors().size]
    assert matplotlib.colors.to_hex(filled[0].get_facecolors()[0]) == cs.INK
    assert "typical" in ax.get_xlabel()
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any("further from 1" in t for t in legend)


def test_plot_model_fit_titles_ceiling_gain_and_optional_legend():
    models = pd.DataFrame(
        {"r2": [0.69, 0.74], "cv_r2": [0.68, 0.72], "row_share": [0.59, 0.63],
         "cv_row_share": [0.59, 0.62]},
        index=["CMS factors", "CMS factors + state"],
    )  # fmt: skip
    _, (a, b) = plt.subplots(1, 2)
    cs.plot_model_fit(
        models,
        (a, b),
        legend=False,
        titles=("Total payment: hospitals", "Total payment: rows"),
        ceiling=0.766,
        compare=("CMS factors", "CMS factors + state"),
    )
    assert a.get_legend() is None
    assert a.get_title(loc="left") == "Total payment: hospitals"
    assert b.get_title(loc="left") == "Total payment: rows"
    assert any("76.6%" in t for t in texts(b))
    assert any("+4.0 points" in t for t in texts(a)) and any("+3.0 points" in t for t in texts(b))


def test_a_clipped_axis_shows_no_ticks_beyond_the_clip():
    t = table_fixture().assign(value=[0.002, 0.01, 0.09], low=0.005, middle=0.01, high=0.02)
    _, ax = plt.subplots()
    cs.plot_state_dots(t, ax, ratio=False, per=1000, clip=40)
    assert max(ax.get_xticks()) <= 40
    brk = next(x for x in ax.texts if x.get_text() == "//")
    assert brk.get_position()[0] > 40  # just past the last tick, not on top of its label


def test_dumbbell_axis_label_is_short_enough_for_side_by_side_panels():
    _, ax = plt.subplots()
    cs.plot_dumbbell(pd.Series({"WY": 0.1}), pd.Series({"WY": 0.2}), pd.Series({"WY": 7}), ax)
    assert len(ax.get_xlabel()) <= 60


def test_model_fit_panels_keep_their_rows_level_with_each_other():
    models = pd.DataFrame(
        {"r2": [0.69], "cv_r2": [0.68], "row_share": [0.59], "cv_row_share": [0.59]},
        index=["CMS factors"],
    )
    _, (a, b) = plt.subplots(1, 2)
    cs.plot_model_fit(models, (a, b), ceiling=0.766)
    assert a.get_ylim() == pytest.approx(b.get_ylim())


def test_labels_on_ringed_states_sit_clear_of_the_ring():
    _, ax = plt.subplots()
    cs.plot_state_dots(table_fixture(), ax, label_states=["WY", "TX"], strict=["WY"])
    ann = {a.get_text(): a for a in ax.texts if hasattr(a, "xyann")}
    assert ann["1.50"].xyann[0] >= 14  # ringed: pushed past the ring
    assert ann["0.90"].xyann[0] < 14  # not ringed: the usual offset


def test_model_fit_gain_label_on_the_row_panel_sits_right_of_the_ceiling_line():
    models = pd.DataFrame(
        {"r2": [0.69, 0.74], "cv_r2": [0.68, 0.72], "row_share": [0.59, 0.63],
         "cv_row_share": [0.612, 0.635]},
        index=["CMS factors", "CMS factors + state"],
    )  # fmt: skip
    _, (a, b) = plt.subplots(1, 2)
    cs.plot_model_fit(models, (a, b), ceiling=0.811, compare=("CMS factors", "CMS factors + state"))
    gain = next(t for t in b.texts if "points" in t.get_text())
    assert gain.xy[0] >= 0.811
