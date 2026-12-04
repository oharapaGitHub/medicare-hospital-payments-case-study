"""Tests for hospital_analysis.charts_share: the notebook 03 charts."""

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd
import pytest

from hospital_analysis import charts_share as cs

TOY = pd.DataFrame(
    {"hospital": ["A", "A", "A", "B", "B", "B"], "x": [-0.3, -0.2, -0.1, 0.1, 0.2, 0.3]}
)


def _texts(ax):
    return [t.get_text() for t in ax.texts]


def test_plot_toy_draws_each_row_its_hospital_mean_and_both_distances():
    fig, ax = plt.subplots()
    cs.plot_toy(TOY, ax)
    dots = ax.collections[0].get_offsets()
    assert len(dots) == 6
    assert list(dots[:, 1]) == pytest.approx(TOY["x"].tolist())
    labels = [line.get_label() for line in ax.lines]
    assert any("overall average" in label for label in labels)
    assert sum("Hospital" in t and "average" in t for t in _texts(ax)) == 2
    # One between and one within segment per row, each in its own colour.
    colours = {tuple(lc.get_color()[0][:3]) for lc in ax.collections[1:]}
    assert len(ax.collections) == 3 and len(colours) == 2
    assert [t.get_text() for t in ax.get_xticklabels()] == ["A1", "A2", "A3", "B1", "B2", "B3"]
    plt.close(fig)


def test_plot_toy_rejects_rows_out_of_hospital_order():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="sorted"):
        cs.plot_toy(TOY.iloc[[0, 3, 1, 4, 2, 5]], ax)
    plt.close(fig)


def test_plot_budget_draws_each_bar_and_labels_every_segment():
    bars = {
        "Where the spread sits": [
            ("Between hospitals", 0.766, "between", True),
            ("Within hospitals", 0.234, "within", True),
        ],
        "What the rules explain": [
            ("Explained, between", 0.678, "between", True),
            ("Not explained, between", 0.088, "between", False),
            ("Explained, within", 0.019, "within", True),
            ("Not explained, within", 0.215, "within", False),
        ],
    }
    fig, ax = plt.subplots()
    cs.plot_budget(bars, ax)
    assert len(ax.patches) == 6
    texts = " ".join(_texts(ax))
    for label in ("76.6%", "23.4%", "67.8%", "8.8%", "1.9%", "21.5%"):
        assert label in texts
    assert [t.get_text() for t in ax.get_yticklabels()] == list(bars)
    # Not-explained parts are hatched, so colour is never the only clue.
    assert sum(bool(p.get_hatch()) for p in ax.patches) == 2
    plt.close(fig)


def test_plot_budget_needs_each_bar_to_add_up_to_one():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="add up"):
        cs.plot_budget({"x": [("a", 0.5, "between", True)]}, ax)
    with pytest.raises(ValueError, match="between or within"):
        cs.plot_budget({"x": [("a", 1.0, "other", True)]}, ax)
    plt.close(fig)


def test_plot_sensitivity_draws_one_labelled_dot_per_check_and_the_reference():
    table = pd.DataFrame(
        {
            "share": [0.766, 0.699, 0.832],
            "group": ["Headline", "Which rows", "How rows count"],
        },
        index=["All rows", "Without 97", "Weighted"],
    )
    fig, ax = plt.subplots()
    cs.plot_sensitivity(table, ax, reference=0.766, interval=(0.749, 0.783))
    dots = ax.collections[-1].get_offsets()
    assert list(dots[:, 0]) == pytest.approx([0.766, 0.699, 0.832])
    texts = " ".join(_texts(ax))
    for label in ("76.6%", "69.9%", "83.2%", "Headline", "Which rows", "How rows count"):
        assert label in texts
    assert [t.get_text() for t in ax.get_yticklabels()] == list(table.index)
    assert len(ax.patches) == 1  # the interval band
    plt.close(fig)


def test_plot_sensitivity_without_an_interval_or_groups():
    table = pd.DataFrame({"share": [0.5]}, index=["Only"])
    fig, ax = plt.subplots()
    cs.plot_sensitivity(table, ax, reference=0.5)
    assert len(ax.patches) == 0
    plt.close(fig)


def test_plot_sensitivity_labels_the_headline_line_and_the_band():
    table = pd.DataFrame({"share": [0.766, 0.699]}, index=["All rows", "Without 97"])
    fig, ax = plt.subplots()
    cs.plot_sensitivity(
        table,
        ax,
        reference=0.766,
        interval=(0.749, 0.783),
        reference_label="Headline",
        interval_label="95% interval, resampling hospitals",
    )
    texts = _texts(ax)
    assert "Headline 76.6%" in texts
    assert any("95% interval, resampling hospitals" in t for t in texts)
    plt.close(fig)


def test_plot_toy_writes_negative_averages_with_a_true_minus_sign():
    fig, ax = plt.subplots()
    cs.plot_toy(TOY, ax)
    texts = " ".join(_texts(ax))
    assert "−0.20" in texts and "-0.20" not in texts
    plt.close(fig)


def test_between_colour_carries_white_text_at_4_5_to_1():
    def luminance(hex_colour):
        c = [int(hex_colour[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        c = [v / 12.92 if v <= 0.03928 else ((v + 0.055) / 1.055) ** 2.4 for v in c]
        return 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]

    for colour in (cs.BETWEEN, cs.WITHIN):
        assert 1.05 / (luminance(colour) + 0.05) >= 4.5


STRIPS = pd.DataFrame(
    {
        "ccn": ["H1"] * 3 + ["H2"] * 3,
        "ratio": [0.5, 0.6, 0.7, 1.2, 1.5, 9.0],
    }
)


def test_plot_hospital_strips_draws_one_line_per_hospital_and_labels_the_lines():
    fig, ax = plt.subplots()
    cs.plot_hospital_strips(STRIPS, ["H1", "H2"], ax, cap=4)
    texts = " ".join(_texts(ax))
    for label in ("0.67", "1.5", "paid like peers"):
        assert label in texts
    assert ax.get_ylabel()
    # The row at 9 is drawn at the cap, with a note giving its value.
    assert ax.get_xlim()[1] <= 4.5
    assert "9.0" in texts
    dots = ax.collections[0].get_offsets()
    assert dots[:, 0].max() <= 4
    plt.close(fig)


def test_plot_hospital_strips_needs_rows_for_each_hospital():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="No rows"):
        cs.plot_hospital_strips(STRIPS, ["H1", "H3"], ax)
    plt.close(fig)


def test_plot_hospital_strips_without_anything_off_the_scale():
    fig, ax = plt.subplots()
    cs.plot_hospital_strips(STRIPS.iloc[:5], ["H1", "H2"], ax, cap=4)
    assert not any("off the scale" in t for t in _texts(ax))
    plt.close(fig)
