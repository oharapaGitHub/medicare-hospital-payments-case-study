"""Tests for the notebook 11 charts (uncompensated care). Made-up data only."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.colors import to_rgb

from hospital_analysis import charts_ucp as cu
from hospital_analysis import ucp_check as uc


@pytest.fixture
def ax():
    fig, ax = plt.subplots()
    yield ax
    plt.close(fig)


def texts(ax):
    return " | ".join(t.get_text() for t in ax.texts)


def contrast_with_white(colour):
    """WCAG [Web Content Accessibility Guidelines] contrast ratio of a colour against white."""

    def channel(c):
        return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4

    r, g, b = (channel(c) for c in to_rgb(colour))
    return 1.05 / (0.2126 * r + 0.7152 * g + 0.0722 * b + 0.05)


def test_every_meaningful_colour_has_at_least_3_to_1_contrast_on_white():
    for colour in [*cu.PAYMENT_COLOURS.values(), cu.DROPPED, cu.NEW, cu.INK, cu.GREY]:
        assert contrast_with_white(colour) >= 3


def test_the_two_payments_differ_in_more_than_colour():
    assert set(cu.PAYMENT_COLOURS) == set(cu.PAYMENT_MARKERS) == set(cu.PAYMENT_NAMES)
    assert len(set(cu.PAYMENT_MARKERS.values())) == 2


# ---------------------------------------------------------------- the slope chart


def _slopes():
    variants = ["Main", "With controls"]
    rows = []
    for p, base in (("pay", 1.0), ("medicare", 0.95)):
        for i, v in enumerate(variants):
            s = base - 0.05 * i
            rows.append({"payment": p, "variant": v, "slope": s, "lo": s - 0.1, "hi": s + 0.1})
    return pd.DataFrame(rows)


def test_plot_slopes_draws_one_line_per_variant_and_payment_with_reference_lines(ax):
    cu.plot_slopes(_slopes(), {"pay": (0.0, 0.02), "medicare": (0.0, 0.02)}, ax)
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels == ["Main", "With controls"]
    # Two markers per variant (one per payment), on top of the interval lines.
    assert len(ax.collections) >= 1
    words = texts(ax)
    assert "1 = UCP fully inside" in words and "0 = not inside" in words
    assert "Placebo" in words
    assert "standard deviations" in words and " sd" not in words  # no unexpanded abbreviation
    assert ax.get_yticklabels()[0].get_fontweight() == "bold"  # the main test stands out
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend[:2] == [cu.PAYMENT_NAMES["pay"], cu.PAYMENT_NAMES["medicare"]]
    lo, hi = ax.get_xlim()
    assert lo < 0 and hi > 1


def test_plot_slopes_without_a_placebo_draws_no_band(ax):
    cu.plot_slopes(_slopes(), {}, ax)
    assert "Placebo" not in texts(ax)


def test_plot_slopes_refuses_an_unknown_payment(ax):
    bad = _slopes().assign(payment="other")
    with pytest.raises(ValueError, match="payment"):
        cu.plot_slopes(bad, {}, ax)


# ---------------------------------------------------------------- the intercept chart


def test_plot_intercepts_shows_dots_band_means_and_a_one_for_one_line(ax):
    rng = np.random.default_rng(1)
    u = np.concatenate([np.zeros(30), rng.uniform(1, 9_000, 200), [20_000.0, 30_000.0]])
    each = pd.DataFrame({"u": u, "after_a": u - 500 + rng.normal(0, 300, len(u))})
    bands = pd.DataFrame(
        {"hospitals": [30, 202], "mean_ucp": [0.0, 4_000.0], "mean_intercept": [-500.0, 3_500.0]},
        index=pd.Index(["None", "Some"], name="UCP per claim"),
    )
    cu.plot_intercepts(each, bands, ax, "Total payment", xmax=10_000)
    words = texts(ax)
    assert "2 hospitals above $10,000 are off the chart" in words
    assert ax.get_xlim()[1] == pytest.approx(10_000)
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any("one dollar per UCP dollar" in t for t in legend)
    assert any("Average for a band" in t for t in legend)
    assert ax.get_xlabel().startswith("UCP per claim")
    # The one-for-one line is neutral ink, not the total-payment blue.
    dashed = [ln for ln in ax.get_lines() if ln.get_linestyle() == "--"]
    assert len(dashed) == 1 and to_rgb(dashed[0].get_color()) == to_rgb(cu.INK_2)
    # The "One hospital" legend swatch is visible (grey), though the dots stay light.
    swatch = ax.get_legend().legend_handles[0]
    assert to_rgb(swatch.get_color()) == to_rgb(cu.GREY)


def test_plot_intercepts_counts_hospitals_beyond_the_vertical_scale_and_takes_given_limits(ax):
    each = pd.DataFrame(
        {"u": [0.0, 100.0, 200.0, 300.0, 20_000.0], "after_a": [0.0, 50.0, 9e5, -9e5, 0.0]}
    )
    bands = pd.DataFrame({"mean_ucp": [0.0, 150.0], "mean_intercept": [0.0, 100.0]})
    cu.plot_intercepts(each, bands, ax, "Total payment", xmax=1_000, ylim=(-500.0, 2_000.0))
    assert ax.get_ylim() == pytest.approx((-500.0, 2_000.0))
    assert "1 hospitals above $1,000 and 2 beyond the vertical scale are off the chart" in texts(ax)


def test_plot_intercepts_notes_hospitals_beyond_the_vertical_scale_alone(ax):
    each = pd.DataFrame({"u": [0.0, 100.0], "after_a": [0.0, 1e6]})
    bands = pd.DataFrame({"mean_ucp": [0.0], "mean_intercept": [0.0]})
    cu.plot_intercepts(each, bands, ax, "Total payment", xmax=1_000)
    assert "1 hospitals beyond the vertical scale are off the chart" in texts(ax)


def test_plot_intercepts_has_no_note_when_every_hospital_fits(ax):
    each = pd.DataFrame({"u": [0.0, 100.0], "after_a": [-50.0, 60.0]})
    bands = pd.DataFrame({"mean_ucp": [0.0, 100.0], "mean_intercept": [-50.0, 60.0]})
    cu.plot_intercepts(each, bands, ax, "Medicare payment", xmax=1_000)
    assert "off the chart" not in texts(ax)


# ---------------------------------------------------------------- the distribution chart


def test_plot_ucp_distribution_counts_hospitals_with_none_and_above_a_line(ax):
    ucp = pd.Series([0, 0, 0, 100, 400, 600, 900, 1_500, 3_000, 15_000, 120_000], dtype=float)
    cu.plot_ucp_distribution(ucp, ax, marks=(10_000,))
    words = texts(ax)
    assert "3 hospitals with no UCP" in words
    assert "2 hospitals above $10,000" in words
    assert "median $600" in words  # of all 11 hospitals, none counted as $0
    assert ax.get_xscale() == "log"
    assert ax.get_ylabel() == "Hospitals"


# ---------------------------------------------------------------- the flag-change chart


def test_flag_table_counts_dropped_and_new_flags_by_band_and_side():
    changes = pd.DataFrame(
        {
            "ccn": ["A", "A", "B", "C", "C"],
            "drg": ["1", "2", "1", "9", "8"],
            "change": ["unchanged", "dropped", "dropped", "new", "new"],
            "side": ["high", "low", "high", "high", "low"],
        }
    )
    ucp = pd.Series({"A": 3_000.0, "B": 0.0, "C": 700.0})
    got = cu.flag_table(changes, ucp)
    assert list(got.index) == list(uc.FLAG_BANDS)
    assert list(got.columns) == list(cu.FLAG_COLUMNS)
    assert got.loc["$2,000 to $3,999", "Dropped, low"] == 1
    assert got.loc["None", "Dropped, high"] == 1
    assert got.loc["$500 to $999", ["New, high", "New, low"]].tolist() == [1, 1]
    assert got.to_numpy().sum() == 4  # unchanged flags are not counted


def test_plot_flag_changes_draws_dropped_left_and_new_right_with_labels(ax):
    table = pd.DataFrame(
        [[1, 5, 2, 0], [0, 0, 3, 1]],
        index=pd.Index(["None", "$1 to $499"]),
        columns=list(cu.FLAG_COLUMNS),
    )
    cu.plot_flag_changes(table, ax, "Total payment")
    widths = [p.get_width() for p in ax.patches]
    assert min(widths) < 0 < max(widths)  # dropped to the left, new to the right
    words = texts(ax)
    assert "6 dropped" in words and "2 new" in words  # the first band's totals
    assert "Dropped flags" in words and "New flags" in words
    # Dollar signs are escaped, so matplotlib shows them instead of reading them as maths.
    assert [t.get_text() for t in ax.get_yticklabels()] == ["None", r"\$1 to \$499"]
    assert ax.get_title(loc="left") == "Total payment"
    # Tick labels show counts, never negative numbers.
    ax.figure.canvas.draw()
    assert all("−" not in t.get_text() for t in ax.get_xticklabels())
    assert ax.get_xlim()[1] == pytest.approx(6 * 1.45)  # room for the label, little empty space


def test_flag_legend_names_both_sides(ax):
    cu.flag_legend(ax.figure)
    got = [t.get_text() for t in ax.figure.legends[0].get_texts()]
    assert got == [
        "Solid: high flag (adjusted ratio 1.5 or more against both benchmarks)",
        "Hatched: low flag (adjusted ratio two-thirds or less against both)",
        "Grey: dropped",
        "Violet: new",
    ]
    # The pattern swatches are neutral, so grey is never read as "high".
    solid, hatched = ax.figure.legends[0].legend_handles[:2]
    assert to_rgb(solid.get_facecolor()[:3]) == to_rgb(cu.INK_2)
    assert hatched.get_hatch() == cu.HATCH


def test_headline_puts_a_bold_title_top_left():
    fig, _ = plt.subplots()
    cu.headline(fig, "A made-up finding")
    assert fig._suptitle.get_text() == "A made-up finding"
    assert fig._suptitle.get_fontweight() == "bold"
    plt.close(fig)
