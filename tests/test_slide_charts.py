"""Tests for the slide charts and summaries. Made-up data only."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from matplotlib.colors import to_hex

from hospital_analysis import slide_charts as sc


@pytest.fixture
def fig_ax():
    fig, ax = plt.subplots()
    yield fig, ax
    plt.close(fig)


def texts(ax):
    return " | ".join(t.get_text() for t in ax.texts)


# ---------------------------------------------------------------- summaries


def test_stays_band_edges():
    bands = sc.stays_band([11, 20, 21, 50, 51, 900])
    assert list(bands.astype(str)) == ["11–20", "11–20", "21–50", "21–50", "51+", "51+"]


def test_stays_band_refuses_hidden_rows():
    with pytest.raises(ValueError, match="at least 11"):
        sc.stays_band([10, 30])


def test_band_rates_counts_rates_and_shares():
    n_all = [11] * 100 + [30] * 100 + [60] * 200
    n_fired = [11] * 10 + [30] * 2 + [60] * 1
    t = sc.band_rates(n_all, n_fired)
    assert list(t.index) == list(sc.BANDS)
    assert t["rows"].tolist() == [100, 100, 200]
    assert t["fired"].tolist() == [10, 2, 1]
    assert t["per 1,000"].tolist() == pytest.approx([100, 20, 5])
    assert t["share of flags"].tolist() == pytest.approx([10 / 13, 2 / 13, 1 / 13])
    assert sc.rate_ratio(t) == pytest.approx(20)


def test_band_rates_empty_band_is_missing_not_zero_division():
    t = sc.band_rates([11, 12, 30], [11])
    assert t.loc["51+", "rows"] == 0 and np.isnan(t.loc["51+", "per 1,000"])


def test_band_rates_refuses_more_fired_than_rows():
    with pytest.raises(ValueError, match="More rows fire"):
        sc.band_rates([11], [11, 12])


def test_hospitals_by_flag_count():
    assert sc.hospitals_by_flag_count(["a", "b", "b", "c", "c", "c", "d", "d", "d", "d"]) == {
        "1": 1,
        "2": 1,
        "3+": 2,
    }


# ---------------------------------------------------------------- charts


STEPS = {"Four policy factors": 59.2, "Rural rules": 61.1, "Uncompensated care": 69.8}
NET_NOTE = "Net-ratio measure (a different denominator), each a separate out-of-sample fit:"


def test_spread_budget_labels_parts_and_keeps_add_ons_separate(fig_ax):
    _, ax = fig_ax
    sc.spread_budget(
        ax,
        STEPS,
        8.7,
        21.4,
        1.9,
        {"Patients": 1.7, "State": 1.8},
        "Rules: 69.8%",
        NET_NOTE,
        ceiling=76.6,
    )
    t = texts(ax)
    assert "Four policy factors\n59.2%" in t
    assert "+ Rural rules (to 61.1%)" in t  # too narrow to label inside the bar, so labelled below
    assert "+ Uncompensated care (to 69.8%)" in t
    assert "Not accounted for, between hospitals 8.7%" in t
    assert "Not accounted for,\nwithin hospitals\n21.4%" in t
    assert "Rules: 69.8%" in t and "about 1.9 points of it within hospitals" in t
    assert "Before the rules, 76.6% of the spread\nlies between hospitals" in t
    # The add-ons are written on their own, after a note naming their measure: no bars that
    # could read as additions to the bar above.
    assert NET_NOTE in t
    assert "Patients: +1.7 points" in t and "State: +1.8 points" in t
    assert "+3.6" not in t and "Not explained 6.8" not in t and "23.4" not in t
    assert all(p.get_height() == pytest.approx(0.5) for p in ax.patches)
    widths = [round(p.get_width(), 1) for p in ax.patches]
    assert widths == [59.2, 1.9, 8.7, 8.7, 21.4]
    assert to_hex(ax.patches[0].get_facecolor()) == sc.RULES_C


def test_spread_budget_without_add_ons_ceiling_or_within(fig_ax):
    _, ax = fig_ax
    sc.spread_budget(ax, {"Rules": 61.1}, 38.9, 0, 0, {}, "Rules", "")
    t = texts(ax)
    assert "Not accounted for, between hospitals\n38.9%" in t
    assert "within hospitals" not in t and "Before the rules" not in t


@pytest.mark.parametrize(
    ("steps", "between", "within"),
    [
        (STEPS, 8.7, 30),  # parts add to more than 100
        (STEPS, 5, 10),  # parts add to less than 100
        ({}, 8.7, 21.4),
        ({"a": 0}, 8.7, 91.3),
        ({"a": 61.1, "b": 59.2}, 8.7, 21.4),
        (STEPS, -1, 31.2),
    ],
)
def test_spread_budget_refuses_impossible_shares(fig_ax, steps, between, within):
    _, ax = fig_ax
    with pytest.raises(ValueError, match="100"):
        sc.spread_budget(ax, steps, between, within, 0, {}, "x", "")


def test_spread_budget_refuses_more_within_than_explained(fig_ax):
    _, ax = fig_ax
    with pytest.raises(ValueError, match="within"):
        sc.spread_budget(ax, STEPS, 8.7, 21.4, 70, {}, "x", "")


def test_one_stay_histogram_lines_and_no_code(fig_ax):
    _, ax = fig_ax
    r = [0.6, 0.8, 1, 1, 1.1, 1.3, 30]
    sc.one_stay_histogram(ax, r, {"Weighted average": 1.56, "Plain average": 1.44, "Median": 1})
    assert ax.get_xscale() == "log"
    lines = [ln.get_xdata()[0] for ln in ax.lines]
    assert lines == [1.56, 1.44, 1]
    assert to_hex(ax.lines[0].get_color()) == sc.HIGH_C
    assert to_hex(ax.lines[2].get_color()) == sc.LOW_C
    labels = [x.get_text() for x in ax.get_legend().get_texts()]
    assert labels == ["Weighted average", "Plain average", "Median"]
    assert "466" not in texts(ax)
    assert sum(p.get_height() for p in ax.patches) == len(r)


def test_one_stay_histogram_refuses_non_positive(fig_ax):
    _, ax = fig_ax
    with pytest.raises(ValueError, match="positive"):
        sc.one_stay_histogram(ax, [0, 1], {"Median": 1})


def test_funnel_colours_sides_and_draws_flag_lines(fig_ax):
    _, ax = fig_ax
    sc.funnel(ax, [11, 15, 40, 80], [1.0, 1.7, 0.6, 1.1], [None, "high", "low", None])
    assert [h.get_ydata()[0] for h in ax.lines] == pytest.approx([1.5, 1 / 1.5])
    grey, high, low = ax.collections
    assert len(grey.get_offsets()) == 2 and len(high.get_offsets()) == 1
    assert to_hex(high.get_facecolor()[0]) == sc.HIGH_C
    assert to_hex(low.get_facecolor()[0]) == sc.LOW_C
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert labels == ["Fires high: 1 rows", "Fires low: 1 rows"]


def test_funnel_refuses_non_positive(fig_ax):
    _, ax = fig_ax
    with pytest.raises(ValueError, match="positive"):
        sc.funnel(ax, [11], [0], [None])


def test_flags_by_band_bars_and_values(fig_ax):
    _, ax = fig_ax
    a = sc.band_rates([11] * 100 + [30] * 100 + [60] * 100, [11] * 10 + [30] * 5 + [60] * 2)
    b = sc.band_rates([11] * 100 + [30] * 100 + [60] * 100, [11] * 6 + [30] * 3 + [60] * 1)
    sc.flags_by_band(ax, {"Total payment": a, "Medicare payment": b})
    assert [round(p.get_height(), 1) for p in ax.patches] == [100, 50, 20, 60, 30, 10]
    assert "100.0" in texts(ax) and "10.0" in texts(ax)
    assert [t.get_text() for t in ax.get_xticklabels()] == [
        "11–20 stays",
        "21–50 stays",
        "51+ stays",
    ]


def test_rules_cost_grid_has_four_cells(fig_ax):
    _, ax = fig_ax
    sc.rules_cost_grid(ax)
    t = texts(ax)
    for head in ("Rules followed,\ncost reasonable", "Rules not followed,\ncost high"):
        assert head in t
    assert "Affordability question" in t and "Payment integrity" in t
    assert len([p for p in ax.patches if p.get_facecolor()[3] > 0]) == 4


def test_provisional_note_only_when_given(fig_ax):
    fig, _ = fig_ax
    sc.provisional(fig, "")
    assert fig.texts == []
    sc.provisional(fig, "PENDING")
    assert [t.get_text() for t in fig.texts] == ["PENDING"]


# ---------------------------------------------------------------- slides v2


def _two_stay_rows():
    """Type of stay A at 4 hospitals, B at 3: A comes first (more hospitals)."""
    import pandas as pd

    return pd.DataFrame(
        {
            "ccn": ["h1", "h2", "h3", "h4", "h1", "h2", "h3"],
            "drg": ["A", "A", "A", "A", "B", "B", "B"],
            "pay": [100.0, 200.0, 300.0, 400.0, 10.0, 20.0, 40.0],
        }
    )


def test_spread_by_third_orders_by_hospitals_and_takes_medians():
    rows = _two_stay_rows()
    t = sc.spread_by_third(rows, "pay", parts=2)
    assert list(t.index) == ["Most common", "Least common"]
    a = rows.loc[rows["drg"] == "A", "pay"]
    assert t.loc["Most common", "p90 ÷ p10"] == pytest.approx(a.quantile(0.9) / a.quantile(0.1))
    assert t.loc["Most common", "p10 ÷ median"] == pytest.approx(a.quantile(0.1) / a.median())
    b = rows.loc[rows["drg"] == "B", "pay"]
    assert t.loc["Least common", "p90 ÷ median"] == pytest.approx(b.quantile(0.9) / b.median())
    assert t["types of stay"].tolist() == [1, 1]


def test_spread_by_third_default_labels():
    import pandas as pd

    rows = pd.DataFrame(
        {
            "ccn": list("abcdef") * 3,
            "drg": [d for d in "XYZ" for _ in range(6)],
            "pay": range(1, 19),
        }
    )
    assert list(sc.spread_by_third(rows, "pay").index) == list(sc.THIRDS)


def test_spread_90_10():
    levels = np.log(np.linspace(1, 2, 101))
    expected = np.exp(np.quantile(levels, 0.9) - np.quantile(levels, 0.1))
    assert sc.spread_90_10(levels) == pytest.approx(expected)


def test_first_look_draws_one_range_per_third_and_payment(fig_ax):
    import pandas as pd

    t = pd.DataFrame(
        {"types of stay": [1, 1, 1], "p90 ÷ p10": [1.75, 1.88, 1.84]},
        index=list(sc.THIRDS),
    ).assign(**{"p10 ÷ median": 0.75, "p90 ÷ median": 1.31})
    sc.first_look(ax := fig_ax[1], {"Total payment": t, "Medicare payment": t})
    assert "1.75×" in texts(ax) and "1.88×" in texts(ax)
    assert len(ax.lines) >= 6


def test_split_bar_labels_both_parts(fig_ax):
    _, ax = fig_ax
    sc.split_bar(ax, 76.6)
    t = texts(ax)
    assert "76.6%" in t and "23.4%" in t
    assert [round(p.get_width(), 1) for p in ax.patches] == [76.6, 23.4]


def test_split_bar_refuses_out_of_range(fig_ax):
    with pytest.raises(ValueError, match="between 0 and 100"):
        sc.split_bar(fig_ax[1], 120)


def test_hospital_strips_marks_each_level(fig_ax):
    import pandas as pd

    rows = pd.DataFrame({"ccn": ["a"] * 3 + ["b"] * 2, "ratio": [0.5, 1.0, 2.0, 1.2, 1.2]})
    _, ax = fig_ax
    sc.hospital_strips(ax, rows, ["a", "b"])
    dots, marks = ax.collections[:2]
    assert len(dots.get_offsets()) == 5
    assert list(marks.get_offsets()[:, 0]) == pytest.approx([1.0, 1.2])


def test_levels_before_after_annotates_spreads(fig_ax):
    _, ax = fig_ax
    rng = np.random.default_rng(0)
    before, after = np.exp(rng.normal(0, 0.3, 500)), np.exp(rng.normal(0, 0.1, 500))
    spreads = sc.levels_before_after(ax, before, after)
    assert spreads["before"] == pytest.approx(sc.spread_90_10(np.log(before)))
    assert f"{spreads['before']:.2f}×" in texts(ax) and f"{spreads['after']:.2f}×" in texts(ax)
    assert ax.get_xscale() == "log"


def test_levels_before_after_refuses_non_positive(fig_ax):
    with pytest.raises(ValueError, match="positive"):
        sc.levels_before_after(fig_ax[1], [0, 1], [1, 1])


def _fired(rows):
    import pandas as pd

    idx = pd.MultiIndex.from_tuples([(c, d) for c, d, *_ in rows], names=["ccn", "drg"])
    return pd.DataFrame(
        {
            "side": [r[2] for r in rows],
            "discharges": [r[3] for r in rows],
            "adjusted ratio, median": [r[4] for r in rows],
        },
        index=idx,
    )


def test_pick_example_follows_the_rule():
    import pandas as pd

    medicare = _fired(
        [
            ("big", "1", "high", 40, 2.0),  # also high on total: candidate
            ("big", "2", "high", 60, 2.2),  # also high on total, more stays: picked
            ("big", "6", "high", 99, 1.8),  # adjusted ratio below 2
            ("big", "3", "high", 90, 3.0),  # not on total
            ("big", "4", "low", 90, 0.5),  # low
            ("big", "5", "high", 15, 4.0),  # too few stays
            ("small", "1", "high", 500, 2.0),  # too few types of stay
        ]
    )
    total = _fired(
        [
            ("big", "1", "high", 40, 2.0),
            ("big", "2", "high", 60, 2.1),
            ("big", "6", "high", 99, 2.5),
            ("big", "5", "high", 15, 4.0),
            ("small", "1", "high", 500, 2.0),
        ]
    )
    types = pd.Series({"big": 150, "small": 20})
    assert sc.pick_example(medicare, total, types) == ("big", "2")
    total.loc[("big", "2"), "adjusted ratio, median"] = 1.9  # below 2 on total payment
    assert sc.pick_example(medicare, total, types) == ("big", "1")


def test_pick_example_refuses_when_nothing_fits():
    import pandas as pd

    with pytest.raises(ValueError, match="No row"):
        sc.pick_example(
            _fired([("a", "1", "low", 40, 0.5)]),
            _fired([("a", "1", "low", 40, 0.5)]),
            pd.Series({"a": 200}),
        )


def test_example_hospital_draws_dots_level_band_and_flag(fig_ax):
    _, ax = fig_ax
    sc.example_hospital(
        ax, [0.9, 1.0, 1.1, 1.2], 1.05, 2.4, 2.29, "One type of stay", {"high": [3.0], "low": []}
    )
    t = texts(ax)
    assert "2.3" in t and "One type of stay" in t
    _, rings, flagged = ax.collections
    assert to_hex(flagged.get_facecolor()[0]) == sc.HIGH_C
    assert to_hex(rings.get_edgecolor()[0]) == sc.HIGH_C
    assert list(flagged.get_offsets()[:, 0]) == [5]  # its place among all six, by ratio
    assert list(rings.get_offsets()[:, 0]) == [6]
    assert ax.get_yscale() == "log"


def test_notebook_table_reads_html_output(tmp_path):
    import json

    html = (
        "<table><thead><tr><th></th><th>Observed</th><th>Null mean</th></tr></thead>"
        "<tbody><tr><th>Total payment: Null A</th><td>0.799</td><td>0.685</td></tr>"
        "<tr><th>Other</th><td>NaN</td><td>0.1</td></tr></tbody></table>"
    )
    cell = {
        "cell_type": "code",
        "source": ["null_table = make()\n"],
        "outputs": [{"output_type": "execute_result", "data": {"text/html": [html]}}],
    }
    path = tmp_path / "nb.ipynb"
    path.write_text(json.dumps({"cells": [{"cell_type": "markdown", "source": []}, cell]}))
    t = sc.notebook_table(path, "null_table = ")
    assert t.loc["Total payment: Null A", "Observed"] == pytest.approx(0.799)
    assert np.isnan(t.loc["Other", "Observed"])
    with pytest.raises(ValueError, match="No code cell"):
        sc.notebook_table(path, "missing marker")


def test_observed_against_null_draws_both(fig_ax):
    _, ax = fig_ax
    sc.observed_against_null(
        ax,
        {"Total payment": 0.799, "Medicare payment": 0.843},
        {"Total payment": 0.685, "Medicare payment": 0.709},
        "ROC AUC",
        reference=(0.5, "Chance: 0.5"),
    )
    t = texts(ax)
    assert "0.80" in t and "0.69" in t and "0.84" in t and "0.71" in t


def test_hunch_table_parses_markdown():
    md = (
        "Intro\n\n| Hunch | Label | Can we check the data problem? |\n|---|---|---|\n"
        "| One | X | **Partly:** 1e and 2b. More. |\n| Two | Y | **No:** 1b |\nAfter\n"
    )
    rows = sc.hunch_table(md, merged=(1,))
    assert rows == [
        {"number": 1, "hunch": "One", "can the data support it?": "Partly", "merged": True},
        {"number": 2, "hunch": "Two", "can the data support it?": "No", "merged": False},
    ]


# ---------------------------------------------------------------- slides v2: review fixes


def all_text(fig):
    out = [t.get_text() for t in fig.texts]
    for ax in fig.axes:
        out += [t.get_text() for t in ax.texts]
        out += [ax.get_title(loc=x) for x in ("left", "center")]
        out += [ax.get_xlabel(), ax.get_ylabel()]
        out += [t.get_text() for t in ax.get_yticklabels() + ax.get_xticklabels()]
        if ax.get_legend():
            out += [t.get_text() for t in ax.get_legend().get_texts()]
    return [t for t in out if t]


def smallest_font(fig):
    fig.canvas.draw()
    sizes = []
    for ax in fig.axes:
        sizes += [t.get_fontsize() for t in ax.texts if t.get_text()]
        ticks = ax.get_yticklabels() + ax.get_xticklabels()
        sizes += [t.get_fontsize() for t in ticks if t.get_text()]
        sizes += [a.label.get_fontsize() for a in (ax.xaxis, ax.yaxis) if a.label.get_text()]
    return min(sizes)


def test_first_look_has_no_coded_key_and_a_value_column(fig_ax):
    import pandas as pd

    t = pd.DataFrame(
        {"types of stay": [1, 1, 1], "p90 ÷ p10": [1.72, 1.75, 1.79]},
        index=list(sc.THIRDS),
    ).assign(**{"p10 ÷ median": 0.8, "p90 ÷ median": 1.4})
    fig, ax = fig_ax
    sc.first_look(ax, {"Medicare payment": t})
    words = " | ".join(all_text(fig))
    assert "| =" not in words and "third" not in words.lower()
    assert "90th ÷ 10th" in words and "1.72×" in words and "median" in words
    # the values sit in a column of their own, right of every bar
    values = [x for x in ax.texts if x.get_text().endswith("×")]
    assert len({round(v.get_position()[0], 6) for v in values}) == 1
    assert smallest_font(fig) >= sc.BASE


def test_split_bar_does_not_use_the_rules_colour(fig_ax):
    _, ax = fig_ax
    sc.split_bar(ax, 81.1)
    assert to_hex(ax.patches[0].get_facecolor()) != sc.RULES_C


def test_hospital_strips_caps_both_ends_and_draws_every_level(fig_ax):
    import pandas as pd

    rows = pd.DataFrame({"ccn": ["a"] * 2 + ["b"] * 2, "ratio": [6.0, 5.0, 0.2, 1.0]})
    _, ax = fig_ax
    sc.hospital_strips(fig_ax[1], rows, ["a", "b"], cap=4.0)
    xs = np.concatenate([c.get_offsets()[:, 0] for c in ax.collections])
    assert xs.max() <= 4.0 + 1e-9 and xs.min() >= 0.25 - 1e-9
    marks = [c for c in ax.collections if len(c.get_offsets()) and c.get_offsets()[:, 1].max() > 0]
    assert any(
        np.isclose(c.get_offsets()[:, 0], 4.0).any() for c in marks
    )  # a's level (5.5) capped
    assert "capped" in texts(ax)


def test_levels_before_after_marks_capped_end_bins_and_names_factors(fig_ax):
    fig, ax = fig_ax
    rng = np.random.default_rng(0)
    before = np.r_[np.exp(rng.normal(0, 0.3, 500)), [3.0, 0.3]]
    after = np.exp(rng.normal(0, 0.1, 502))
    sc.levels_before_after(ax, before, after)
    words = " | ".join(all_text(fig))
    assert "2 or more" in words and "0.5 or less" in words
    assert "published payment factors" in words and "CMS-expected" not in words


def test_example_hospital_labels_band_edges_and_footer(fig_ax):
    fig, ax = fig_ax
    sc.example_hospital(
        ax, [0.9, 1.0, 1.1, 1.2], 1.24, 2.97, 2.40, "One type of stay", {"high": [3.5]}
    )
    words = " | ".join(all_text(fig))
    assert "1.5 × usual = 1.9" in words and "0.67 × usual = 0.8" in words
    assert "not proof of wrong payment" in words
    assert "flagged" in words.lower() and "fire" not in words.lower()
    assert "2.97" not in words and "3.0" in words and "2.4" in words


def test_observed_against_null_draws_the_shuffled_range_apart_from_labels(fig_ax):
    _, ax = fig_ax
    sc.observed_against_null(
        ax,
        {"Medicare payment": 0.843},
        {"Medicare payment": 0.709},
        "ROC AUC",
        reference=(0.5, "Coin toss: 0.5"),
        null_high={"Medicare payment": 0.724},
    )
    words = texts(ax)
    assert "0.84" in words and "0.71" in words and "0.72" in words
    shuffled = next(t for t in ax.texts if t.get_text().startswith("Shuffled"))
    real = next(t for t in ax.texts if t.get_text().startswith("Real"))
    assert shuffled.get_ha() == "right" and real.get_ha() == "left"


def test_reason_bars_splits_each_bar_into_reasons(fig_ax):
    fig, ax = fig_ax
    counts = {
        "High flags": {"Charges also high (outlier route)": 371, "Not accounted for": 85},
        "Low flags": {"Charges also high (outlier route)": 108, "Not accounted for": 264},
    }
    sc.reason_bars(ax, counts)
    widths = [round(p.get_width(), 4) for p in ax.patches]
    assert widths[:2] == [round(371 / 456, 4), round(85 / 456, 4)]
    words = " | ".join(all_text(fig))
    assert "371" in words and "85" in words and "Not accounted for" in words
    assert all(to_hex(p.get_facecolor()) not in (sc.RULES_C, sc.HIGH_C) for p in ax.patches)
    with pytest.raises(ValueError, match="negative"):
        sc.reason_bars(ax, {"x": {"a": -1}})


def test_gap_bars_never_nets_above_and_below(fig_ax):
    fig, ax = fig_ax
    sc.gap_bars(ax, {"High flags": 220.5, "of which leads": 18.8, "Low flags": -212.6})
    assert all(p.get_width() > 0 for p in ax.patches)
    words = " | ".join(all_text(fig))
    assert "$220.5m above" in words and "$212.6m below" in words and "−" not in words


def test_hunch_table_uses_parentheses_and_adds_reasons():
    md = (
        "| Hunch | Can we check the data problem? |\n|---|---|\n"
        "| One [Two Words] | **Partly:** x |\n| Three | **No:** y |\n"
    )
    rows = sc.hunch_table(md, merged=(1,), reasons={2: "Aggregated"})
    assert rows[0]["hunch"] == "One (Two Words)"
    assert rows[0]["why not taken forward"] == "Merged into the question"
    assert rows[1]["why not taken forward"] == "Aggregated"


def test_notebook_table_skips_outputs_without_a_table(tmp_path):
    import json

    html = "<table><thead><tr><th></th><th>Observed</th></tr></thead><tbody><tr><th>A</th><td>0.5</td></tr></tbody></table>"
    cell = {
        "cell_type": "code",
        "source": ["t = make()\n"],
        "outputs": [
            {"output_type": "stream", "name": "stdout", "text": ["a printout, no table\n"]},
            {"output_type": "execute_result", "data": {"text/html": [html]}},
        ],
    }
    path = tmp_path / "nb.ipynb"
    path.write_text(json.dumps({"cells": [cell]}))
    assert sc.notebook_table(path, "t = make")["Observed"].tolist() == [0.5]


def test_first_look_leaves_out_a_third_a_table_does_not_have(fig_ax):
    import pandas as pd

    full = pd.DataFrame(
        {"types of stay": [1, 1, 1], "p90 ÷ p10": [1.72, 1.75, 1.79]}, index=list(sc.THIRDS)
    ).assign(**{"p10 ÷ median": 0.8, "p90 ÷ median": 1.4})
    part = full.drop(index=sc.THIRDS[0])
    _, ax = fig_ax
    sc.first_look(ax, {"Total payment": full, "Medicare payment": part})
    values = [x.get_text() for x in ax.texts if x.get_text().endswith("×")]
    assert len(values) == 5  # three thirds for one payment, two for the other
