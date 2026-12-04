"""Tests for the urban and rural helpers and charts used in notebook 07."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from hospital_analysis import charts_area as ca
from hospital_analysis import cms_factors as cf

METRO, MICRO, SMALL, UNKNOWN = ca.AREAS
OUTSIDE = ca.OUTSIDE


# ---------------------------------------------------------------- area groups


def test_area_group_puts_each_ruca_code_in_its_group():
    ruca = pd.Series(["1", "1.1", "3", "4.1", "6", "7", "10.3", "99"], index=list("abcdefgh"))
    got = ca.area_group(ruca)
    assert list(got) == [METRO, METRO, METRO, MICRO, MICRO, SMALL, SMALL, UNKNOWN]
    assert list(got.index) == list("abcdefgh")
    assert list(got.cat.categories) == list(ca.AREAS)


@pytest.mark.parametrize("bad", ["11", "0", "abc"])
def test_area_group_refuses_a_code_it_does_not_know(bad):
    with pytest.raises(ValueError, match="RUCA"):
        ca.area_group(pd.Series(["1", bad]))


def test_two_way_splits_metropolitan_from_the_rest_and_leaves_unknown_out():
    area = pd.Series([METRO, MICRO, SMALL, UNKNOWN])
    got = ca.two_way(area)
    assert list(got[:3]) == [METRO, OUTSIDE, OUTSIDE]
    assert pd.isna(got[3])


# ---------------------------------------------------------------- coverage


def test_coverage_counts_hospitals_and_discharges_at_each_stage_as_a_share_of_the_first():
    area_of = pd.Series({"A": METRO, "B": MICRO, "C": MICRO})
    stages = {
        "All": pd.DataFrame({"ccn": ["A", "B", "C"], "n": [100, 50, 30]}),
        "Main": pd.DataFrame({"ccn": ["A", "A", "B"], "n": [40, 30, 20]}),
        "Analysis": pd.DataFrame({"ccn": ["A"], "n": [60]}),
    }
    t = ca.coverage(stages, area_of).set_index(["stage", "area"])
    assert t.loc[("Main", METRO), "discharges"] == 70
    assert t.loc[("Main", METRO), "discharge_share"] == pytest.approx(0.7)
    assert t.loc[("Main", MICRO), "discharge_share"] == pytest.approx(20 / 80)
    assert t.loc[("Main", MICRO), "hospitals"] == 1
    assert t.loc[("Main", MICRO), "hospital_share"] == pytest.approx(0.5)
    # An area with nothing left at a stage still appears, with zeros.
    assert t.loc[("Analysis", MICRO), "hospitals"] == 0
    assert t.loc[("Analysis", MICRO), "discharge_share"] == 0
    assert t.loc[("All", MICRO), "hospital_share"] == 1
    # Areas with no hospitals at all are left out, so nothing is divided by zero.
    assert (SMALL not in t.index.get_level_values("area")) and len(t) == 6
    assert list(t.index.get_level_values("stage").unique()) == ["All", "Main", "Analysis"]


def test_coverage_refuses_a_hospital_with_no_area():
    stages = {"All": pd.DataFrame({"ccn": ["A", "Z"], "n": [1, 1]})}
    with pytest.raises(ValueError, match="no area"):
        ca.coverage(stages, pd.Series({"A": METRO}))


# ---------------------------------------------------------------- hospital levels


def test_hospital_levels_average_each_hospitals_log_ratios():
    rows = pd.DataFrame(
        {
            "ccn": ["a", "a", "b"],
            "pay_gap": [0.0, 0.4, -0.1],
            "area": [METRO, METRO, MICRO],
        }
    )
    lv = ca.hospital_levels(rows)
    assert lv.loc["a", "h"] == pytest.approx(0.2) and lv.loc["b", "h"] == pytest.approx(-0.1)
    assert lv.loc["a", "rows"] == 2 and lv.loc["b", "area"] == MICRO


def test_hospital_levels_refuse_a_hospital_in_two_areas():
    rows = pd.DataFrame({"ccn": ["a", "a"], "pay_gap": [0.0, 0.1], "area": [METRO, MICRO]})
    with pytest.raises(ValueError, match="more than one area"):
        ca.hospital_levels(rows)


# ---------------------------------------------------------------- same type of stay


def _gap_rows():
    # Type of stay 1: outside hospitals X (10 stays at 100) and Y (30 at 200): average 175.
    # Metropolitan Z (20 at 250) and W (20 at 150): average 200. Type 2 has one outside hospital.
    return pd.DataFrame(
        {
            "ccn": ["X", "Y", "Z", "W", "X", "Z", "W"],
            "drg": ["1", "1", "1", "1", "2", "2", "2"],
            "n": [10, 30, 20, 20, 10, 10, 10],
            "pay": [100.0, 200.0, 250.0, 150.0, 90.0, 100.0, 100.0],
            "side": [OUTSIDE, OUTSIDE, METRO, METRO, OUTSIDE, METRO, METRO],
        }
    )


def test_drg_gaps_compare_discharge_weighted_averages_on_each_side():
    g = ca.drg_gaps(_gap_rows(), min_hospitals=2)
    assert list(g.index) == ["1"]  # type 2 has only one outside hospital
    assert g.loc["1", "gap"] == pytest.approx(np.log(175 / 200))
    assert g.loc["1", "n_outside"] == 40 and g.loc["1", "n_metro"] == 40
    assert g.loc["1", "hospitals_outside"] == 2 and g.loc["1", "hospitals_metro"] == 2


def test_drg_gaps_use_a_fixed_list_of_types_of_stay_when_given_one():
    g = ca.drg_gaps(_gap_rows(), drgs=["1", "2"])
    assert list(g.index) == ["1", "2"]
    assert g.loc["2", "gap"] == pytest.approx(np.log(0.9))


def test_drg_gaps_can_use_another_payment_column():
    rows = _gap_rows().assign(adjusted=lambda d: d["pay"] * np.where(d["side"] == METRO, 1, 2))
    g = ca.drg_gaps(rows, value="adjusted", min_hospitals=2)
    assert g.loc["1", "gap"] == pytest.approx(np.log(350 / 200))


def test_overall_gap_weights_each_type_of_stay_by_its_outside_discharges():
    gaps = pd.DataFrame({"gap": [np.log(0.8), 0.0], "n_outside": [30, 10]})
    assert ca.overall_gap(gaps) == pytest.approx(30 * np.log(0.8) / 40)


def test_drg_gaps_with_a_fixed_list_give_a_missing_gap_for_a_type_of_stay_not_seen():
    g = ca.drg_gaps(_gap_rows(), drgs=["1", "3"])
    assert list(g.index) == ["1", "3"] and np.isnan(g.loc["3", "gap"])


def test_overall_gap_skips_types_of_stay_with_a_missing_gap():
    gaps = pd.DataFrame({"gap": [np.log(0.8), np.nan], "n_outside": [30, np.nan]})
    assert ca.overall_gap(gaps) == pytest.approx(np.log(0.8))


# ---------------------------------------------------------------- bootstrap


def _boot_rows():
    return pd.DataFrame(
        {
            "ccn": ["a", "b", "c", "d", "e"],
            "side": ["x", "x", "x", "y", "y"],
            "v": [1.0, 2.0, 3.0, 10.0, 10.0],
        }
    )


def test_bootstrap_keeps_the_number_of_hospitals_on_each_side():
    sizes = ca.bootstrap(_boot_rows(), lambda r: (r["side"] == "x").sum(), "side", reps=30)
    assert len(sizes) == 30 and set(sizes) == {3}


def test_bootstrap_draws_whole_hospitals_with_replacement_and_is_repeatable():
    rows = pd.concat([_boot_rows(), _boot_rows().assign(v=lambda d: d["v"] + 100)])
    stat = lambda r: r.groupby("ccn")["v"].nunique().max()
    assert set(ca.bootstrap(rows, stat, "side", reps=20)) == {2}  # a hospital's rows stay together
    means = ca.bootstrap(_boot_rows(), lambda r: r.loc[r["side"] == "x", "v"].mean(), "side", 50)
    assert len(set(means)) > 1  # draws differ
    # Three hospitals worth 1, 2 and 3 drawn three times: a mean of a whole number of thirds.
    assert np.allclose(np.round(means * 3), means * 3) and means.min() >= 1 and means.max() <= 3
    again = ca.bootstrap(_boot_rows(), lambda r: r.loc[r["side"] == "x", "v"].mean(), "side", 50)
    assert np.array_equal(means, again)
    y_only = ca.bootstrap(_boot_rows(), lambda r: r.loc[r["side"] == "y", "v"].mean(), "side", 9)
    assert set(y_only) == {10}


def test_interval_returns_the_middle_95_per_cent():
    lo, hi = ca.interval(np.arange(101))
    assert (lo, hi) == pytest.approx((2.5, 97.5))


# ---------------------------------------------------------------- CMS Impact File


def _write_impact(path, rows):
    header = ["Name", *ca.IMPACT_COLUMNS]
    lines = ["FY 2025 IPPS Impact File - made up\t", "\t".join(header)]
    for r in rows:
        lines.append("\t".join(["Some hospital name", *(r.get(c, "") for c in ca.IMPACT_COLUMNS)]))
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")


def test_read_impact_renames_columns_converts_numbers_and_never_reads_the_name(tmp_path):
    p = tmp_path / "impact.txt"
    _write_impact(
        p,
        [
            {"Provider Number": "010001", "FY 2025 Wage Index": " 0.85 ", "Provider Type": " 16"},
            {"Provider Number": "  "},  # a blank line at the end of the file
        ],
    )
    d = ca.read_impact(p)
    assert "Name" not in d.columns and len(d) == 1
    assert set(d.columns) == set(ca.IMPACT_COLUMNS.values())
    assert d.loc[0, "ccn"] == "010001" and d.loc[0, "ptype"] == "16"
    assert d.loc[0, "wi"] == pytest.approx(0.85) and np.isnan(d.loc[0, "ime"])


def _impact():
    return pd.DataFrame(
        {
            "ccn": ["a", "b", "c", "d", "e"],
            "wi": [1.0, np.e, 1.0, 1.0, 1.0],
            "ime": [np.nan, 0.0, np.e - 1, 0.0, 0.0],
            "dsh": [0.0, np.nan, 0.0, 1.0, 0.0],
            "cola": [1.0, 1.0, 1.0, 1.0, np.e],
            "ptype": ["16", "17", "0", "7", "0"],
            "mdh": ["", "Y", "Y", "", ""],
            "lv": [1.1, 1.0, 1.0, 1.25, np.nan],
        }
    )


def test_cms_terms_add_the_rural_rules_with_low_volume_as_a_log():
    x = ca.cms_terms(_impact())
    assert list(x.columns) == [*ca.FACTORS, *cf.RURAL]
    pd.testing.assert_frame_equal(x[list(ca.FACTORS)], ca.policy_factors(_impact()))
    assert x[cf.RURAL[0]].tolist() == [1, 1, 0, 0, 0]
    assert x[cf.RURAL[1]].tolist() == [0, 1, 1, 0, 0]
    # Unlike status_flags(), the low-volume adjustment is its size (a log), not 0/1.
    assert x[cf.RURAL[2]].tolist() == pytest.approx([np.log(1.1), 0, 0, np.log(1.25), 0])


def test_policy_factors_take_logs_and_treat_a_blank_add_on_as_none():
    x = ca.policy_factors(_impact())
    assert list(x.index) == list("abcde")
    assert list(x.columns) == list(ca.FACTORS)
    assert x["Wage index"].tolist() == pytest.approx([0, 1, 0, 0, 0])
    assert x["Teaching (IME)"].tolist() == pytest.approx([0, 0, 1, 0, 0])
    assert x["Low-income patients (DSH)"].tolist() == pytest.approx([0, 0, 0, np.log(2), 0])
    assert x["Cost of living (Alaska, Hawaii)"].tolist() == pytest.approx([0, 0, 0, 0, 1])


def test_rural_status_picks_one_cms_rural_rule_per_hospital_in_a_fixed_order():
    s = ca.rural_status(_impact())
    sch, mdh, low, none = ca.STATUSES
    assert s.tolist() == [sch, sch, mdh, low, none]
    assert list(s.index) == list("abcde")


def test_status_flags_give_one_column_of_zeros_and_ones_per_rule():
    f = ca.status_flags(_impact())
    assert list(f.columns) == list(ca.STATUSES[:3])
    assert f.loc["a"].tolist() == [1, 0, 1]  # sole community hospital with a low-volume add-on
    assert f.loc["b"].tolist() == [1, 1, 0]
    assert f.loc["e"].tolist() == [0, 0, 0]


# ---------------------------------------------------------------- fitting


def test_fit_levels_matches_an_exact_straight_line():
    x = pd.DataFrame({"x": [0.0, 1, 2, 3]}, index=list("abcd"))
    fit, r2, coef = ca.fit_levels(pd.Series([1.0, 3, 5, 7], index=list("abcd")), x)
    assert r2 == pytest.approx(1) and fit.tolist() == pytest.approx([1, 3, 5, 7])
    assert list(fit.index) == list("abcd")
    assert coef.to_dict() == pytest.approx({"intercept": 1, "x": 2})


def test_fit_levels_explains_nothing_when_the_factor_is_unrelated():
    x = pd.DataFrame({"x": [0.0, 0, 1, 1]})
    fit, r2, _ = ca.fit_levels(pd.Series([0.0, 2, 0, 2]), x)
    assert r2 == pytest.approx(0) and fit.tolist() == pytest.approx([1, 1, 1, 1])


def test_row_share_explained_compares_what_is_left_with_the_whole_spread():
    rows = pd.DataFrame({"ccn": list("aabb"), "pay_gap": [0.0, 2, 4, 6]})
    # Left over: -1, 1, -1, 1 (spread 1). Whole spread: 5.
    assert ca.row_share_explained(rows, pd.Series({"a": 1.0, "b": 5.0})) == pytest.approx(0.8)


# ---------------------------------------------------------------- flags


def _flag_rows():
    hi, lo = np.log(1.5), -np.log(1.5)
    return pd.DataFrame(
        {
            "ccn": list("abcdefghij"),
            "n": [11, 15, 20, 12, 60, 70, 11, 19, 55, 80],
            "pay_left": [hi, 0, lo, 0, 0, 0, hi, 0, 0, lo],
            "side": [METRO] * 6 + [OUTSIDE] * 4,
        }
    )


def test_flag_rates_count_high_and_low_rows_by_discharge_band_and_side():
    t = ca.flag_rates(_flag_rows())
    m = t.loc[("11–20", METRO)]
    assert (m["rows"], m["high"], m["low"]) == (4, 1, 1)
    assert m["high_rate"] == pytest.approx(0.25) and m["low_rate"] == pytest.approx(0.25)
    o = t.loc[("51+", OUTSIDE)]
    assert (o["rows"], o["high"], o["low"]) == (2, 0, 1)
    assert ("21–30", METRO) not in t.index  # empty cells are left out


def test_standardised_ratio_compares_flags_with_what_metropolitan_rates_would_give():
    # Metropolitan rates: 11-20 high 1 of 4; 51+ high 0 of 2. Outside: two 11-20 rows (expect
    # 0.5 high) and two 51+ rows (expect 0); one high row is seen.
    got = ca.standardised_ratio(_flag_rows(), "high")
    assert got["observed"] == 1 and got["expected"] == pytest.approx(0.5)
    assert got["ratio"] == pytest.approx(2)
    low = ca.standardised_ratio(_flag_rows(), "low")
    assert low["observed"] == 1 and low["expected"] == pytest.approx(0.5)


def test_standardised_ratio_refuses_a_band_with_no_metropolitan_rows():
    rows = _flag_rows()
    rows.loc[rows["side"] == OUTSIDE, "n"] = 25  # 21-30 has no metropolitan rows
    with pytest.raises(ValueError, match="no metropolitan rows"):
        ca.standardised_ratio(rows, "high")


# ---------------------------------------------------------------- area effect


def _levels():
    # Metropolitan hospitals at 0 and 0.2; micropolitan at log(0.9) + the same; small at log(1.1).
    h = [0.0, 0.2, np.log(0.9), np.log(0.9) + 0.2, np.log(1.1), np.log(1.1) + 0.2]
    return pd.DataFrame(
        {
            "h": h,
            "area": [METRO, METRO, MICRO, MICRO, SMALL, SMALL],
            "z": [0.0, 1, 0, 1, 0, 1],
        },
        index=list("abcdef"),
    )


def test_area_effect_gives_each_area_as_a_multiple_of_metropolitan():
    lv = _levels()
    got = ca.area_effect(lv)
    assert got.to_dict() == pytest.approx({MICRO: 0.9, SMALL: 1.1})
    # Allowing for a factor z that explains the 0.2 changes nothing here.
    assert ca.area_effect(lv, lv[["z"]]).to_dict() == pytest.approx({MICRO: 0.9, SMALL: 1.1})


def test_area_effect_allows_for_other_factors():
    # h = 0.5 z everywhere, plus log(1.1) for small towns. Micropolitan hospitals have higher z,
    # so they look higher before z is allowed for, and the same as metropolitan after.
    lv = pd.DataFrame(
        {"area": [METRO, METRO, MICRO, MICRO, SMALL, SMALL], "z": [0.0, 1, 1, 2, 0, 1]}
    )
    lv["h"] = 0.5 * lv["z"] + np.where(lv["area"] == SMALL, np.log(1.1), 0)
    assert ca.area_effect(lv)[MICRO] == pytest.approx(np.exp(0.5))
    after = ca.area_effect(lv, lv[["z"]])
    assert after.to_dict() == pytest.approx({MICRO: 1, SMALL: 1.1})


# ---------------------------------------------------------------- charts


def _texts(ax):
    return [t.get_text() for t in ax.texts]


def _coverage_table():
    area_of = pd.Series({"A": METRO, "B": MICRO, "C": SMALL})
    stages = {
        "All": pd.DataFrame({"ccn": ["A", "B", "C"], "n": [100, 50, 30]}),
        "Main file": pd.DataFrame({"ccn": ["A", "B", "C"], "n": [73, 30, 15]}),
        "Analysis": pd.DataFrame({"ccn": ["A", "B"], "n": [60, 20]}),
    }
    return ca.coverage(stages, area_of)


def test_plot_coverage_draws_a_bar_per_area_and_later_stage_with_its_percentage():
    fig, axes = plt.subplots(1, 2)
    ca.plot_coverage(_coverage_table(), axes, "Title in words")
    assert fig._suptitle.get_text() == "Title in words"
    for ax in axes:
        assert len(ax.patches) == 3 * 2  # three areas, two stages after the first
        assert ax.get_xlim()[0] == 0
        assert ax.get_legend() is None  # one legend for the figure, clear of the bars
    assert [t.get_text() for t in fig.legends[0].get_texts()] == ["Main file", "Analysis"]
    assert "73%" in _texts(axes[1]) and "60%" in _texts(axes[1]) and "0%" in _texts(axes[0])
    labels = [t.get_text() for t in axes[0].get_yticklabels()]
    assert labels == [f"{METRO}\n(1 hospital)", f"{MICRO}\n(1 hospital)", f"{SMALL}\n(1 hospital)"]
    assert axes[0].get_xlabel() == (
        "Share of the area's hospitals that remain (100% = all in the All)"
    )
    plt.close(fig)


def test_plot_coverage_greys_out_the_unknown_group():
    area_of = pd.Series({"A": METRO, "U": UNKNOWN})
    stages = {
        "All": pd.DataFrame({"ccn": ["A", "U"], "n": [10, 10]}),
        "Main": pd.DataFrame({"ccn": ["A", "U"], "n": [5, 5]}),
    }
    fig, axes = plt.subplots(1, 2)
    ca.plot_coverage(ca.coverage(stages, area_of), axes, "t")
    colours = [matplotlib.colors.to_hex(p.get_facecolor()) for p in axes[0].patches]
    assert colours[0] != colours[1] and colours[1] == ca.UNKNOWN_GREYS[0]
    plt.close(fig)


def test_plot_levels_draws_each_group_with_its_middle_and_count():
    values = pd.Series([0.8, 0.9, 1.0, 1.2, 1.1])
    groups = pd.Series([METRO, METRO, METRO, MICRO, MICRO])
    fig, ax = plt.subplots()
    ca.plot_levels(values, groups, ax, "A title", "A label", order=[METRO, MICRO], min_box=1)
    assert ax.get_title() == "A title" and ax.get_xlabel() == "A label"
    assert ax.get_xscale() == "log"
    ticks = [t.get_text() for t in ax.get_yticklabels()]
    assert ticks == [f"{METRO}\n3 hospitals", f"{MICRO}\n2 hospitals"]
    assert "middle 0.90" in _texts(ax) and "middle 1.15" in _texts(ax)
    plt.close(fig)


def test_plot_levels_refuses_a_group_with_no_hospitals():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="No values"):
        ca.plot_levels(pd.Series([1.0]), pd.Series([METRO]), ax, "t", "x", order=[METRO, SMALL])
    plt.close(fig)


def test_plot_gap_hist_marks_one_and_the_overall_gap():
    gaps = pd.Series(np.log([0.8, 0.85, 0.9, 0.9, 0.95, 1.02]))
    fig, ax = plt.subplots()
    ca.plot_gap_hist(gaps, ax, "A title", overall=np.log(0.89), ci=(np.log(0.87), np.log(0.92)))
    assert ax.get_xscale() == "log" and ax.get_title() == "A title"
    xs = sorted(round(line.get_xdata()[0], 4) for line in ax.lines)
    assert xs == [0.89, 1.0]
    assert any("0.89" in t and "0.87 to 0.92" in t for t in _texts(ax))
    assert ax.get_legend() is None  # one series: the title names it
    assert all(float(t).is_integer() for t in ax.get_yticks())  # whole types of stay
    assert all(t.get_bbox_patch() is not None for t in ax.texts)  # labels sit on a backing
    plt.close(fig)


def test_plot_gap_hist_can_overlay_a_second_set_with_a_legend():
    gaps = pd.Series(np.log([0.8, 0.85, 0.9]))
    fig, ax = plt.subplots()
    ca.plot_gap_hist(
        gaps,
        ax,
        "t",
        overall=np.log(0.85),
        after=gaps + 0.1,
        overall_after=np.log(0.85) + 0.1,
        labels=("Before", "After"),
    )
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend == ["Before", "After"]
    assert ax.get_legend().get_bbox_to_anchor().y0 < ax.get_window_extent().y0  # below the bars
    assert "Overall before: 0.85" in _texts(ax) and "Overall after: 0.94" in _texts(ax)
    assert sum(abs(line.get_xdata()[0] - np.exp(np.log(0.85) + 0.1)) < 1e-9 for line in ax.lines)
    plt.close(fig)


def test_plot_gap_hist_needs_an_overall_gap_for_the_second_set():
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="overall_after"):
        ca.plot_gap_hist(pd.Series([0.0]), ax, "t", 0.0, after=pd.Series([0.1]), overall_after=None)
    plt.close(fig)


def test_plot_drg_extremes_shows_the_most_and_least_different_types_of_stay():
    gaps = pd.DataFrame(
        {
            "gap": np.log([0.7, 0.8, 0.9, 0.95, 1.0, 1.05]),
            "hospitals_outside": [6, 7, 8, 9, 10, 11],
        },
        index=["1", "2", "3", "4", "5", "6"],
    )
    names = pd.Series({k: f"NAME {k}" for k in gaps.index})
    names["1"] = "A VERY LONG OFFICIAL NAME THAT GOES ON AND ON, WITH MAJOR COMPLICATIONS (MCC)"
    fig, ax = plt.subplots()
    ca.plot_drg_extremes(gaps, names, ax, "A title", k=2)
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert len(labels) == 4 and labels[0].startswith("DRG 1 ") and labels[-1].startswith("DRG 6 ")
    assert "6 hospitals outside" in labels[0]
    assert "(MCC)" in labels[0].replace("\n", " ") and "…" not in labels[0]  # never cut short
    values = {t.get_text().strip(): t.get_horizontalalignment() for t in ax.texts}
    assert values["0.70"] == "right" and values["1.05"] == "left"  # away from the line at 1
    assert "Biggest gaps" in _texts(ax) and "Smallest gaps, or reversed" in _texts(ax)
    assert ax.get_xscale() == "log" and ax.get_title() == "A title"
    plt.close(fig)


def test_plot_drg_extremes_needs_enough_types_of_stay():
    gaps = pd.DataFrame({"gap": [0.0, 0.1], "hospitals_outside": [5, 5]}, index=["1", "2"])
    fig, ax = plt.subplots()
    with pytest.raises(ValueError, match="at least 4"):
        ca.plot_drg_extremes(gaps, pd.Series({"1": "A", "2": "B"}), ax, "t", k=2)
    plt.close(fig)


def test_plot_area_effects_draws_a_point_and_interval_per_step_and_area():
    effects = pd.DataFrame(
        {
            "step": ["Before", "Before", "After", "After"],
            "area": [MICRO, SMALL, MICRO, SMALL],
            "ratio": [0.94, 0.98, 1.07, 1.12],
            "lo": [0.92, 0.93, 1.05, 1.08],
            "hi": [0.96, 1.03, 1.09, 1.16],
        }
    )
    fig, ax = plt.subplots()
    ca.plot_area_effects(effects, ax, "A title")
    assert ax.get_xscale() == "log" and ax.get_title() == "A title"
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels == ["Before", "After"]
    assert [t.get_text() for t in ax.get_legend().get_texts()] == [MICRO, SMALL]
    assert "1.12" in _texts(ax) and "0.94" in _texts(ax)
    plt.close(fig)


def test_plot_flag_rates_draws_both_sides_in_every_band_for_high_and_low():
    rows = pd.DataFrame(
        {
            "n": [11, 11, 25, 25, 60, 60] * 2,
            "pay_left": [np.log(1.5), 0, 0, -np.log(1.5), 0, 0] * 2,
            "side": [METRO] * 6 + [OUTSIDE] * 6,
            "ccn": list("abcdefghijkl"),
        }
    )
    fig, axes = plt.subplots(1, 2)
    ca.plot_flag_rates(ca.flag_rates(rows), axes, "A title")
    assert fig._suptitle.get_text() == "A title"
    for ax in axes:
        assert len(ax.patches) == 3 * 2  # three bands with rows, two sides
    assert "50.00%" in _texts(axes[0]) and "none" in _texts(axes[0])  # a true zero says so
    assert [t.get_text() for t in axes[0].get_legend().get_texts()] == [
        METRO,
        ca.OUTSIDE_LEGEND,
    ]
    assert axes[0].get_ylabel() and axes[1].get_ylabel() == ""  # the scale is shared
    assert axes[1].get_legend() is None
    plt.close(fig)


def test_plot_flag_rates_skips_a_band_that_one_side_has_no_rows_in():
    rows = pd.DataFrame(
        {
            "n": [11, 60, 11],
            "pay_left": [0.0, 0.0, 0.0],
            "side": [METRO, METRO, OUTSIDE],
            "ccn": list("abc"),
        }
    )
    fig, axes = plt.subplots(1, 2)
    ca.plot_flag_rates(ca.flag_rates(rows), axes, "t")
    assert len(axes[0].patches) == 3  # metropolitan in both bands, outside in one
    assert axes[0].get_ylim()[1] > 0  # no flags at all still gives a usable axis
    plt.close(fig)


# ---------------------------------------------------------------- two signals (total, Medicare)


def test_hospital_levels_can_use_another_log_ratio_column():
    rows = pd.DataFrame(
        {"ccn": ["a", "a"], "pay_gap": [0.0, 0.0], "med_gap": [0.2, 0.4], "area": [METRO] * 2}
    )
    assert ca.hospital_levels(rows, "med_gap").loc["a", "h"] == pytest.approx(0.3)


def test_row_share_explained_can_use_another_log_ratio_column():
    rows = pd.DataFrame({"ccn": list("aabb"), "pay_gap": 0.0, "med_gap": [0.0, 2, 4, 6]})
    fit = pd.Series({"a": 1.0, "b": 5.0})
    assert ca.row_share_explained(rows, fit, "med_gap") == pytest.approx(0.8)


def test_flag_rates_and_standardised_ratio_can_use_another_adjusted_ratio_column():
    rows = _flag_rows().assign(med_left=lambda d: -d["pay_left"], pay_left=0.0)
    t = ca.flag_rates(rows, "med_left")
    assert t.loc[("11–20", METRO), "low"] == 1 and t.loc[("51+", OUTSIDE), "high"] == 1
    got = ca.standardised_ratio(rows, "low", "med_left")
    assert (got["observed"], got["expected"]) == (1, pytest.approx(0.5))


def test_plot_flag_rates_can_name_the_signal_and_leave_the_figure_title_alone():
    fig, axes = plt.subplots(1, 2)
    ca.plot_flag_rates(ca.flag_rates(_flag_rows()), axes, None, signal="Medicare payment")
    assert fig._suptitle is None
    assert axes[0].get_title().startswith("Medicare payment: high flags")
    assert axes[1].get_title().startswith("Medicare payment: low flags")
    plt.close(fig)


def test_headline_sets_the_figure_title_in_the_text_colour():
    fig, _ = plt.subplots()
    ca.headline(fig, "What the chart shows")
    assert fig._suptitle.get_text() == "What the chart shows"
    assert fig._suptitle.get_color() == ca.INK
    plt.close(fig)


def test_plot_drg_extremes_can_add_a_second_signal_as_its_own_marker_with_a_legend():
    gaps = pd.DataFrame(
        {"gap": np.log([0.7, 0.8, 0.9, 1.0]), "hospitals_outside": [6, 7, 8, 9]},
        index=["1", "2", "3", "4"],
    )
    other = pd.Series(np.log([0.9, 0.85, 0.95, 1.1]), index=["4", "3", "2", "1"])
    fig, ax = plt.subplots()
    ca.plot_drg_extremes(
        gaps, pd.Series(dtype=str), ax, "t", k=2, other=other, labels=("Total", "Medicare")
    )
    assert [t.get_text() for t in ax.get_legend().get_texts()] == ["Total", "Medicare"]
    second = ax.collections[-1].get_offsets()
    # Drawn on the same rows, in the order of the first signal: types 1, 2, 3, 4.
    assert np.allclose(second[:, 0], [1.1, 0.95, 0.85, 0.9])
    assert np.allclose(second[:, 1], ax.collections[-2].get_offsets()[:, 1])
    plt.close(fig)


# ---------------------------------------------------------------- after the UX and HCI reviews


def _contrast(hex_colour):
    def lum(c):
        c = c / 255
        return np.where(c <= 0.03928, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)

    rgb = np.array([int(hex_colour[i : i + 2], 16) for i in (1, 3, 5)])
    y = float(np.dot([0.2126, 0.7152, 0.0722], lum(rgb)))
    return 1.05 / (y + 0.05)


def test_area_colours_are_dark_enough_to_read_on_white_and_mean_one_thing():
    for a in (METRO, MICRO, SMALL):
        assert _contrast(ca.COLOURS[a]) >= 3
    assert ca.COLOURS[OUTSIDE] == ca.COLOURS[MICRO]  # orange = outside, when combined
    assert len({ca.COLOURS[a] for a in (METRO, MICRO, SMALL)}) == 3


def test_sentence_case_keeps_medical_abbreviations():
    assert ca.sentence_case("HEART FAILURE AND SHOCK WITH CC") == "Heart failure and shock with CC"
    assert ca.sentence_case("O.R. PROCEDURES WITHOUT CC/MCC") == "O.R. procedures without CC/MCC"
    assert ca.sentence_case("") == ""


def test_share_ratio_axis_gives_every_panel_the_same_range_and_one_label():
    fig, axes = plt.subplots(1, 2)
    ca._ratio_axis(axes[0], 0.7, 1.0, "x")
    ca._ratio_axis(axes[1], 0.8, 1.2, "x")
    ca.share_ratio_axis(axes, "One label", where="figure")
    assert axes[0].get_xlim() == pytest.approx((0.7, 1.2)) == axes[1].get_xlim()
    assert axes[0].get_xlabel() == axes[1].get_xlabel() == ""
    assert fig._supxlabel.get_text() == "One label"
    plt.close(fig)


def test_share_ratio_axis_can_label_only_the_bottom_panel():
    fig, axes = plt.subplots(2, 1)
    for ax, (lo, hi) in zip(axes, ((0.5, 2), (0.6, 3)), strict=True):
        ca._ratio_axis(ax, lo, hi, "x")
    ca.share_ratio_axis(axes, "Bottom label", where="bottom")
    assert axes[0].get_xlim() == pytest.approx((0.5, 3)) == axes[1].get_xlim()
    assert (axes[0].get_xlabel(), axes[1].get_xlabel()) == ("", "Bottom label")
    assert [t.get_text() for t in axes[0].get_xticklabels()][-1] == "3"
    plt.close(fig)


def test_plot_levels_clips_long_tails_with_a_count_and_skips_boxes_for_tiny_groups():
    values = pd.Series([0.8, 0.9, 1.0, 4.0, 10.5, *([1.0] * 10), 0.9, 0.95])
    groups = pd.Series([METRO] * 15 + [UNKNOWN] * 2)
    fig, ax = plt.subplots()
    ca.plot_levels(
        values, groups, ax, "t", "x", order=[METRO, UNKNOWN], clip=3, one_label="paid the same"
    )
    assert ax.get_xlim()[1] <= 3.3
    plotted = np.concatenate([c.get_offsets()[:, 0] for c in ax.collections])
    assert plotted.max() <= 3
    assert "2 beyond 3 (highest 10.5) →" in _texts(ax)
    assert len([p for p in ax.patches if isinstance(p, matplotlib.patches.Rectangle)]) == 1
    assert "paid the same" in _texts(ax)
    assert "middle 1.00" in _texts(ax) and not any("0.93" in t for t in _texts(ax))
    plt.close(fig)


def test_plot_gap_hist_shades_the_interval_and_labels_the_line_at_one():
    gaps = pd.Series(np.log([0.8, 0.85, 0.9, 0.9, 0.95, 1.02]))
    fig, ax = plt.subplots()
    ca.plot_gap_hist(gaps, ax, "t", overall=np.log(0.89), ci=(np.log(0.87), np.log(0.92)))
    ticks = [t.get_text() for t in ax.get_xticklabels()]
    assert "1\npaid the same" in ticks  # under the tick, clear of the bars
    ca.share_ratio_axis([ax], "x")
    assert "1\npaid the same" in [t.get_text() for t in ax.get_xticklabels()]  # survives sharing
    shaded = [p for p in ax.patches if p.get_gid() == "interval"]
    assert len(shaded) == 1
    plt.close(fig)


def test_plot_gap_hist_after_is_drawn_in_ink_with_its_interval_and_whether_it_includes_one():
    gaps = pd.Series(np.log([0.8, 0.85, 0.9]))
    fig, axes = plt.subplots(1, 2)
    for ax, ci_after, word in (
        (axes[0], (np.log(0.996), np.log(1.03)), "includes 1"),
        (axes[1], (np.log(1.038), np.log(1.077)), "excludes 1"),
    ):
        ca.plot_gap_hist(
            gaps,
            ax,
            "t",
            np.log(0.85),
            after=gaps + 0.1,
            overall_after=float(np.mean(ci_after)),
            ci_after=ci_after,
            legend=ax is axes[0],
            xlabel=None,
        )
        assert any(word in t for t in _texts(ax))
        assert ax.get_xlabel() == ""
    assert any("(95% interval 1.00 to 1.03, includes 1)" in t for t in _texts(axes[0]))
    assert axes[1].get_legend() is None
    outline = [p for p in axes[0].patches if p.get_fill() is False]
    assert matplotlib.colors.to_hex(outline[0].get_edgecolor()) == ca.INK
    plt.close(fig)


def test_plot_drg_extremes_pairs_the_two_markers_and_lightens_small_groups():
    gaps = pd.DataFrame(
        {"gap": np.log([0.7, 0.8, 0.9, 1.0]), "hospitals_outside": [6, 17, 8, 19]},
        index=["1", "2", "3", "4"],
    )
    other = pd.Series(np.log([0.75, 0.85, 0.95, 0.98]), index=["1", "2", "3", "4"])
    names = pd.Series({"1": "HEART FAILURE WITH MCC"})
    fig, ax = plt.subplots()
    ca.plot_drg_extremes(
        gaps,
        names,
        ax,
        "t",
        k=2,
        other=other,
        labels=("Total", "Medicare"),
        overall=(np.log(0.89), np.log(0.94)),
    )
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels[0].startswith("DRG 1 Heart failure with MCC")
    first, second = ax.collections[-2], ax.collections[-1]
    assert first.get_sizes()[0] >= second.get_sizes()[0]  # the ranked signal is not smaller
    assert first.get_zorder() > second.get_zorder()  # and is never hidden
    assert "0.75" in [t.get_text().strip() for t in ax.texts]  # Medicare values written too
    # Rows with fewer than 10 hospitals outside are drawn lighter.
    alphas = first.get_alpha() if first.get_alpha() is not None else first.get_facecolors()[:, 3]
    assert np.asarray(alphas)[0] < 1 and np.asarray(alphas)[1] == 1
    assert any("fewer than 10 hospitals" in t for t in _texts(ax))
    legend = ax.get_legend()
    assert legend.get_bbox_to_anchor().y0 < ax.get_window_extent().y0  # below, clear of labels
    dot = legend.legend_handles[0]
    assert matplotlib.colors.to_rgba(dot.get_markerfacecolor()) == matplotlib.colors.to_rgba(
        ca.INK
    )  # the key is never drawn faded, even when the first row is
    xs = sorted(round(line.get_xdata()[0], 2) for line in ax.lines if len(line.get_xdata()) == 2)
    assert 0.89 in xs and 0.94 in xs  # faint lines at each signal's overall ratio
    plt.close(fig)


def test_plot_flag_grid_shares_one_scale_and_puts_seen_against_expected_in_each_title():
    rows = _flag_rows().assign(med_left=lambda d: d["pay_left"] / 2)
    tables = {
        "Total payment": ca.flag_rates(rows),
        "Medicare payment": ca.flag_rates(rows, "med_left"),
    }
    ratios = {
        (sig, f): {"observed": 1, "expected": 0.5, "ratio": 2.0, "lo": 0.5, "hi": 3.0}
        for sig in tables
        for f in ("high", "low")
    }
    fig, axes = plt.subplots(2, 2)
    ca.plot_flag_grid(tables, ratios, axes, "A title")
    assert fig._suptitle.get_text() == "A title"
    tops = {ax.get_ylim()[1] for ax in axes.ravel()}
    assert len(tops) == 1  # every panel on the same scale
    title = axes[0, 0].get_title()
    assert title.startswith("Total payment: high flags")
    assert "outside: 1 seen, 0.5 expected → 2.00 (95% interval 0.50 to 3.00)" in title
    assert axes[1, 0].get_legend() is None and axes[0, 0].get_legend() is not None
    plt.close(fig)


def test_plot_area_effects_uses_thick_interval_lines_and_says_with_the_same_factors():
    effects = pd.DataFrame(
        {
            "step": ["A", "A"],
            "area": [MICRO, SMALL],
            "ratio": [0.9, 1.0],
            "lo": [0.8, 0.9],
            "hi": [1.0, 1.1],
        }
    )
    fig, ax = plt.subplots()
    ca.plot_area_effects(effects, ax, "t")
    assert "with the same factors" in ax.get_xlabel()
    widths = [lc.get_linewidth()[0] for lc in ax.collections]
    assert min(widths) >= 2.5
    plt.close(fig)


def test_plot_gap_hist_can_leave_the_line_at_one_unlabelled():
    fig, ax = plt.subplots()
    ca.plot_gap_hist(pd.Series(np.log([0.8, 0.9])), ax, "t", np.log(0.85), one_label=None)
    assert not any("paid the same" in t.get_text() for t in ax.get_xticklabels())
    plt.close(fig)


def test_plot_drg_extremes_has_no_small_group_note_when_every_row_has_enough_hospitals():
    gaps = pd.DataFrame(
        {"gap": np.log([0.7, 0.8, 0.9, 1.0]), "hospitals_outside": [10, 17, 18, 19]},
        index=["1", "2", "3", "4"],
    )
    fig, ax = plt.subplots()
    ca.plot_drg_extremes(gaps, pd.Series(dtype=str), ax, "t", k=2)
    assert not any("fewer than" in t for t in _texts(ax))
    plt.close(fig)


def test_plot_drg_extremes_light_rows_keep_readable_values_and_reference_lines_differ():
    gaps = pd.DataFrame(
        {"gap": np.log([0.7, 0.8, 0.9, 1.0]), "hospitals_outside": [6, 17, 8, 19]},
        index=["1", "2", "3", "4"],
    )
    other = pd.Series(np.log([0.75, 0.85, 0.95, 0.98]), index=gaps.index)
    fig, ax = plt.subplots()
    ca.plot_drg_extremes(
        gaps,
        pd.Series(dtype=str),
        ax,
        "t",
        k=2,
        other=other,
        labels=("Total", "Medicare"),
        overall=(np.log(0.89), np.log(0.94)),
    )
    values = [t for t in ax.texts if t.get_text().strip() in {"0.70", "0.75"}]
    assert values and all(t.get_alpha() >= 0.6 for t in values)  # light row, still readable
    ref = {round(line.get_xdata()[0], 2): line for line in ax.lines}
    total, medicare, one = ref[0.89], ref[0.94], ref[1.0]
    styles = {
        (line.get_linestyle(), line.get_linewidth(), matplotlib.colors.to_hex(line.get_color()))
        for line in (total, medicare, one)
    }
    assert len(styles) == 3  # three lines that can be told apart
    plt.close(fig)
