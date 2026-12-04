"""Tests for the state helpers used in notebook 09: does a hospital's state explain its payments?"""

import numpy as np
import pandas as pd
import pytest

from hospital_analysis import cms_factors as cf
from hospital_analysis import peer_check as pc
from hospital_analysis import state_check as sc

# ---------------------------------------------------------------- reading the Impact File

IMPACT_TEXT = (
    "FY 2025 IPPS Impact File (title line)\n"
    "Provider Number\tName\tFY 2025 Wage Index\tTCHOP\tDSHOPP\tCost of Living Adjustment\t"
    "Provider Type\tMDH Flag, CAA 2024\tLow-Volume Hospital Payment Adjustment, CAA 2024\n"
    "010001 \tA NAME\t0.8\t0.1\t\t1\t16\t\t1.2\n"
    "020001\tB NAME\t1.25\t\t0.2\t1.25\t0\tY\t\n"
    "\t\t\t\t\t\t\t\t\n"
)


@pytest.fixture
def impact(tmp_path):
    path = tmp_path / "impact.txt"
    path.write_text(IMPACT_TEXT, encoding="latin-1")
    return sc.read_impact(path)


def test_read_impact_keeps_named_columns_only_and_never_the_name(impact):
    assert list(impact.index) == ["010001", "020001"]  # spaces trimmed, blank row dropped
    assert "Name" not in impact.columns
    assert set(impact.columns) == set(sc.IMPACT_COLUMNS.values()) - {"ccn"}
    assert impact.loc["010001", "wi"] == 0.8
    assert np.isnan(impact.loc["010001", "dsh"])
    assert impact.loc["020001", "ptype"] == "0"


def test_policy_terms_are_logs_and_a_blank_add_on_is_none(impact):
    got = sc.policy_terms(impact)
    assert list(got.columns) == list(sc.POLICY)
    assert got.loc["010001"].tolist() == pytest.approx([np.log(0.8), np.log1p(0.1), 0, 0])
    assert got.loc["020001"].tolist() == pytest.approx(
        [np.log(1.25), 0, np.log1p(0.2), np.log(1.25)]
    )


def test_cms_terms_are_the_four_policy_terms_then_the_three_rural_rules(impact):
    got = sc.cms_terms(impact)
    assert list(got.columns) == [*sc.POLICY, *cf.RURAL]
    pd.testing.assert_frame_equal(got[list(sc.POLICY)], sc.policy_terms(impact))
    rural = cf.rural_terms(impact["ptype"], impact["mdh"], impact["lv"])
    pd.testing.assert_frame_equal(got[list(cf.RURAL)], rural)
    assert sc.STATUS == cf.RURAL


def test_status_terms_flag_sole_community_and_mdh_and_log_low_volume(impact):
    got = sc.status_terms(impact)
    assert list(got.columns) == list(sc.STATUS)
    assert got.loc["010001"].tolist() == pytest.approx([1, 0, np.log(1.2)])
    assert got.loc["020001"].tolist() == pytest.approx([0, 1, 0])  # blank low-volume = none


# ---------------------------------------------------------------- hospitals and states


def rows_fixture():
    return pd.DataFrame(
        {
            "ccn": ["a", "a", "b", "b", "b", "c"],
            "state": ["X", "X", "X", "X", "X", "Y"],
            "drg": ["1", "2", "1", "2", "3", "1"],
            "pay_gap": [0.1, 0.3, -0.2, 0.0, 0.2, 0.5],
        }
    )


def test_hospital_levels_gives_each_hospital_its_state_mean_gap_and_rows():
    got = sc.hospital_levels(rows_fixture())
    assert list(got.index) == ["a", "b", "c"]
    assert got["state"].tolist() == ["X", "X", "Y"]
    assert got["h"].tolist() == pytest.approx([0.2, 0.0, 0.5])
    assert got["rows"].tolist() == [2, 3, 1]


def test_hospital_levels_refuses_a_hospital_in_two_states():
    rows = rows_fixture()
    rows.loc[1, "state"] = "Y"
    with pytest.raises(ValueError, match="more than one state"):
        sc.hospital_levels(rows)


def test_state_counts_shows_every_state_and_marks_maryland_left_out():
    main = pd.DataFrame(
        {
            "ccn": ["a", "a", "b", "m", "m", "z"],
            "state": ["X", "X", "X", "MD", "MD", "Y"],
        }
    )
    rows = pd.DataFrame({"ccn": ["a", "a", "b"], "state": ["X", "X", "X"]})
    got = sc.state_counts(main, rows)
    assert got.loc["X"].tolist() == [2, 3, 2, 3, "analysed"]
    assert got.loc["MD"].tolist() == [1, 2, 0, 0, "left out: sets its own rates"]
    assert got.loc["Y"].tolist() == [1, 1, 0, 0, "no hospital passed the minimums"]
    assert list(got.columns) == [
        "hospitals in file",
        "rows in file",
        "hospitals analysed",
        "rows analysed",
        "status",
    ]
    assert got.index[0] == "X"  # most analysed hospitals first


def test_indicators_have_one_column_per_state_but_the_reference():
    got = sc.indicators(pd.Series(["B", "A", "C", "B"], index=list("wxyz")))
    assert list(got.columns) == ["B", "C"]  # "A" (first alphabetically) is the reference
    assert got.loc["w"].tolist() == [1.0, 0.0]
    assert got.loc["x"].tolist() == [0.0, 0.0]
    assert list(got.index) == list("wxyz")


# ---------------------------------------------------------------- fitting


def test_fit_recovers_a_straight_line_and_reports_r_squared():
    x = pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]})
    y = pd.Series([1.0, 3.0, 5.0, 7.0])
    got = sc.fit(y, x)
    assert got["coef"].tolist() == pytest.approx([1.0, 2.0])
    assert got["r2"] == pytest.approx(1.0)
    assert got["adj_r2"] == pytest.approx(1.0)
    assert got["terms"] == 1


def test_adjusted_r_squared_charges_for_each_extra_term():
    rng = np.random.default_rng(0)
    x = pd.DataFrame(rng.normal(size=(40, 3)), columns=list("abc"))
    y = pd.Series(x["a"] + rng.normal(size=40))
    got = sc.fit(y, x)
    assert got["adj_r2"] == pytest.approx(1 - (1 - got["r2"]) * 39 / 36)
    assert got["adj_r2"] < got["r2"]


def test_fit_with_no_columns_is_just_the_average():
    y = pd.Series([1.0, 2.0, 6.0])
    got = sc.fit(y, pd.DataFrame(index=y.index))
    assert got["fitted"].tolist() == pytest.approx([3.0, 3.0, 3.0])
    assert got["r2"] == pytest.approx(0.0)


def test_r_squared_compares_with_the_average():
    y = np.array([1.0, 2.0, 3.0])
    assert sc.r_squared(y, np.array([2.0, 2.0, 2.0])) == pytest.approx(0.0)
    assert sc.r_squared(y, y) == pytest.approx(1.0)
    assert sc.r_squared(y, np.array([3.0, 2.0, 1.0])) < 0


def test_cv_fitted_never_lets_a_hospital_predict_itself():
    # Pure noise: the in-sample fit finds something, out-of-sample it finds nothing.
    rng = np.random.default_rng(1)
    x = pd.DataFrame(rng.normal(size=(200, 20)))
    y = pd.Series(rng.normal(size=200))
    pred = sc.cv_fitted(y, x, folds=10, seed=3)
    assert sc.fit(y, x)["r2"] > 0.05
    assert sc.r_squared(y.to_numpy(), pred) < 0
    assert np.array_equal(pred, sc.cv_fitted(y, x, folds=10, seed=3))  # same seed, same answer


def test_cv_fitted_matches_a_perfect_line():
    x = pd.DataFrame({"x": np.arange(30.0)})
    y = 2 + 0.5 * x["x"]
    assert sc.cv_fitted(y, x, folds=5) == pytest.approx(y.to_numpy())


def test_row_share_gives_each_row_its_hospitals_fitted_value():
    rows = rows_fixture()
    means = rows.groupby("ccn")["pay_gap"].mean()
    between = rows.groupby("ccn")["pay_gap"].transform("mean").var(ddof=0)
    assert sc.row_share(rows, means) == pytest.approx(between / rows["pay_gap"].var(ddof=0))
    zero = pd.Series(rows["pay_gap"].mean(), index=means.index)
    assert sc.row_share(rows, zero) == pytest.approx(0.0)


def test_compare_models_reports_in_and_out_of_sample_for_each_design():
    rng = np.random.default_rng(2)
    ccn = [f"h{i}" for i in range(60)]
    signal = pd.Series(rng.normal(size=60), index=ccn)
    noise = pd.DataFrame(rng.normal(size=(60, 15)), index=ccn)
    rows = pd.DataFrame(
        {
            "ccn": np.repeat(ccn, 3),
            "pay_gap": np.repeat(signal.to_numpy(), 3) + rng.normal(0, 0.3, 180),
        }
    )
    hosp = sc.hospital_levels(rows.assign(state="X"))
    designs = {"signal": signal.to_frame("s"), "signal + noise": signal.to_frame("s").join(noise)}
    got = sc.compare_models(hosp, rows, designs, folds=5)
    assert list(got.index) == ["signal", "signal + noise"]
    assert got.loc["signal + noise", "terms"] == 16
    # Noise always raises the in-sample R-squared, but not the honest ones.
    assert got.loc["signal + noise", "r2"] >= got.loc["signal", "r2"]
    assert got.loc["signal + noise", "cv_r2"] < got.loc["signal", "cv_r2"]
    assert got.loc["signal + noise", "adj_r2"] < got.loc["signal + noise", "r2"]
    for col in ("row_share", "cv_row_share"):
        assert 0 < got.loc["signal", col] < 1


# ---------------------------------------------------------------- between states, and chance


def test_between_share_is_the_share_of_spread_between_group_averages():
    values = pd.Series([1.0, 3.0, 5.0, 7.0])
    assert sc.between_share(values, pd.Series(list("aabb"))) == pytest.approx(16 / 20)
    assert sc.between_share(values, pd.Series(list("abab"))) == pytest.approx(4 / 20)


def test_chance_test_finds_a_real_group_difference_and_not_a_fake_one():
    rng = np.random.default_rng(4)
    groups = pd.Series(np.repeat(list("abcdefghij"), 20))
    real = pd.Series(np.repeat(rng.normal(size=10), 20) + rng.normal(size=200))
    fake = pd.Series(np.random.default_rng(12).normal(size=200))  # no group difference
    got = sc.chance_test(real, groups, draws=199, seed=5)
    assert got["observed"] > got["chance 95%"]
    assert got["p"] == pytest.approx(1 / 200)
    assert sc.chance_test(fake, groups, draws=199, seed=5)["p"] > 0.05
    assert set(got) == {"observed", "chance middle", "chance 95%", "p"}


def test_chance_range_widens_for_smaller_states():
    rng = np.random.default_rng(6)
    num = pd.Series(rng.normal(size=500))
    got = sc.chance_range(num, pd.Series(1.0, index=num.index), [5, 50], draws=500, seed=7)
    assert list(got.index) == [5, 50]
    assert (got["low"] < got["middle"]).all() and (got["middle"] < got["high"]).all()
    width = got["high"] - got["low"]
    assert width[5] > 2.5 * width[50]  # about sqrt(10) wider


def test_chance_range_uses_ratio_of_sums_for_rates():
    num = pd.Series([1.0, 0.0, 0.0, 0.0])
    den = pd.Series([1.0, 1.0, 1.0, 1.0])
    got = sc.chance_range(num, den, [4], draws=10, seed=0)
    assert got.loc[4].tolist() == pytest.approx([0.25, 0.25, 0.25])  # every draw is everyone


def test_state_table_marks_states_outside_their_chance_range():
    groups = pd.Series(["big"] * 40 + ["odd"] * 5 + ["mid"] * 5)
    num = pd.Series([0.0] * 40 + [5.0] * 5 + [0.0] * 5)
    got = sc.state_table(num, pd.Series(1.0, index=num.index), groups, draws=300, seed=1)
    assert got.loc["odd", "where"] == "above"
    assert got.loc["mid", "where"] == "within"
    assert got.loc["odd", "hospitals"] == 5
    assert got.loc["odd", "value"] == pytest.approx(5.0)
    assert list(got.index) == got["value"].sort_values().index.tolist()  # sorted low to high
    low = sc.state_table(-num, pd.Series(1.0, index=num.index), groups, draws=300, seed=1)
    assert low.loc["odd", "where"] == "below"


def test_overlap_measures_how_much_of_the_state_gap_the_expected_level_carries():
    groups = pd.Series(list("aabb"))
    h = pd.Series([1.0, 1.2, 3.0, 3.2])
    expected = pd.Series([1.5, 1.5, 2.5, 2.5])  # carries half of the 2-point state gap
    got = sc.overlap(h, expected, groups)
    assert got["between, payment level"] == pytest.approx(1.0)  # variance of 1.1 and 3.1
    assert got["between, after CMS"] == pytest.approx(0.25)
    assert got["carried by CMS"] == pytest.approx(0.75)


def test_factor_between_shares_one_number_per_column():
    groups = pd.Series(list("aabb"))
    x = pd.DataFrame({"state-wide": [1.0, 1.0, 2.0, 2.0], "within": [1.0, 2.0, 1.0, 2.0]})
    got = sc.factor_between_shares(x, groups)
    assert got.to_dict() == pytest.approx({"state-wide": 1.0, "within": 0.0})


def test_factor_between_shares_treats_a_constant_column_as_zero():
    got = sc.factor_between_shares(pd.DataFrame({"c": [1.0, 1.0]}), pd.Series(["a", "b"]))
    assert got["c"] == 0.0


# ---------------------------------------------------------------- flags


def test_left_after_shift_shows_a_hospital_wide_shift_cancels():
    rows = rows_fixture().iloc[:5]  # hospitals with at least two rows
    plain = sc.left_after_shift(rows, pd.Series(0.0, index=rows.index))
    shifted = sc.left_after_shift(rows, rows["state"].map({"X": 0.7}))
    assert shifted.to_numpy() == pytest.approx(plain.to_numpy())
    # And plain is the gap minus the median of the hospital's OTHER gaps.
    assert plain.iloc[0] == pytest.approx(0.1 - 0.3)
    assert plain.iloc[2] == pytest.approx(-0.2 - 0.1)


def test_flag_counts_per_hospital_with_zeros_for_hospitals_without_flags():
    signal = pd.DataFrame(
        {"side": ["high", "low", "high"]},
        index=pd.MultiIndex.from_tuples([("a", "1"), ("a", "2"), ("b", "1")], names=["ccn", "drg"]),
    )
    got = sc.flag_counts(signal, pd.Index(["a", "b", "c"]))
    assert got.loc["a"].tolist() == [1, 1, 2]
    assert got.loc["c"].tolist() == [0, 0, 0]
    assert list(got.columns) == ["high", "low", "flagged"]


def test_top_share_is_the_share_of_a_states_flags_at_its_most_flagged_hospital():
    flagged = pd.Series([6, 2, 2, 0, 0], index=list("abcde"))
    groups = pd.Series(["X", "X", "X", "Y", "Y"], index=list("abcde"))
    got = sc.top_share(flagged, groups)
    assert got["X"] == pytest.approx(0.6)
    assert np.isnan(got["Y"])  # no flags, so no share


def test_share_positive_is_the_share_of_each_states_hospitals_above_zero():
    values = pd.Series([0.2, 0.1, -0.1, 0.3])
    groups = pd.Series(["X", "X", "Y", "Y"])
    assert sc.share_positive(values, groups, min_hospitals=1).to_dict() == {"X": 1.0, "Y": 0.5}


def test_in_state_peer_share_counts_rows_with_enough_same_state_hospitals():
    rows = pd.DataFrame(
        {
            "ccn": ["a", "b", "c", "a", "d"],
            "state": ["X", "X", "X", "X", "Y"],
            "drg": ["1", "1", "1", "2", "1"],
        }
    )
    # Type of stay 1 in state X has 3 hospitals; the others have 1.
    assert sc.in_state_peer_share(rows, minimum=3) == pytest.approx(3 / 5)
    assert sc.in_state_peer_share(rows, minimum=4) == 0.0


def test_flag_summary_gives_each_state_its_flags_rate_and_concentration():
    counts = pd.DataFrame(
        {"high": [5, 1, 0, 0], "low": [1, 1, 0, 0], "flagged": [6, 2, 0, 0]},
        index=list("abcd"),
    )
    rows = pd.Series([100, 100, 50, 50], index=list("abcd"))
    groups = pd.Series(["X", "X", "Y", "Y"], index=list("abcd"))
    got = sc.flag_summary(counts, rows, groups, min_hospitals=1, min_flags=1)
    assert got.loc["X"].tolist() == pytest.approx([2, 200, 6, 2, 8, 0.04, 2, 6 / 8])
    assert got.loc["Y", "flagged"] == 0 and np.isnan(got.loc["Y", "top hospital share"])
    assert list(got.columns) == [
        "hospitals",
        "rows",
        "high",
        "low",
        "flagged",
        "rate",
        "hospitals flagged",
        "top hospital share",
    ]


# ---------------------------------------------------------------- two measures


def main_fixture():
    rng = np.random.default_rng(8)
    ccn = np.repeat([f"h{i}" for i in range(6)], 3)
    return pd.DataFrame(
        {
            "ccn": ccn,
            "state": np.repeat(["X", "X", "X", "Y", "Y", "MD"], 3),
            "drg": np.tile(["1", "2", "3"], 6),
            "n": 20,
            "pay": rng.uniform(5_000, 9_000, 18),
            "medicare": rng.uniform(3_000, 7_000, 18),
        }
    )


def test_measure_rows_runs_the_peer_comparison_on_the_chosen_payment():
    main = main_fixture()
    kw = {"min_hospitals": 2, "min_rows": 2}
    got = sc.measure_rows(main, (), "medicare", **kw)
    want = pc.compare_peers(main.assign(pay=main["medicare"]), (), "weighted", **kw)
    assert got["pay_gap"].to_numpy() == pytest.approx(want["pay_gap"].to_numpy())
    assert "MD" not in set(got["state"])
    total = sc.measure_rows(main, (), "pay", **kw)
    assert total["pay_gap"].to_numpy() == pytest.approx(
        pc.compare_peers(main, (), "weighted", **kw)["pay_gap"].to_numpy()
    )


def test_measure_signal_runs_the_rule_on_the_chosen_payment():
    main = main_fixture()
    main.loc[0, "medicare"] = 60_000  # far above its peers on Medicare payment only
    kw = {"min_hospitals": 2, "min_rows": 2}
    got = sc.measure_signal(main, (), "medicare", "median only", **kw)
    want = pc.draft_signal(main.assign(pay=main["medicare"]), (), "median only", **kw)
    assert got.equals(want)
    assert ("h0", "1") in got.index


def test_measure_rows_refuses_an_unknown_payment_column():
    with pytest.raises(ValueError, match="pay or medicare"):
        sc.measure_rows(main_fixture(), (), "charge")


def test_rows_control_is_the_log_of_each_hospitals_number_of_rows():
    hosp = pd.DataFrame({"rows": [10, 100]}, index=["a", "b"])
    got = sc.rows_control(hosp)
    assert list(got.columns) == ["Rows per hospital (log)"]
    assert got["Rows per hospital (log)"].tolist() == pytest.approx([np.log(10), np.log(100)])


def test_state_signal_needs_both_outside_chance_and_a_material_gap():
    table = pd.DataFrame(
        {
            "value": [np.log(1.5), np.log(1.1), np.log(0.75), np.log(1.4)],
            "where": ["above", "above", "below", "within"],
        },
        index=["WY", "GA", "VT", "AK"],
    )
    assert list(sc.state_signal(table, ratio=1.25)) == ["WY", "VT"]
    assert list(sc.state_signal(table, ratio=1.05)) == ["WY", "GA", "VT"]


# ---------------------------------------------------------------- after the reviews


def test_flag_summary_hides_the_top_hospital_share_for_small_states_or_few_flags():
    counts = pd.DataFrame(
        {"high": [5, 1, 9, 3], "low": [1, 1, 3, 0], "flagged": [6, 2, 12, 3]},
        index=list("abcd"),
    )
    rows = pd.Series(100, index=list("abcd"))
    groups = pd.Series(["X", "X", "Y", "Y"], index=list("abcd"))
    got = sc.flag_summary(counts, rows, groups, min_hospitals=2, min_flags=10)
    assert np.isnan(got.loc["X", "top hospital share"])  # only 8 flags
    assert got.loc["Y", "top hospital share"] == pytest.approx(12 / 15)
    small = sc.flag_summary(counts, rows, groups, min_hospitals=3, min_flags=1)
    assert small["top hospital share"].isna().all()  # every state has fewer than 3 hospitals


def test_top_share_can_cover_the_k_most_flagged_hospitals():
    flagged = pd.Series([6, 2, 1, 1], index=list("abcd"))
    groups = pd.Series("X", index=list("abcd"))
    assert sc.top_share(flagged, groups, k=2)["X"] == pytest.approx(0.8)


def test_share_positive_hides_a_split_in_a_small_state_but_not_all_or_none():
    values = pd.Series([0.1, 0.2, -0.1, 0.3, 0.2, -0.1, -0.2])
    groups = pd.Series(["all", "all", "split", "split", "big", "big", "big"])
    got = sc.share_positive(values, groups, min_hospitals=3)
    assert got["all"] == 1.0  # all of them: a statement about the whole group
    assert np.isnan(got["split"])  # 1 of 2 would point at single hospitals
    assert got["big"] == pytest.approx(1 / 3)  # big enough to show


def test_centred_puts_a_state_table_on_its_typical_random_set():
    table = pd.DataFrame({"value": [0.1, -0.2], "middle": [-0.05, -0.07]}, index=["a", "b"])
    got = sc.centred(table)
    assert got.to_dict() == pytest.approx({"a": 0.16, "b": -0.14})


def test_point_gain_subtracts_the_rounded_percentages_so_labels_add_up():
    assert sc.point_gain(0.6124, 0.6357) == pytest.approx(2.4)  # 63.6 - 61.2, not 2.33
    assert sc.point_gain(0.612, 0.635) == pytest.approx(2.3)  # 63.5 - 61.2
    assert sc.point_gain(0.5913, 0.6231) == pytest.approx(3.2)


def test_national_rate_is_all_flags_over_all_rows():
    assert sc.national_rate(pd.Series([3, 1]), pd.Series([100, 300])) == pytest.approx(0.01)


def test_without_in_state_peers_reports_the_share_and_where_it_falls():
    rows = pd.DataFrame(
        {
            "ccn": ["a", "b", "c", "a", "d", "e"],
            "state": ["X", "X", "X", "X", "Y", "Y"],
            "drg": ["1", "1", "1", "2", "1", "1"],
        }
    )
    hospitals = pd.Series({"X": 3, "Y": 2})
    got = sc.without_in_state_peers(rows, hospitals, minimum=3)
    assert got["share of rows"] == pytest.approx(3 / 6)
    assert got["share of them in small states"] == pytest.approx(2 / 3)  # Y has under 3


def test_moves_away_lists_states_whose_after_value_is_further_from_typical():
    before = pd.Series({"WY": 0.2, "CA": 0.3, "VT": -0.3})
    after = pd.Series({"WY": 0.4, "CA": 0.01, "VT": -0.15})
    assert list(sc.moves_away(before, after)) == ["WY"]


def test_flag_summary_hides_how_many_hospitals_are_flagged_in_small_states():
    counts = pd.DataFrame(
        {"high": [5, 1, 0, 2, 2, 2], "low": [0, 0, 0, 0, 0, 0], "flagged": [5, 1, 0, 2, 2, 2]},
        index=list("abcdef"),
    )
    rows = pd.Series(100, index=list("abcdef"))
    groups = pd.Series(["X", "X", "X", "Y", "Y", "Y"], index=list("abcdef"))
    got = sc.flag_summary(counts, rows, groups, min_hospitals=3, min_flags=1)
    assert got.loc["X", "hospitals flagged"] == 2  # 3 hospitals: big enough here
    small = sc.flag_summary(counts, rows, groups, min_hospitals=4, min_flags=1)
    assert small["hospitals flagged"].isna().all()  # "2 of 3" would split a small state
