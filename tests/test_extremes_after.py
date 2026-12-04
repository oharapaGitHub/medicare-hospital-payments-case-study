"""Tests for judging extreme rows AFTER allowing for each hospital's expected level (notebook 08).

Every test uses small made-up data. CCN [CMS Certification Number] values here are invented."""

from math import log

import numpy as np
import pandas as pd
import pytest

from hospital_analysis import cms_factors as cf
from hospital_analysis import extremes_after as ea
from hospital_analysis import peer_check as pc

# ---------------------------------------------------------------- made-up data


def toy_rows():
    """Two types of stay at six hospitals. Hospital H1 is paid about twice as much as everyone
    else on every row (a hospital-wide level); hospital H6 has one row far above the rest."""
    rows = []
    for drg, base in (("A", 1000.0), ("B", 5000.0)):
        for h, mult in zip(
            ("H1", "H2", "H3", "H4", "H5", "H6"), (2.0, 1.0, 1.02, 0.98, 1.01, 1.0), strict=True
        ):
            rows.append({"ccn": h, "state": "XX", "drg": drg, "n": 20, "pay": base * mult})
    d = pd.DataFrame(rows)
    d.loc[(d["ccn"] == "H6") & (d["drg"] == "B"), "pay"] = 5000.0 * 3.0
    return d


def five_types():
    """toy_rows() repeated for ten types of stay (A0, B0, ... A4, B4)."""
    parts = []
    for i in range(5):
        t = toy_rows()
        t["drg"] = t["drg"] + str(i)
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def impact_text(rows):
    """A made-up Impact File: a title line, then a tab-separated header and rows. It has a Name
    column, which must never be read."""
    header = (
        "Provider Number\tName\tFY 2025 Wage Index\tTCHOP\tDSHOPP\tCost of Living Adjustment"
        "\tProvider Type\tMDH Flag, CAA 2024\tLow-Volume Hospital Payment Adjustment, CAA 2024"
    )
    lines = ["Made-up Impact File title\t\t\t\t\t\t\t\t", header]
    lines += ["\t".join(r) for r in rows]
    return "\n".join(lines) + "\n"


# ---------------------------------------------------------------- policy factors


def test_read_policy_factors_gives_the_seven_terms_of_the_expected_level(tmp_path):
    path = tmp_path / "impact.txt"
    path.write_text(
        impact_text(
            [
                ["010001", "Somewhere", "1.0", "0.1", "0.2", "1.0", "0", "", "1"],
                [" 010002 ", "Elsewhere", "1.5", "", "", "1.25", "16", "Y", "1.25"],
                ["", "", "", "", "", "", "", "", ""],  # a blank line at the end of the file
            ]
        ),
        encoding="latin-1",
    )
    f = ea.read_policy_factors(path)
    assert list(f.index) == ["010001", "010002"]
    assert list(f.columns) == list(ea.FACTORS)
    assert ea.FACTORS[4:] == cf.RURAL
    assert f.loc["010001"].tolist() == pytest.approx([0, log(1.1), log(1.2), 0, 0, 0, 0])
    # A blank add-on means no add-on: log(1 + 0) = 0. SCH and MDH are 0/1; low-volume is a log.
    assert f.loc["010002"].tolist() == pytest.approx([log(1.5), 0, 0, log(1.25), 1, 1, log(1.25)])


def test_read_policy_factors_never_reads_the_name_column(tmp_path, monkeypatch):
    path = tmp_path / "impact.txt"
    path.write_text(impact_text([["010001", "Secret", "1.0", "0", "0", "1.0", "0", "", "1"]]))
    seen = {}
    real = pd.read_csv

    def spy(*args, **kwargs):
        seen["usecols"] = kwargs.get("usecols")
        return real(*args, **kwargs)

    monkeypatch.setattr(ea.pd, "read_csv", spy)
    ea.read_policy_factors(path)
    assert "Name" not in seen["usecols"]


def test_fit_expected_level_recovers_a_known_line_and_predicts_for_every_hospital():
    rng = np.random.default_rng(0)
    factors = pd.DataFrame(
        rng.uniform(0, 0.4, (12, len(ea.FACTORS))),
        columns=list(ea.FACTORS),
        index=list("abcdefghijkl"),
    )
    truth = 0.1 + factors @ np.array([0.5, 1.0, 2.0, 1.2, 0.09, 0.1, 1.0])
    h = truth.drop("i")  # hospital i has factors but no level of its own
    fit = ea.fit_expected_level(h, factors)
    assert fit["r2"] == pytest.approx(1)
    assert fit["n"] == 11
    assert fit["level"]["i"] == pytest.approx(truth["i"])  # predicted from its factors
    assert fit["coef"]["intercept"] == pytest.approx(0.1)


def test_fit_expected_level_refuses_hospitals_without_factors():
    factors = pd.DataFrame({name: [0.0, 0.1, 0.3] for name in ea.FACTORS}, index=list("abc"))
    with pytest.raises(ValueError, match="no policy factors"):
        ea.fit_expected_level(pd.Series([0.1, 0.2], index=["a", "z"]), factors)


def test_row_share_explained_is_one_when_the_fit_is_every_row_exactly():
    gap = pd.Series([0.1, 0.1, -0.2, -0.2])
    hospital = pd.Series(["a", "a", "b", "b"])
    assert ea.row_share_explained(gap, hospital, pd.Series({"a": 0.1, "b": -0.2})) == 1
    # A fit of 0 everywhere explains nothing beyond the overall average.
    assert ea.row_share_explained(gap, hospital, pd.Series({"a": 0.0, "b": 0.0})) == 0


# ---------------------------------------------------------------- hospital levels


def test_distance_from_median_is_log_payment_minus_its_type_of_stays_median():
    d = toy_rows()
    r = ea.distance_from_median(d)
    h1a = d.index[(d["ccn"] == "H1") & (d["drg"] == "A")][0]
    median_a = np.median(np.log(d.loc[d["drg"] == "A", "pay"]))
    assert r[h1a] == pytest.approx(log(2000) - median_a)


def test_typical_level_uses_only_the_hospitals_other_rows():
    d = pd.DataFrame(
        {
            "ccn": ["X", "X", "X", "Y", "Y", "Y", "Z"],
            "drg": ["A", "B", "C", "A", "B", "C", "A"],
            "pay": [2.0, 2.0, 8.0, 1.0, 1.0, 1.0, 1.0],
        }
    )
    level = ea.typical_level(d)
    r = ea.distance_from_median(d)
    # X's row C: the median of X's OTHER rows (A and B), not including C itself.
    assert level[2] == pytest.approx(np.median(r[[0, 1]]))
    # A hospital with only one row has no other rows: its level is 0 (treated as typical).
    assert level[6] == 0


def test_centred_levels_puts_the_middle_hospital_at_zero_and_a_missing_hospital_there_too():
    hospital = pd.Series(["a", "a", "b", "c", "m"])
    level = pd.Series({"a": 0.5, "b": 0.1, "c": 0.0, "other": 9.0})
    got = ea.centred_levels(hospital, level)
    # The middle of a, b and c (the hospitals in the rows) is 0.1.
    assert got.tolist() == pytest.approx([0.4, 0.4, 0.0, -0.1, 0.0])


def test_row_levels_for_each_version():
    d = toy_rows()
    cms = pd.Series({"H1": log(2), "H2": 0, "H3": 0, "H4": 0, "H5": 0, "H6": 0})
    assert (ea.row_levels(d, "before") == 0).all()
    got = ea.row_levels(d, "cms", cms)
    assert got[d["ccn"] == "H1"].tolist() == pytest.approx([log(2), log(2)])
    assert ea.row_levels(d, "typical").equals(ea.typical_level(d))
    with pytest.raises(ValueError, match="CMS-expected"):
        ea.row_levels(d, "cms")
    with pytest.raises(ValueError, match="version"):
        ea.row_levels(d, "sideways")


# ---------------------------------------------------------------- extremes after


def test_before_matches_the_existing_rule_exactly():
    d = toy_rows()
    zero = pd.Series(0.0, index=d.index)
    assert np.allclose(ea.robust_distance_after(d, zero), pc.robust_distance(d), equal_nan=True)
    assert ea.extreme_side_after(d, zero).equals(pc.extreme_side(d))


def test_a_hospital_paid_more_across_the_board_is_extreme_before_but_not_after():
    d = toy_rows()
    before = ea.extreme_side_after(d, ea.row_levels(d, "before"))
    h1 = d["ccn"] == "H1"
    assert (before[h1] == "high").all()  # the Dublin-rent problem
    cms = pd.Series({"H1": log(2), "H2": 0, "H3": 0, "H4": 0, "H5": 0, "H6": 0})
    after = ea.extreme_side_after(d, ea.row_levels(d, "cms", cms))
    assert (after[h1] == "none").all()
    # H6's one far-out row is still extreme after allowing for its (ordinary) level.
    h6b = (d["ccn"] == "H6") & (d["drg"] == "B")
    assert after[h6b].item() == "high"


def test_extreme_side_after_refuses_a_cut_off_below_one():
    d = toy_rows()
    with pytest.raises(ValueError, match="k of at least 1"):
        ea.extreme_side_after(d, ea.row_levels(d, "before"), k=0.5)


def test_scaled_spread_shrinks_once_the_hospital_wide_level_is_removed():
    d = toy_rows()
    before = ea.scaled_spread(d, ea.row_levels(d, "before"))
    cms = pd.Series({"H1": log(2), "H2": 0, "H3": 0, "H4": 0, "H5": 0, "H6": 0})
    after = ea.scaled_spread(d, ea.row_levels(d, "cms", cms))
    assert list(before.index) == ["A", "B"]
    assert (after <= before).all()


# ---------------------------------------------------------------- the benchmark and rule B


def test_peer_level_without_gives_extreme_rows_no_weight():
    d = pd.DataFrame(
        {"drg": ["A"] * 4, "n": [10, 30, 20, 40], "pay": [100.0, 200.0, 300.0, 9000.0]}
    )
    extreme = pd.Series([False, False, False, True])
    got = ea.peer_level_without(d, extreme)
    assert got[0] == pytest.approx((200 * 30 + 300 * 20) / 50)
    assert got[3] == pytest.approx((100 * 10 + 200 * 30 + 300 * 20) / 60)  # still scored


def test_compare_without_before_reproduces_method_iv():
    d = five_types()
    want = pc.compare_peers(d, [], pc.NO_EXTREMES, min_hospitals=5, min_rows=5)
    got = ea.compare_without(d, [], "before", min_hospitals=5, min_rows=5)
    for col in ("ccn", "drg", "extreme"):
        assert got[col].equals(want[col]), col
    for col in ("pay_peers", "pay_gap", "pay_level", "pay_left", "pay_z"):
        assert np.allclose(got[col], want[col], equal_nan=True), col


def test_compare_without_after_puts_the_high_level_hospital_back_in_the_benchmark():
    d = five_types()
    cms = pd.Series({"H1": log(2), "H2": 0, "H3": 0, "H4": 0, "H5": 0, "H6": 0})
    before = ea.compare_without(d, [], "before", min_hospitals=5, min_rows=5)
    after = ea.compare_without(d, [], "cms", cms_level=cms, min_hospitals=5, min_rows=5)
    h2 = after["ccn"] == "H2"
    # H1 now counts in H2's benchmark, which therefore rises.
    assert (after.loc[h2, "pay_peers"] > before.loc[h2, "pay_peers"]).all()
    assert (after.loc[after["ccn"] == "H1", "extreme"] == "none").all()


def test_compare_without_refuses_tiny_minimums():
    with pytest.raises(ValueError, match="at least two"):
        ea.compare_without(toy_rows(), [], "before", min_hospitals=1)


def test_rule_b_fires_only_where_both_benchmarks_flag_the_same_way():
    keys = pd.MultiIndex.from_tuples([("a", "1"), ("a", "2"), ("b", "1"), ("b", "2")])
    frame = pd.DataFrame({"ccn": keys.get_level_values(0), "drg": keys.get_level_values(1)})
    median_run = frame.assign(pay_left=[log(2), log(2), -log(2), 0.0])
    without_run = frame.assign(pay_left=[log(2), 0.0, -log(2), log(2)])
    got = ea.rule_b(median_run, without_run)
    assert got.tolist() == ["high", "normal", "low", "normal"]
    assert ea.fired(got).tolist() == ["high", "low"]


# ---------------------------------------------------------------- concentration


def test_concentration_counts_rows_hospitals_and_the_share_at_the_top():
    hospital = pd.Series(["a"] * 4 + ["b"] * 4 + list("cdefghijkl"))
    extreme = pd.Series([True] * 4 + [True, False, False, False] + [False] * 10)
    c = ea.concentration(extreme, hospital)
    assert c["rows"] == 5
    assert c["hospitals"] == 2
    # The top 10% of the 2 hospitals on the list is 1 hospital (rounded up): a, with 4 of 5.
    assert c["top share of listed"] == pytest.approx(0.8)
    # The top 10% of all 12 hospitals is 2 hospitals (rounded up): a and b, with all 5.
    assert c["top share of all"] == pytest.approx(1.0)
    assert c["every row"] == 1  # hospital a
    assert c["half or more"] == 1  # hospital a (b has 1 of 4)
    assert c["half of list held by"] == 1


def test_concentration_of_an_empty_list_is_zero_not_an_error():
    c = ea.concentration(pd.Series([False, False]), pd.Series(["a", "b"]))
    assert c["rows"] == 0 and c["hospitals"] == 0
    assert c["top share of listed"] == 0 and c["top share of all"] == 0
    assert c["half of list held by"] == 0


def test_concentration_curve_starts_at_zero_and_ends_at_one():
    hospital = pd.Series(list("aaabbc"))
    extreme = pd.Series([True, True, True, True, False, False])
    curve = ea.concentration_curve(extreme, hospital)
    assert curve.iloc[0].tolist() == [0, 0]
    assert curve.iloc[-1].tolist() == [1, 1]
    assert curve["hospitals"].tolist() == pytest.approx([0, 1 / 3, 2 / 3, 1])
    assert curve["rows"].tolist() == pytest.approx([0, 0.75, 1, 1])


def test_random_top_share_is_low_when_rows_are_spread_evenly():
    hospital = pd.Series(np.repeat([f"h{i}" for i in range(100)], 10))
    share = ea.random_top_share(hospital, 100, reps=5, seed=1)
    assert 0.1 <= share < 0.3
    with pytest.raises(ValueError, match="more extreme rows"):
        ea.random_top_share(hospital, 2000)


# ---------------------------------------------------------------- overlap and moves


def test_overlap_counts_every_combination_of_lists():
    lists = {
        "P": pd.Index(["x", "y", "z"]),
        "Q": pd.Index(["y", "z", "w"]),
    }
    got = ea.overlap(lists)
    assert got.to_dict() == {"P and Q": 2, "P only": 1, "Q only": 1}


def test_compare_lists_needs_the_same_row_on_the_same_side():
    before = pd.Series(["high", "low", "high"], index=["r1", "r2", "r3"])
    after = pd.Series(["high", "high", "low"], index=["r1", "r2", "r4"])
    got = ea.compare_lists(before, after)
    assert got == {"both": 1, "only before": 2, "only after": 2}


def test_move_reasons_says_which_part_of_the_ratio_moved():
    idx = pd.MultiIndex.from_tuples([("a", "1"), ("b", "1")], names=["ccn", "drg"])
    before = pd.DataFrame(
        {"pay_peers": [100.0, 100.0], "pay_level": [0.0, 0.0], "pay_left": [log(1.6), log(1.6)]},
        index=idx,
    )
    after = pd.DataFrame(
        {
            "pay_peers": [120.0, 101.0],
            "pay_level": [0.0, log(1.2)],
            "pay_left": [log(1.6 / 1.2), log(1.6 / 1.21)],
        },
        index=idx,
    )
    sides_before = pd.Series(["high", "high"], index=idx)
    sides_after = pd.Series(["normal", "normal"], index=idx)
    got = ea.move_reasons(before, after, sides_before, sides_after)
    assert got.loc[("a", "1"), "reason"] == "peer level moved"
    assert got.loc[("b", "1"), "reason"] == "typical ratio moved"
    assert got.loc[("a", "1"), "status"] == "stops firing"
    assert got.loc[("a", "1"), "peer level change"] == pytest.approx(1.2)
    assert got.loc[("b", "1"), "typical ratio change"] == pytest.approx(1.2)
    assert got.loc[("a", "1"), "adjusted before"] == pytest.approx(1.6)


def test_move_reasons_marks_rows_that_start_firing_and_skips_rows_that_stay():
    idx = pd.MultiIndex.from_tuples([("a", "1"), ("b", "1")], names=["ccn", "drg"])
    run = pd.DataFrame({"pay_peers": [1.0, 1.0], "pay_level": [0.0, 0.0], "pay_left": [0.0, 0.0]})
    run.index = idx
    got = ea.move_reasons(
        run,
        run,
        pd.Series(["normal", "low"], index=idx),
        pd.Series(["low", "low"], index=idx),
    )
    assert list(got.index) == [("a", "1")]
    assert got["status"].item() == "starts firing"
    assert got["side"].item() == "low"


# ---------------------------------------------------------------- the data-quality log


def test_data_quality_entries_rebuild_q17_q19_and_q22():
    rows = pd.DataFrame(
        {
            "ccn": ["p", "p", "q", "q", "r"],
            "pay": [600.0, 120.0, 40.0, 100.0, 100.0],
            "charge": [500.0, 100.0, 1000.0, 1000.0, 50.0],
        }
    )
    national = pd.Series([100.0, 100.0, 100.0, 100.0, 100.0])
    got = ea.data_quality_entries(rows, national)
    assert got["Q19"].tolist() == [True, False, False, False, False]  # 5 times national or more
    assert got["Q22"].tolist() == [False, False, True, False, False]  # under half national
    # Q17: of the hospitals paid above charges on EVERY row (p and r; q is not), the one with the
    # most rows (p), as notebook 05 rebuilds it.
    assert got["Q17"].tolist() == [True, True, False, False, False]


def test_caught_counts_log_rows_on_the_expected_side():
    entry = pd.Series([True, True, True, False])
    side = pd.Series(["high", "low", "none", "high"])
    assert ea.caught(entry, side, "high") == 1
    assert ea.caught(entry, side, "low") == 1


# ---------------------------------------------------------------- examples


def test_one_type_of_stay_describes_the_top_row_without_dollars():
    d = toy_rows()
    side = pd.Series("none", index=d.index)
    top = d.loc[d["drg"] == "B", "pay"].idxmax()
    side[top] = "high"
    got = ea.one_type_of_stay(d, side, "B")
    assert got["hospitals"] == 6
    assert got["extreme rows"] == 1
    assert got["top is extreme"]
    assert got["top ÷ median"] == pytest.approx(15000 / np.median(d.loc[d["drg"] == "B", "pay"]))


def test_rounded_ratio_rounds_on_the_ratio_scale():
    assert ea.rounded_ratio(log(1.64)) == 1.6
    assert ea.rounded_ratio(log(1.64), places=2) == 1.64


# ---------------------------------------------------------------- hospital profiles


def test_hospital_profile_gives_middle_ratio_rows_and_extreme_share():
    run = pd.DataFrame(
        {
            "ccn": ["a", "a", "a", "b", "b"],
            "pay_gap": [log(2), log(2), log(4), 0.0, 0.0],
            "extreme": ["high", "none", "high", "none", "none"],
        }
    )
    got = ea.hospital_profile(run)
    assert got.loc["a", "middle ratio"] == pytest.approx(2)
    assert got.loc["a", "rows"] == 3
    assert got.loc["a", "extreme share"] == pytest.approx(2 / 3)
    assert got.loc["b", "extreme share"] == 0


def test_share_at_high_paid_uses_a_fixed_middle_ratio_for_every_version():
    extreme = pd.Series([True, True, True, False])
    hospital = pd.Series(["a", "a", "b", "b"])
    middle = pd.Series({"a": 1.6, "b": 1.0})
    assert ea.share_at_high_paid(extreme, hospital, middle) == pytest.approx(2 / 3)
    assert ea.share_at_high_paid(pd.Series([False] * 4), hospital, middle) == 0


def test_peer_level_change_is_the_median_ratio_per_type_of_stay():
    before = pd.DataFrame({"drg": ["A", "A", "B"], "pay_peers": [100.0, 100.0, 50.0]})
    after = pd.DataFrame({"drg": ["A", "A", "B"], "pay_peers": [90.0, 110.0, 60.0]})
    got = ea.peer_level_change(before, after)
    assert got["A"] == pytest.approx(np.exp(np.median(np.log([0.9, 1.1]))))
    assert got["B"] == pytest.approx(1.2)


def test_cut_off_multiple_turns_the_ruler_into_a_payment_multiple():
    spread = pd.Series({"A": 0.1, "B": 0.2})
    got = ea.cut_off_multiple(spread, k=3)
    assert got.tolist() == pytest.approx([np.exp(0.3), np.exp(0.6)])


def test_ratio_to_median_after_removes_the_level_then_divides_by_the_median():
    d = toy_rows()
    zero = ea.row_levels(d, "before")
    got = ea.ratio_to_median_after(d, zero)
    assert np.allclose(np.log(got), ea.distance_from_median(d))
    cms = pd.Series({"H1": log(2), "H2": 0, "H3": 0, "H4": 0, "H5": 0, "H6": 0})
    after = ea.ratio_to_median_after(d, ea.row_levels(d, "cms", cms))
    h1a = d.index[(d["ccn"] == "H1") & (d["drg"] == "A")][0]
    # After removing H1's level, DRG A pays 1000, 1000, 1020, 980, 1010, 1000: median 1000.
    assert after[h1a] == pytest.approx(1.0)


# ---------------------------------------------------------------- two payment columns


def test_use_payment_puts_the_chosen_column_in_pay():
    rows = pd.DataFrame(
        {"ccn": ["a"], "state": ["XX"], "drg": ["A"], "n": [12], "pay": [100.0], "medicare": [80.0]}
    )
    got = ea.use_payment(rows, "medicare")
    assert list(got.columns) == ["ccn", "state", "drg", "n", "pay"]
    assert got["pay"].item() == 80.0
    assert ea.use_payment(rows, "pay")["pay"].item() == 100.0
    with pytest.raises(ValueError, match="pay or medicare"):
        ea.use_payment(rows, "charge")


def test_non_medicare_share_is_the_part_of_total_payment_medicare_does_not_pay():
    rows = pd.DataFrame({"pay": [100.0, 200.0], "medicare": [80.0, 50.0]})
    assert ea.non_medicare_share(rows).tolist() == pytest.approx([0.2, 0.75])


def test_random_top_share_can_measure_the_top_of_all_hospitals():
    # Rows per hospital are held fixed: one hospital has most of the rows, so even a random list
    # is mostly there. That is what using rows as a control means.
    hospital = pd.Series(["big"] * 90 + [f"h{i}" for i in range(10)])
    share = ea.random_top_share(hospital, 20, which="top share of all", reps=5, seed=3)
    assert share > 0.6


# ---------------------------------------------------------------- privacy-safe wording


@pytest.mark.parametrize(("n", "want"), [(22, "about 20"), (63, "about 60"), (5, "fewer than 10")])
def test_about_rounds_a_count_so_it_cannot_pin_down_a_type_of_stay(n, want):
    assert ea.about(n) == want


@pytest.mark.parametrize(
    ("ratio", "want"),
    [
        (0.89, "about 10% lower"),
        (1.004, "unchanged"),
        (1.12, "about 10% higher"),
        (1.27, "about 25% higher"),
    ],
)
def test_change_in_words_describes_a_ratio_without_exact_figures(ratio, want):
    assert ea.change_in_words(ratio) == want
