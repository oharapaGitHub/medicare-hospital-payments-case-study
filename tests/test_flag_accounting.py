"""Tests for the helpers that ask how much of each flag can be accounted for (notebook 13).

Every value here is made up."""

from math import log

import numpy as np
import pandas as pd
import pytest

from hospital_analysis import flag_accounting as fa


def test_read_ccrs_reads_both_ratios_and_keeps_blanks_missing(tmp_path):
    path = tmp_path / "impact.txt"
    head = ["Provider Number", "Name", "Operating CCR", "Capital CCR"]
    body = [["010001 ", "A", "0.25", "0.02"], ["010002", "B", "", "0.01"], ["", "", "", ""]]
    text = "A title\n" + "\n".join("\t".join(r) for r in [head, *body]) + "\n"
    path.write_text(text, encoding="latin-1")
    got = fa.read_ccrs(path)
    assert list(got.index) == ["010001", "010002"]
    assert list(got.columns) == ["operating", "capital"]
    assert got.loc["010001", "operating"] == 0.25
    assert np.isnan(got.loc["010002", "operating"])


def test_estimated_cost_multiplies_charges_by_both_ratios():
    ccrs = pd.DataFrame({"operating": [0.2, np.nan], "capital": [0.05, 0.01]}, index=["a", "b"])
    rows = pd.DataFrame({"ccn": ["a", "b", "c"], "charge": [100.0, 100.0, 100.0]})
    got = fa.estimated_cost(rows, ccrs)
    assert got.iloc[0] == pytest.approx(25.0)
    assert np.isnan(got.iloc[1]) and np.isnan(got.iloc[2])  # a missing ratio is no estimate


def test_beyond_fixed_loss_compares_cost_with_payment_plus_threshold():
    cost = pd.Series([150.0, 100.0, np.nan])
    pay = pd.Series([100.0, 100.0, 100.0])
    assert list(fa.beyond_fixed_loss(cost, pay, fixed_loss=40.0)) == [True, False, False]
    assert fa.FIXED_LOSS_FY2024 == 42_750


def test_expected_payment_is_benchmark_times_typical_ratio():
    run = pd.DataFrame(
        {
            "ccn": ["a", "b"],
            "drg": ["1", "1"],
            "n": [10, 20],
            "pay": [300.0, 50.0],
            "pay_peers": [100.0, 100.0],
            "pay_level": [log(2.0), 0.0],
        }
    )
    got = fa.expected_payment(run)
    assert list(got.index.names) == ["ccn", "drg"]
    assert got["expected"].tolist() == pytest.approx([200.0, 100.0])
    assert got["gap per stay"].tolist() == pytest.approx([100.0, -50.0])
    assert got["gap x stays"].tolist() == pytest.approx([1000.0, -1000.0])


def test_same_side_needs_the_cost_ratio_beyond_the_line_on_the_flag_side():
    side = pd.Series(["high", "high", "low", "low", "high"])
    left = pd.Series([log(1.6), log(1.2), log(0.5), log(1.6), np.nan])
    assert fa.same_side(side, left).tolist() == [True, False, True, False, False]


def test_first_reason_takes_the_first_true_column_in_order():
    tests = pd.DataFrame(
        {"cost": [True, False, False, True], "payers": [True, True, False, False]},
        index=list("wxyz"),
    )
    got = fa.first_reason(tests)
    assert got.tolist() == ["cost", "payers", fa.UNEXPLAINED, "cost"]
    assert fa.first_reason(tests.iloc[:0]).empty


def test_first_reason_rejects_missing_values():
    with pytest.raises(ValueError, match="missing"):
        fa.first_reason(pd.DataFrame({"cost": [True, None]}))


def test_fit_strength_gives_both_correlations_and_r2_on_complete_pairs():
    x = pd.Series([1.0, 2.0, 3.0, 4.0, np.nan])
    y = pd.Series([2.0, 4.0, 6.0, 9.0, 1.0])
    got = fa.fit_strength(y, x)
    assert got["rows"] == 4  # the pair with a blank is dropped
    r = np.corrcoef([1, 2, 3, 4], [2, 4, 6, 9])[0, 1]
    assert got["pearson"] == pytest.approx(r)
    assert got["r2"] == pytest.approx(r**2)  # one predictor: R² is the squared correlation
    assert got["spearman"] == pytest.approx(1.0)  # same order


def test_fit_strength_needs_at_least_three_pairs():
    with pytest.raises(ValueError, match="three"):
        fa.fit_strength(pd.Series([1.0, 2.0]), pd.Series([1.0, 3.0]))


def test_grouped_cv_r2_never_trains_on_the_test_hospital():
    # y depends on x only; a hospital-wide column z is pure noise per hospital.
    rng = np.random.default_rng(0)
    groups = np.repeat(np.arange(40), 5)
    x = rng.normal(size=200)
    y = 2 * x + rng.normal(scale=0.5, size=200)
    z = rng.normal(size=40)[groups]
    base = fa.grouped_cv_r2(y, x[:, None], groups, folds=5)
    more = fa.grouped_cv_r2(y, np.column_stack([x, z]), groups, folds=5)
    assert 0.8 < base < 1.0
    assert more <= base + 0.01  # noise per hospital cannot help out of fold


def test_grouped_cv_r2_is_about_zero_or_below_without_signal():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(30), 4)
    got = fa.grouped_cv_r2(rng.normal(size=120), rng.normal(size=(120, 1)), groups, folds=5)
    assert got < 0.05


def test_grouped_cv_r2_rejects_fewer_hospitals_than_folds():
    with pytest.raises(ValueError, match="folds"):
        fa.grouped_cv_r2(np.arange(6.0), np.arange(6.0)[:, None], [1, 1, 2, 2, 3, 3], folds=5)


def test_group_folds_keep_each_hospital_in_one_fold_and_use_every_fold():
    groups = np.array(list("aabbbccddeeeff"))
    got = fa.group_folds(groups, folds=3, seed=7)
    assert len(got) == len(groups)
    assert set(got) == {0, 1, 2}
    for g in set(groups):
        assert len(set(got[groups == g])) == 1
