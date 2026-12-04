"""Tests for the decided payment signal: rule B with extremes judged after the CMS-expected level.

Every test uses small made-up data. CCN [CMS Certification Number] values here are invented."""

from math import log

import numpy as np
import pandas as pd
import pytest

from hospital_analysis import extremes_after as ea
from hospital_analysis import payment_signal as sg
from hospital_analysis import peer_check as pc

HOSPITALS = [f"H{i:02d}" for i in range(12)]
TYPES = [f"D{j:02d}" for j in range(12)]


def made_up_rows(seed=2024):
    """12 hospitals x 12 types of stay, every row with 20 stays and a little noise.

    - H00 is paid twice as much on everything, and its wage index says so (a known reason);
    - H05 is paid twice its usual level on type D03 (should fire high);
    - H07 is paid half its usual level on type D05 (should fire low).
    Medicare pays 80 per cent of the total, except on H05's D03 row, where it pays its usual
    amount (so only the total-payment signal should fire there)."""
    rng = np.random.default_rng(seed)
    rows = []
    for j, drg in enumerate(TYPES):
        base = 1000.0 * (1 + j)
        for h in HOSPITALS:
            level = 2.0 if h == "H00" else 1.0
            pay = base * level * float(np.exp(rng.normal(0, 0.03)))
            rows.append({"ccn": h, "state": "XX", "drg": drg, "n": 20, "pay": pay})
    d = pd.DataFrame(rows)
    d["medicare"] = 0.8 * d["pay"]
    high = (d["ccn"] == "H05") & (d["drg"] == "D03")
    low = (d["ccn"] == "H07") & (d["drg"] == "D05")
    d.loc[high, "pay"] *= 2.0
    d.loc[low, ["pay", "medicare"]] *= 0.5
    return d


def made_up_factors():
    """The four policy factors on a log scale: only the wage index varies (H00 at twice)."""
    wage = pd.Series(0.0, index=HOSPITALS)
    wage["H00"] = log(2.0)
    return pd.DataFrame({name: 0.0 for name in ea.FACTORS} | {ea.FACTORS[0]: wage})


def test_run_signal_fires_the_planted_rows_on_the_right_side():
    out = sg.run_signal(made_up_rows(), changed=(), factors=made_up_factors())
    assert out["side"].to_dict() == {("H05", "D03"): "high", ("H07", "D05"): "low"}


def test_a_hospital_paid_more_on_everything_for_a_known_reason_does_not_fire():
    out = sg.run_signal(made_up_rows(), changed=(), factors=made_up_factors())
    assert "H00" not in out.index.get_level_values("ccn")


def test_run_signal_reports_both_adjusted_ratios_beyond_the_flag_line():
    out = sg.run_signal(made_up_rows(), changed=(), factors=made_up_factors())
    high, low = out.loc[("H05", "D03")], out.loc[("H07", "D05")]
    assert list(out.columns) == [
        "side",
        "discharges",
        "list",
        "adjusted ratio, median",
        "adjusted ratio, without extremes",
    ]
    assert high["adjusted ratio, median"] >= 1.5 and high["adjusted ratio, without extremes"] >= 1.5
    assert (
        low["adjusted ratio, median"] <= 2 / 3 and low["adjusted ratio, without extremes"] <= 2 / 3
    )
    assert (high["discharges"], high["list"]) == (20, pc.SECOND)


def test_medicare_payment_is_a_separate_signal():
    out = sg.run_signal(made_up_rows(), (), made_up_factors(), payment="medicare")
    assert out["side"].to_dict() == {("H07", "D05"): "low"}


def rows_with_a_few_small_rows(seed=7):
    """The made-up rows, with three rows cut to 12 stays, so that a minimum of 15 stays matters."""
    rows = made_up_rows(seed)
    small = rows["ccn"].isin(["H02", "H09"]) & rows["drg"].isin(["D01", "D08"])
    rows.loc[small, "n"] = 12
    return rows


def by_hand(rows, factors, payment="pay", k=pc.K, level=None, changed=(), **minimums):
    """Rule B (version (a)) built step by step from the tested pieces, with the level fitted on
    the default minimums (held fixed across minimum re-runs, as on the rough page)."""
    data = ea.use_payment(rows, payment)
    if level is None:
        weighted = pc.compare_peers(data, changed, "weighted")
        h = weighted.groupby("ccn")["pay_gap"].mean()
        level = ea.fit_expected_level(h, factors)["level"]
    median_run = pc.compare_peers(data, changed, "median", **minimums)
    without = ea.compare_without(data, changed, "cms", k, level, **minimums)
    sides = ea.rule_b(median_run, without)
    m = median_run.set_index(["ccn", "drg"])
    w = without.set_index(["ccn", "drg"])
    return sides, m, w


def assert_matches_by_hand(out, sides, m, w):
    fired = sides[sides != "normal"].sort_index()
    assert out["side"].to_dict() == fired.to_dict()
    idx = fired.index
    np.testing.assert_allclose(
        out["adjusted ratio, median"].loc[idx], np.exp(m.loc[idx, "pay_left"]), rtol=1e-12
    )
    np.testing.assert_allclose(
        out["adjusted ratio, without extremes"].loc[idx],
        np.exp(w.loc[idx, "pay_left"]),
        rtol=1e-12,
    )
    assert (out["discharges"].loc[idx] == m.loc[idx, "n"]).all()


def test_run_signal_is_exactly_the_composition_of_the_tested_pieces():
    rows, factors = rows_with_a_few_small_rows(), made_up_factors()
    out = sg.run_signal(rows, (), factors, k=2.5, min_n=15, min_hospitals=5)
    assert_matches_by_hand(out, *by_hand(rows, factors, k=2.5, min_n=15, min_hospitals=5))


def test_the_without_extremes_ratio_uses_version_a_not_before():
    rows, factors = rows_with_a_few_small_rows(), made_up_factors()
    out = sg.run_signal(rows, (), factors)
    data = ea.use_payment(rows, "pay")
    level = sg.cms_expected_level(data, (), factors)
    before = ea.compare_without(data, (), "before").set_index(["ccn", "drg"])
    cms = ea.compare_without(data, (), "cms", cms_level=level).set_index(["ccn", "drg"])
    row = ("H05", "D03")
    # H00 is extreme on every row before its level is allowed for; after it (version (a)), it is
    # no longer high-extreme anywhere, and most of its rows are not extreme at all.
    assert (before.loc["H00", "extreme"] == "high").all()
    assert (cms.loc["H00", "extreme"] != "high").all()
    assert (cms.loc["H00", "extreme"] == "none").sum() >= 6
    got = out.loc[row, "adjusted ratio, without extremes"]
    assert got == pytest.approx(np.exp(cms.loc[row, "pay_left"]), rel=1e-12)
    assert got != pytest.approx(np.exp(before.loc[row, "pay_left"]), rel=1e-6)


def test_k_reaches_the_extremes_rule():
    rows, factors = rows_with_a_few_small_rows(), made_up_factors()
    for k in (2.5, 4):
        out = sg.run_signal(rows, (), factors, k=k)
        assert_matches_by_hand(out, *by_hand(rows, factors, k=k))
    _, _, w25 = by_hand(rows, factors, k=2.5)
    _, _, w4 = by_hand(rows, factors, k=4)
    assert (w25["extreme"] != "none").sum() > (w4["extreme"] != "none").sum()


def test_the_minimums_reach_both_comparisons():
    rows, factors = rows_with_a_few_small_rows(), made_up_factors()
    default = sg.run_signal(rows, (), factors)
    strict = sg.run_signal(rows, (), factors, min_n=15)
    assert_matches_by_hand(strict, *by_hand(rows, factors, min_n=15))
    _, m, w = by_hand(rows, factors, min_n=15)
    assert m["n"].min() >= 15 and w["n"].min() >= 15
    assert len(default) and len(strict)


def test_a_row_below_the_stays_minimum_cannot_fire():
    rows, factors = made_up_rows(), made_up_factors()
    rows.loc[(rows["ccn"] == "H05") & (rows["drg"] == "D03"), "n"] = 12
    assert ("H05", "D03") in sg.run_signal(rows, (), factors).index
    assert ("H05", "D03") not in sg.run_signal(rows, (), factors, min_n=15).index


def test_a_hospital_below_the_types_minimum_cannot_fire():
    rows, factors = made_up_rows(), made_up_factors()
    few = (rows["ccn"] == "H05") & rows["drg"].isin(TYPES[6:])
    rows = rows[~few]  # H05 keeps 6 types of stay, D03 among them
    assert ("H05", "D03") in sg.run_signal(rows, (), factors, min_rows=5).index
    assert ("H05", "D03") not in sg.run_signal(rows, (), factors, min_rows=7).index


def test_the_cms_expected_level_is_the_fit_of_mean_weighted_gaps():
    rows, factors = made_up_rows(seed=7), made_up_factors()
    data = ea.use_payment(rows, "pay")
    weighted = pc.compare_peers(data, (), "weighted")
    h = weighted.groupby("ccn")["pay_gap"].mean()
    expected = ea.fit_expected_level(h, factors)["level"]
    got = sg.cms_expected_level(data, (), factors)
    pd.testing.assert_series_equal(got, expected)
    # H00's known reason (twice the wage index) shows up as about log 2 above the others.
    assert got["H00"] - got["H01"] == pytest.approx(log(2.0), abs=0.15)
    assert h.median() != pytest.approx(h.mean(), abs=1e-9)


def test_the_level_is_held_fixed_across_minimum_re_runs():
    rows, factors = rows_with_a_few_small_rows(), made_up_factors()
    data = ea.use_payment(rows, "pay")
    full_level = sg.cms_expected_level(data, (), factors)
    out = sg.run_signal(rows, (), factors, min_n=15, min_rows=5)
    assert_matches_by_hand(out, *by_hand(rows, factors, level=full_level, min_n=15, min_rows=5))


def test_a_level_passed_in_is_used_as_given():
    rows, factors = rows_with_a_few_small_rows(), made_up_factors()
    zero = pd.Series(0.0, index=factors.index)
    out = sg.run_signal(rows, (), factors, level=zero)
    assert_matches_by_hand(out, *by_hand(rows, factors, level=zero))
    data = ea.use_payment(rows, "pay")
    no_level = ea.compare_without(data, (), "cms", cms_level=zero).set_index(["ccn", "drg"])
    assert (no_level.loc["H00", "extreme"] == "high").all()


def test_changed_codes_are_left_out_of_every_comparison():
    rows, factors = rows_with_a_few_small_rows(), made_up_factors()
    out = sg.run_signal(rows, ("D01",), factors)
    assert_matches_by_hand(out, *by_hand(rows, factors, changed=("D01",)))
    data = ea.use_payment(rows, "pay")
    h = pc.compare_peers(data, ("D01",), "weighted").groupby("ccn")["pay_gap"].mean()
    expected = ea.fit_expected_level(h, factors)["level"]
    pd.testing.assert_series_equal(sg.cms_expected_level(data, ("D01",), factors), expected)


def test_changed_codes_and_maryland_are_left_out():
    rows = made_up_rows()
    rows.loc[rows["ccn"] == "H07", "state"] = "MD"
    out = sg.run_signal(rows, changed=("D03",), factors=made_up_factors())
    assert out.empty


def test_run_signal_refuses_an_unknown_payment_column():
    with pytest.raises(ValueError, match="pay or medicare"):
        sg.run_signal(made_up_rows(), (), made_up_factors(), payment="charges")


def test_run_signal_refuses_hospitals_without_policy_factors():
    factors = made_up_factors().drop(index="H03")
    with pytest.raises(ValueError, match="no policy factors"):
        sg.run_signal(made_up_rows(), (), factors)


def test_summary_counts_rows_sides_and_hospitals():
    out = sg.run_signal(made_up_rows(), (), made_up_factors())
    assert sg.summary(out) == {"rows": 2, "high": 1, "low": 1, "hospitals": 2}


def test_summary_counts_hospitals_not_types_of_stay():
    index = pd.MultiIndex.from_tuples(
        [("H01", "D01"), ("H01", "D02"), ("H02", "D03")], names=["ccn", "drg"]
    )
    fired = pd.DataFrame({"side": ["high", "low", "high"]}, index=index)
    assert sg.summary(fired) == {"rows": 3, "high": 2, "low": 1, "hospitals": 2}


def test_summary_of_an_empty_signal_is_all_zeros():
    out = sg.run_signal(made_up_rows(), ("D03", "D05"), made_up_factors())
    assert sg.summary(out) == {"rows": 0, "high": 0, "low": 0, "hospitals": 0}
