"""Tests for re-running the peer comparison with three different peer levels."""

from math import log
from statistics import median

import numpy as np
import pandas as pd
import pytest

from hospital_analysis.peer_check import (
    HIGH,
    METHODS,
    between_share,
    compare_peers,
    discharge_band,
    flags,
    leave_one_out_median,
    peer_level,
    still_flagged,
    summary,
    times_flagged,
)


def test_leave_one_out_median_matches_working_it_out_one_value_at_a_time():
    rng = np.random.default_rng(3)
    for k in (2, 3, 4, 5, 8, 11):
        values = rng.uniform(1, 9, k)
        values[0] = values[1]  # include a tie
        expected = [median(np.delete(values, i)) for i in range(k)]
        assert np.allclose(leave_one_out_median(values), expected)


def test_leave_one_out_median_keeps_the_original_order():
    # Leaving out 1 leaves 5 and 9 (median 7); leaving out 9 leaves 1 and 5 (median 3).
    assert list(leave_one_out_median([9, 1, 5])) == [3, 7, 5]


def test_leave_one_out_median_needs_two_values():
    with pytest.raises(ValueError, match="at least two"):
        leave_one_out_median([4])


# One type of stay, three hospitals. Hospital C is large and highly paid.
ROWS = pd.DataFrame(
    {"ccn": ["A", "B", "C"], "drg": ["001"] * 3, "n": [10, 10, 80], "pay": [100.0, 200.0, 400.0]}
)


def test_peer_level_weighted_counts_big_hospitals_for_more():
    got = peer_level(ROWS, "weighted")
    assert got.tolist() == pytest.approx(
        [(10 * 200 + 80 * 400) / 90, (10 * 100 + 80 * 400) / 90, 150]
    )


def test_peer_level_mean_counts_each_hospital_once():
    assert peer_level(ROWS, "mean").tolist() == pytest.approx([300, 250, 150])


def test_peer_level_median_takes_the_middle_of_the_others():
    assert peer_level(ROWS, "median").tolist() == pytest.approx([300, 250, 150])
    four = pd.concat([ROWS, ROWS.head(1).assign(ccn="D", pay=1000.0)], ignore_index=True)
    # A's peers are 200, 400 and 1000: the median ignores how extreme 1000 is.
    assert peer_level(four, "median")[0] == pytest.approx(400)
    assert peer_level(four, "mean")[0] == pytest.approx(1600 / 3)


def test_peer_level_keeps_types_of_stay_apart():
    two = pd.concat([ROWS, ROWS.assign(drg="002", pay=ROWS["pay"] * 10)], ignore_index=True)
    for method in METHODS:
        got = peer_level(two, method)
        assert got[3:].to_numpy() == pytest.approx(got[:3].to_numpy() * 10)


def test_peer_level_rejects_an_unknown_method_and_a_lone_hospital():
    with pytest.raises(ValueError, match="weighted, mean or median"):
        peer_level(ROWS, "mode")
    with pytest.raises(ValueError, match="at least one other hospital"):
        peer_level(ROWS.head(1), "median")


def made_up(seed=1):
    """Six hospitals with five types of stay each, plus rows that should be left out."""
    rng = np.random.default_rng(seed)
    rows = [
        (h, "XX", t, int(rng.integers(11, 90)), float(rng.uniform(1, 9)))
        for h in "ABCDEF"
        for t in ("001", "002", "003", "004", "005")
    ]
    rows += [
        ("G", "XX", "001", 30, 5.0),  # G has one type of stay: a peer, but has no results
        ("M", "MD", "001", 30, 99.0),  # Maryland
        ("A", "XX", "453", 30, 5.0),  # a changed code
        ("B", "XX", "453", 30, 5.0),
        ("H", "XX", "002", 10, 99.0),  # too few discharges
    ]
    return pd.DataFrame(rows, columns=["ccn", "state", "drg", "n", "pay"])


def worked_by_hand(data, method):
    """The same steps, one row at a time, without pandas grouping."""
    rows = [r for r in data.itertuples() if r.state != "MD" and r.drg != "453" and r.n >= 11]
    gaps = {}
    for r in rows:
        peers = [(p.n, p.pay) for p in rows if p.drg == r.drg and p.ccn != r.ccn]
        if method == "weighted":
            level = sum(n * a for n, a in peers) / sum(n for n, _ in peers)
        elif method == "mean":
            level = sum(a for _, a in peers) / len(peers)
        else:
            level = median(a for _, a in peers)
        gaps[r.ccn, r.drg] = log(r.pay / level)
    out = {}
    for (h, t), gap in gaps.items():
        others = [v for (h2, t2), v in gaps.items() if h2 == h and t2 != t]
        if len(others) + 1 >= 2:
            out[h, t] = (gap, median(others), gap - median(others))
    return out


@pytest.mark.parametrize("method", METHODS)
def test_compare_peers_matches_working_it_out_by_hand(method):
    data = made_up()
    d = compare_peers(data, changed=["453"], method=method, min_hospitals=2, min_rows=2).set_index(
        ["ccn", "drg"]
    )
    expected = worked_by_hand(data, method)
    assert sorted(d.index) == sorted(expected)  # G, Maryland, 453 and H's thin row are gone
    for key, (gap, level, left) in expected.items():
        assert d.loc[key, "pay_gap"] == pytest.approx(gap)
        assert d.loc[key, "pay_level"] == pytest.approx(level)
        assert d.loc[key, "pay_left"] == pytest.approx(left)


def test_compare_peers_still_uses_small_hospitals_as_peers():
    data = made_up()
    with_g = compare_peers(data, changed=["453"], min_hospitals=2, min_rows=2)
    without_g = compare_peers(
        data[data["ccn"] != "G"], changed=["453"], min_hospitals=2, min_rows=2
    )
    assert "G" not in set(with_g["ccn"])
    a1 = (with_g["ccn"] == "A") & (with_g["drg"] == "001")
    assert with_g.loc[a1, "pay_peers"].item() != without_g.loc[a1, "pay_peers"].item()


def test_compare_peers_applies_each_minimum():
    data = made_up()
    # Every type of stay has 6 or 7 hospitals, so a minimum of 8 leaves nothing.
    assert compare_peers(data, changed=["453"], min_hospitals=8, min_rows=2).empty
    # Each hospital has 5 types of stay, so a minimum of 6 leaves nothing.
    assert compare_peers(data, changed=["453"], min_hospitals=2, min_rows=6).empty
    # Raising the minimum discharges drops rows with fewer.
    d = compare_peers(data, changed=["453"], min_n=50, min_hospitals=2, min_rows=2)
    assert (d["n"] >= 50).all()


def test_compare_peers_rejects_minimums_below_two():
    with pytest.raises(ValueError, match="at least two"):
        compare_peers(made_up(), changed=[], min_hospitals=1)
    with pytest.raises(ValueError, match="at least two"):
        compare_peers(made_up(), changed=[], min_rows=1)


def test_flags_uses_one_and_a_half_and_two_thirds_inclusive():
    left = pd.Series([HIGH, HIGH - 1e-9, 0.0, -HIGH + 1e-9, -HIGH])
    assert flags(left).tolist() == ["high", "normal", "normal", "normal", "low"]
    assert np.exp(HIGH) == pytest.approx(1.5)


def test_between_share_is_the_hospital_part_of_the_spread():
    hospital = pd.Series(list("aabb"))
    assert between_share(pd.Series([0.0, 2, 2, 4]), hospital) == pytest.approx(0.5)
    assert between_share(pd.Series([0.0, 0, 2, 2]), hospital) == pytest.approx(1)


def test_summary_reports_the_headline_numbers():
    d = pd.DataFrame(
        {
            "ccn": list("aaabbb"),
            "drg": list("xyzxyz"),
            "n": [11, 25, 60, 11, 11, 11],
            "pay_gap": np.log([0.5, 1, 2, 1, 1, 4]),
            "pay_left": [HIGH, 0, 0, -HIGH, -HIGH, 0],
        }
    )
    s = summary(d)
    assert s["rows"] == 6 and s["hospitals"] == 2
    # Middles are 1 (hospital a) and 1 (b); the overall average is the log mean.
    assert s["middle ratio"] == pytest.approx(1)
    assert s["average ratio"] == pytest.approx(np.exp(np.log([0.5, 1, 2, 1, 1, 4]).mean()))
    assert s["high"] == 1 and s["low"] == 2
    assert s["high hospitals"] == 1 and s["low hospitals"] == 1
    assert s["between hospitals"] == pytest.approx(between_share(d["pay_gap"], d["ccn"]))


def test_discharge_band_puts_each_row_in_one_band():
    got = discharge_band(pd.Series([11, 20, 21, 30, 31, 50, 51, 900]))
    assert got.astype(str).tolist() == [
        "11–20",
        "11–20",
        "21–30",
        "21–30",
        "31–50",
        "31–50",
        "51+",
        "51+",
    ]


def test_still_flagged_counts_baseline_flags_kept_in_the_same_direction():
    base = pd.DataFrame(
        {
            "ccn": list("abcde"),
            "drg": ["1"] * 5,
            "pay_left": [HIGH, HIGH, -HIGH, -HIGH, 0],
        }
    )
    # a stays high; b becomes normal; c stays low; d is no longer in the rows; e is new and high.
    other = pd.DataFrame(
        {"ccn": list("abce"), "drg": ["1"] * 4, "pay_left": [HIGH, 0, -HIGH, HIGH]}
    )
    got = still_flagged(base, other)
    assert got.loc["high"].to_dict() == {"baseline": 2, "still in": 2, "still flagged": 1}
    assert got.loc["low"].to_dict() == {"baseline": 2, "still in": 1, "still flagged": 1}


def test_times_flagged_counts_methods_agreeing_on_each_row():
    keys = pd.MultiIndex.from_tuples([("a", "1"), ("b", "1"), ("c", "1")], names=["ccn", "drg"])
    lefts = {
        "weighted": pd.Series([HIGH, HIGH, -HIGH], index=keys),
        "mean": pd.Series([HIGH, 0, HIGH], index=keys),
        "median": pd.Series([HIGH, 0], index=keys[:2]),  # row c is missing here
    }
    got = times_flagged(lefts)
    assert got["high"].tolist() == [3, 1, 1]
    assert got["low"].tolist() == [0, 0, 1]


# The DRAFT rule: which rows fire, and whether they keep firing when the minimums change.


def test_combine_applies_each_rule_to_the_three_methods_flags():
    from hospital_analysis.peer_check import RULES, combine

    labels = pd.DataFrame(
        {
            "weighted": ["high", "normal", "low", "low", "normal", "high"],
            "mean": ["high", "high", "low", "normal", "normal", "normal"],
            "median": ["high", "high", "normal", "low", "low", "normal"],
        }
    )
    assert RULES == ("all three", "median and one other", "median only")
    assert combine(labels, "all three").tolist() == ["high", *["normal"] * 5]
    assert combine(labels, "median and one other").tolist() == [
        "high",
        "high",
        "normal",
        "low",
        "normal",
        "normal",
    ]
    assert combine(labels, "median only").tolist() == [
        "high",
        "high",
        "normal",
        "low",
        "low",
        "normal",
    ]
    with pytest.raises(ValueError, match="all three, median and one other or median only"):
        combine(labels, "any")


def test_signal_sides_runs_all_three_methods_on_every_analysed_row():
    from hospital_analysis.peer_check import combine, signal_sides

    data = made_up()
    kw = {"min_hospitals": 2, "min_rows": 2}
    got = signal_sides(data, ["453"], "median and one other", **kw)
    labels = pd.DataFrame(
        {
            m: flags(compare_peers(data, ["453"], m, **kw).set_index(["ccn", "drg"])["pay_left"])
            for m in METHODS
        }
    )
    assert got.index.equals(labels.index)  # every analysed row, firing or not
    assert got.tolist() == combine(labels, "median and one other").tolist()
    assert set(got) > {"normal"}  # the made-up data has some rows that fire


def test_draft_signal_lists_only_rows_that_fire_with_side_discharges_and_list():
    from hospital_analysis.peer_check import draft_signal, signal_sides

    data = made_up()
    kw = {"min_hospitals": 2, "min_rows": 2}
    sides = signal_sides(data, ["453"], "all three", **kw)
    got = draft_signal(data, ["453"], "all three", **kw)
    assert list(got.columns) == ["side", "discharges", "list"]
    assert got.index.equals(sides.index[sides != "normal"])
    assert got["side"].tolist() == sides[sides != "normal"].tolist()
    n = data.set_index(["ccn", "drg"])["n"]
    assert got["discharges"].tolist() == n.loc[got.index].tolist()
    expected = np.where(got["discharges"] >= 21, "first: 21+ stays", "second: 11–20 stays")
    assert got["list"].tolist() == expected.tolist()


def test_draft_signal_puts_exactly_21_stays_on_the_first_list():
    from hospital_analysis.peer_check import split_lists

    assert split_lists(pd.Series([11, 20, 21, 90])).tolist() == [
        "second: 11–20 stays",
        "second: 11–20 stays",
        "first: 21+ stays",
        "first: 21+ stays",
    ]


def test_holds_across_counts_re_runs_that_test_a_row_and_those_it_fails():
    from hospital_analysis.peer_check import holds_across

    keys = pd.MultiIndex.from_tuples([("a", "1"), ("b", "1"), ("c", "1")], names=["ccn", "drg"])
    fired = pd.Series(["high", "low", "high"], index=keys)
    # Re-run 1 has every row: a still high, b now normal, c still high.
    one = pd.Series(["high", "normal", "high"], index=keys)
    # Re-run 2 dropped rows a and b: it can only test c, which is now low.
    two = pd.Series(["low"], index=keys[2:])
    got = holds_across(fired, [one, two])
    assert got["tested"].tolist() == [1, 1, 2]
    assert got["failed"].tolist() == [0, 1, 1]
    assert got["holds"].tolist() == [True, False, False]


# Method (iv): the weighted average without extremes. Extremes are taken out of the benchmark,
# not out of the data: every row is still scored.


def one_type(log_pays, drg="001", n=None):
    """Rows for one type of stay, one hospital each, with the given log payments."""
    k = len(log_pays)
    return pd.DataFrame(
        {
            "ccn": [f"{drg}-{i}" for i in range(k)],
            "state": "XX",
            "drg": drg,
            "n": n if n is not None else [20] * k,
            "pay": np.exp(np.asarray(log_pays, dtype=float)),
        }
    )


def test_robust_distance_is_the_gap_from_the_median_in_scaled_mads():
    from hospital_analysis.peer_check import MAD_SCALE, robust_distance

    assert MAD_SCALE == 1.4826
    # Log payments 0, 1, 2, 3, 10: median 2; gaps 2, 1, 0, 1, 8; MAD (middle gap) 1.
    rows = pd.concat([one_type([0, 1, 2, 3, 10]), one_type([5, 5, 7], drg="002")])
    got = robust_distance(rows)
    assert got[:5].tolist() == pytest.approx([(v - 2) / 1.4826 for v in (0, 1, 2, 3, 10)])
    # Type of stay 002 is worked out on its own: median 5, gaps 0, 0, 2, MAD 0.
    assert got[5:].isna().all()  # no scale to measure distance with


def test_extreme_side_marks_rows_beyond_k_on_each_side_and_none_where_mad_is_zero():
    from hospital_analysis.peer_check import K, extreme_side

    assert K == 3
    rows = pd.concat(
        [
            # Median 2; gaps 1, 0, 1, 0, 8, 8, 4.43; MAD (middle gap) 1.
            one_type([1, 2, 3, 2, 10, -6, 2 + 2.99 * 1.4826]),
            one_type([5, 5, 5, 9], drg="002"),  # MAD 0: nothing can be extreme
        ],
        ignore_index=True,
    )
    got = extreme_side(rows)  # k = 3; the last row of 001 is 2.99 scaled MADs above
    assert got.tolist() == [*["none"] * 4, "high", "low", "none", *["none"] * 4]
    assert extreme_side(rows, k=2).tolist()[:7] == [*["none"] * 4, "high", "low", "high"]


def test_extreme_side_rejects_k_below_one():
    from hospital_analysis.peer_check import extreme_side

    # With k of at least 1, at least half of each type of stay can't be extreme, so every row
    # keeps at least one peer that isn't extreme.
    with pytest.raises(ValueError, match="at least 1"):
        extreme_side(one_type([0, 1, 2]), k=0.5)


def test_peer_level_without_extremes_leaves_extreme_rows_out_of_the_benchmark():
    from hospital_analysis.peer_check import NO_EXTREMES, extreme_side

    rows = one_type([0, 1, 2, 3, 10], n=[10, 20, 30, 40, 50])
    assert extreme_side(rows).tolist() == ["none"] * 4 + ["high"]
    got = peer_level(rows, NO_EXTREMES)
    pay, n = rows["pay"].to_numpy(), rows["n"].to_numpy()
    keep = [0, 1, 2, 3]
    for i in range(5):
        others = [j for j in keep if j != i]
        assert got[i] == pytest.approx(np.average(pay[others], weights=n[others]))
    # The extreme row is still given a peer level: all the rows that aren't extreme.


def test_peer_level_without_extremes_is_the_weighted_average_when_nothing_is_extreme():
    from hospital_analysis.peer_check import NO_EXTREMES

    rows = one_type([0, 1, 2, 3, 10], n=[10, 20, 30, 40, 50])
    got = peer_level(rows, NO_EXTREMES, k=100)
    assert got.tolist() == pytest.approx(peer_level(rows, "weighted").tolist())


def test_peer_level_without_extremes_keeps_types_of_stay_apart_and_takes_k():
    from hospital_analysis.peer_check import NO_EXTREMES

    rows = pd.concat([one_type([0, 1, 2, 3, 10]), one_type([0, 1, 2, 3, 4], drg="002")])
    got = peer_level(rows.reset_index(drop=True), NO_EXTREMES)
    alone = peer_level(one_type([0, 1, 2, 3, 4], drg="002"), NO_EXTREMES)
    assert got[5:].tolist() == pytest.approx(alone.tolist())
    # With k = 1, log payment 4 (1.35 scaled MADs from the median) is also left out.
    k1 = peer_level(one_type([0, 1, 2, 3, 4]), NO_EXTREMES, k=1)
    assert k1[4] == pytest.approx(np.exp([1, 2, 3]).mean())


def test_peer_level_error_names_every_method():
    with pytest.raises(ValueError, match="weighted, mean or median, or no extremes"):
        peer_level(ROWS, "mode")


def worked_without_extremes(data, k):
    """Method (iv) one row at a time: extremes found on the analysis pool, typical ratio as before."""
    rows = [r for r in data.itertuples() if r.state != "MD" and r.drg != "453" and r.n >= 11]
    extreme = {}
    for t in {r.drg for r in rows}:
        logs = {r.ccn: log(r.pay) for r in rows if r.drg == t}
        mid = median(logs.values())
        mad = median(abs(v - mid) for v in logs.values())
        for h, v in logs.items():
            extreme[h, t] = mad > 0 and abs(v - mid) / (1.4826 * mad) > k
    gaps = {}
    for r in rows:
        peers = [
            (p.n, p.pay)
            for p in rows
            if p.drg == r.drg and p.ccn != r.ccn and not extreme[p.ccn, p.drg]
        ]
        level = sum(n * a for n, a in peers) / sum(n for n, _ in peers)
        gaps[r.ccn, r.drg] = log(r.pay / level)
    out = {}
    for (h, t), gap in gaps.items():
        others = [v for (h2, t2), v in gaps.items() if h2 == h and t2 != t]
        if len(others) + 1 >= 2:
            out[h, t] = (gap, median(others), gap - median(others), extreme[h, t])
    return out


@pytest.mark.parametrize("k", [1, 1.5, 3])
def test_compare_peers_without_extremes_matches_working_it_out_by_hand(k):
    from hospital_analysis.peer_check import NO_EXTREMES

    data = made_up()
    data.loc[(data["ccn"] == "C") & (data["drg"] == "002"), "pay"] = 500.0  # one very high row
    d = compare_peers(
        data, changed=["453"], method=NO_EXTREMES, min_hospitals=2, min_rows=2, k=k
    ).set_index(["ccn", "drg"])
    expected = worked_without_extremes(data, k)
    assert sorted(d.index) == sorted(expected)
    for key, (gap, level, left, extreme) in expected.items():
        assert d.loc[key, "pay_gap"] == pytest.approx(gap)
        assert d.loc[key, "pay_level"] == pytest.approx(level)
        assert d.loc[key, "pay_left"] == pytest.approx(left)
        assert (d.loc[key, "extreme"] != "none") == extreme
    assert d.loc[("C", "002"), "extreme"] == "high"  # still scored, and marked


def test_compare_peers_marks_extremes_only_for_method_iv():
    from hospital_analysis.peer_check import NO_EXTREMES

    kw = {"changed": ["453"], "min_hospitals": 2, "min_rows": 2}
    assert "extreme" not in compare_peers(made_up(), method="median", **kw).columns
    d = compare_peers(made_up(), method=NO_EXTREMES, **kw)
    assert {"extreme", "pay_z"} <= set(d.columns)


def test_analysis_pool_is_every_row_that_can_be_a_peer():
    from hospital_analysis.peer_check import analysis_pool

    data = made_up()
    pool = analysis_pool(data, changed=["453"], min_hospitals=2)
    # G is a peer (one type of stay) though it has no results; Maryland, 453 and H's thin row go.
    assert set(pool["ccn"]) == set("ABCDEFG")
    assert not pool["drg"].eq("453").any() and (pool["n"] >= 11).all()
    assert analysis_pool(data, changed=["453"], min_hospitals=8).empty


def test_combine_applies_the_rules_that_use_method_iv():
    from hospital_analysis.peer_check import ALL_RULES, NEW_RULES, RULES, combine

    assert NEW_RULES == ("no extremes only", "no extremes and median")
    assert ALL_RULES == RULES + NEW_RULES
    labels = pd.DataFrame(
        {
            "median": ["high", "high", "low", "normal"],
            "no extremes": ["high", "normal", "low", "low"],
        }
    )
    assert combine(labels, "no extremes only").tolist() == ["high", "normal", "low", "low"]
    assert combine(labels, "no extremes and median").tolist() == [
        "high",
        "normal",
        "low",
        "normal",
    ]


def test_method_labels_flags_every_analysed_row_under_each_method_asked_for():
    from hospital_analysis.peer_check import NO_EXTREMES, method_labels

    data = made_up()
    kw = {"min_hospitals": 2, "min_rows": 2}
    got = method_labels(data, ["453"], ("median", NO_EXTREMES), k=1, **kw)
    assert list(got.columns) == ["median", NO_EXTREMES]
    iv = compare_peers(data, ["453"], NO_EXTREMES, k=1, **kw).set_index(["ccn", "drg"])
    assert got[NO_EXTREMES].tolist() == flags(iv["pay_left"]).tolist()
    assert got.index.equals(iv.index)


def test_signal_sides_uses_method_iv_for_the_new_rules_and_passes_k_on():
    from hospital_analysis.peer_check import NO_EXTREMES, combine, method_labels, signal_sides

    data = made_up()
    data.loc[(data["ccn"] == "C") & (data["drg"] == "002"), "pay"] = 500.0
    kw = {"min_hospitals": 2, "min_rows": 2}
    for k in (1, 3):
        labels = method_labels(data, ["453"], ("median", NO_EXTREMES), k=k, **kw)
        got = signal_sides(data, ["453"], "no extremes and median", k=k, **kw)
        assert got.tolist() == combine(labels, "no extremes and median").tolist()
    loose = signal_sides(data, ["453"], "no extremes only", k=1, **kw)
    strict = signal_sides(data, ["453"], "no extremes only", k=100, **kw)
    assert not loose.equals(strict)  # k makes a difference on these rows


# The headline cut-off k = 3 must be the default everywhere, not only in the constant K.


def three_cut_offs():
    """Seven hospitals with two types of stay. In 001, hospital G is 2.8 scaled MADs above the
    median (extreme at k = 2.5 only); in 002, hospital G is 3.5 above (extreme at 2.5 and 3)."""
    rows = []
    for drg, far in (("001", 2.8), ("002", 3.5)):
        logs = [1, 2, 3, 2, 1, 3, 2 + far * 1.4826]  # median 2, MAD 1
        rows += [(h, "XX", drg, 20, float(np.exp(v))) for h, v in zip("ABCDEFG", logs, strict=True)]
    return pd.DataFrame(rows, columns=["ccn", "state", "drg", "n", "pay"])


def test_compare_peers_without_extremes_uses_k_3_by_default():
    from hospital_analysis.peer_check import NO_EXTREMES

    kw = {"changed": [], "method": NO_EXTREMES, "min_hospitals": 2, "min_rows": 2}
    got = {k: compare_peers(three_cut_offs(), k=k, **kw)["pay_peers"] for k in (2.5, 3, 4)}
    assert not got[2.5].equals(got[3]) and not got[3].equals(got[4])  # the data can tell them apart
    assert compare_peers(three_cut_offs(), **kw)["pay_peers"].equals(got[3])


def test_method_labels_and_draft_signal_pass_k_3_on_by_default(monkeypatch):
    from hospital_analysis import peer_check

    seen = []
    real = peer_check.compare_peers

    def spy(*args, **kwargs):
        seen.append(kwargs["k"])
        return real(*args, **kwargs)

    monkeypatch.setattr(peer_check, "compare_peers", spy)
    kw = {"min_hospitals": 2, "min_rows": 2}
    peer_check.method_labels(three_cut_offs(), [], **kw)
    peer_check.draft_signal(three_cut_offs(), [], "no extremes and median", **kw)
    assert seen and set(seen) == {3}


def test_example_type_of_stay_is_the_one_whose_weighted_average_sits_furthest_above_its_median():
    from hospital_analysis.peer_check import example_type_of_stay

    pool = pd.DataFrame(
        {
            "drg": ["a"] * 3 + ["b"] * 3 + ["c"] * 3,
            "pay": [10, 10, 10, 10, 10, 40, 10, 10, 30],  # b and c lean high; b leans furthest
            "n": [20, 20, 20, 20, 20, 20, 20, 20, 20],
        }
    )
    assert example_type_of_stay(pool) == "b"
    # Weighting counts: give c's high row many more stays and c leans furthest instead.
    pool.loc[8, "n"] = 400
    assert example_type_of_stay(pool) == "c"
