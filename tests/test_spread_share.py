"""Tests for hospital_analysis.spread_share: the between-hospital share and its checks."""

import numpy as np
import pandas as pd
import pytest

from hospital_analysis import spread_share as ss

# The made-up example used in notebook 03: two hospitals, three rows each, x = log payment ratio.
TOY_X = pd.Series([-0.3, -0.2, -0.1, 0.1, 0.2, 0.3])
TOY_H = pd.Series(["A", "A", "A", "B", "B", "B"])


def test_decompose_matches_the_hand_worked_example():
    d = ss.decompose(TOY_X, TOY_H)
    # m = 0; total = (0.09 + 0.04 + 0.01) x 2 / 6; between = 0.04; within = 0.02 / 6 x 2.
    assert d["mean"] == pytest.approx(0)
    assert d["total"] == pytest.approx(0.28 / 6)
    assert d["between"] == pytest.approx(0.04)
    assert d["within"] == pytest.approx(0.04 / 6)
    assert d["share"] == pytest.approx(0.04 / (0.28 / 6))
    assert d["rows"] == 6 and d["hospitals"] == 2


def test_decompose_parts_add_up_on_uneven_data():
    rng = np.random.default_rng(0)
    g = pd.Series(rng.integers(0, 30, 500))
    x = pd.Series(rng.normal(size=500)) + g * 0.1
    d = ss.decompose(x, g)
    assert d["between"] + d["within"] == pytest.approx(d["total"])
    assert d["share"] == pytest.approx(x.groupby(g).transform("mean").var(ddof=0) / x.var(ddof=0))


def test_decompose_with_weights_counts_a_heavy_row_as_copies():
    w = pd.Series([1, 1, 1, 1, 1, 3])
    weighted = ss.decompose(TOY_X, TOY_H, weight=w)
    copies = ss.decompose(
        pd.concat([TOY_X, pd.Series([0.3, 0.3])], ignore_index=True),
        pd.concat([TOY_H, pd.Series(["B", "B"])], ignore_index=True),
    )
    for key in ("mean", "total", "between", "within", "share"):
        assert weighted[key] == pytest.approx(copies[key])


def test_decompose_rejects_bad_input():
    with pytest.raises(ValueError, match="same length"):
        ss.decompose(TOY_X, TOY_H.iloc[:3])
    with pytest.raises(ValueError, match="at least one row"):
        ss.decompose(pd.Series([], dtype=float), pd.Series([], dtype=str))
    with pytest.raises(ValueError, match="positive"):
        ss.decompose(TOY_X, TOY_H, weight=pd.Series([1, 1, 1, 1, 1, 0]))
    with pytest.raises(ValueError, match="no spread"):
        ss.decompose(pd.Series([1.0, 1.0]), pd.Series(["A", "B"]))


def test_dummy_regression_r2_equals_the_share():
    rng = np.random.default_rng(1)
    g = pd.Series(rng.integers(0, 8, 80))
    x = pd.Series(rng.normal(size=80)) + g * 0.3
    assert ss.dummy_r2(x, g) == pytest.approx(ss.decompose(x, g)["share"])


def test_anova_on_the_toy_example():
    a = ss.anova(TOY_X, TOY_H)
    # SSB = 6 x 0.04 = 0.24 (1 degree of freedom), SSW = 0.04 (4 degrees of freedom).
    assert a["ss_between"] == pytest.approx(0.24)
    assert a["ss_within"] == pytest.approx(0.04)
    assert a["ms_between"] == pytest.approx(0.24)
    assert a["ms_within"] == pytest.approx(0.01)
    assert a["eta2"] == pytest.approx(0.24 / 0.28)
    assert a["expected_eta2_if_no_hospital_effect"] == pytest.approx(1 / 5)
    assert a["epsilon2"] == pytest.approx((0.24 - 1 * 0.01) / 0.28)
    assert a["n0"] == pytest.approx(3)
    # sigma2_b = (0.24 - 0.01) / 3; ICC = sigma2_b / (sigma2_b + 0.01).
    sb = 0.23 / 3
    assert a["icc"] == pytest.approx(sb / (sb + 0.01))
    assert a["noise_share_of_between"] == pytest.approx(0.01 / 0.24)
    assert a["f"] == pytest.approx(24)


def test_anova_n0_for_unequal_hospitals():
    x = pd.Series([0.0, 1.0, 2.0, 3.0, 4.0, 5.0])
    g = pd.Series(["A", "A", "B", "B", "B", "B"])
    # n0 = (N - sum n_i^2 / N) / (k - 1) = (6 - 20/6) / 1.
    assert ss.anova(x, g)["n0"] == pytest.approx(6 - 20 / 6)


def test_anova_with_no_hospital_effect_is_near_the_expected_inflation():
    rng = np.random.default_rng(2)
    g = pd.Series(np.repeat(np.arange(1000), 10))
    x = pd.Series(rng.normal(size=10_000))
    a = ss.anova(x, g)
    assert a["eta2"] == pytest.approx(a["expected_eta2_if_no_hospital_effect"], abs=0.01)
    assert abs(a["icc"]) < 0.02 and abs(a["epsilon2"]) < 0.02


def test_anova_needs_two_hospitals_and_spare_rows():
    with pytest.raises(ValueError, match="two hospitals"):
        ss.anova(pd.Series([1.0, 2.0]), pd.Series(["A", "A"]))
    with pytest.raises(ValueError, match="more rows than hospitals"):
        ss.anova(pd.Series([1.0, 2.0]), pd.Series(["A", "B"]))


def test_hospital_noise_gives_each_hospital_a_standard_error_and_reliability():
    t = ss.hospital_noise(TOY_X, TOY_H)
    assert list(t.index) == ["A", "B"]
    assert t["rows"].tolist() == [3, 3]
    assert t["mean"].tolist() == pytest.approx([-0.2, 0.2])
    assert t["standard_error"].tolist() == pytest.approx([np.sqrt(0.01 / 3)] * 2)
    sb = 0.23 / 3
    assert t["reliability"].tolist() == pytest.approx([sb / (sb + 0.01 / 3)] * 2)


def test_median_share_uses_each_hospitals_median():
    x = pd.Series([0.0, 0.0, 3.0, 1.0, 1.0, 1.0])
    g = pd.Series(["A", "A", "A", "B", "B", "B"])
    m = x.mean()
    expected = 1 - (0 + 0 + 9 + 0 + 0 + 0) / ((x - m) ** 2).sum()
    assert ss.median_share(x, g) == pytest.approx(expected)
    # The mean minimises squared distance, so the median version can't be higher.
    assert ss.median_share(x, g) <= ss.decompose(x, g)["share"]


def test_two_way_on_an_exact_additive_grid():
    hosp = pd.Series(np.repeat(["A", "B", "C"], 4))
    stay = pd.Series(np.tile(["1", "2", "3", "4"], 3))
    x = hosp.map({"A": -1.0, "B": 0.0, "C": 1.0}) + stay.map(
        {"1": 0.0, "2": 0.5, "3": -0.5, "4": 0.0}
    )
    t = ss.two_way(x, hosp, stay)
    assert t["both"] == pytest.approx(1)
    # Balanced grid: the two factors don't overlap, so order doesn't matter.
    assert t["hospital_after_stay"] == pytest.approx(t["hospital"])
    assert t["stay_after_hospital"] == pytest.approx(t["stay"])
    assert t["hospital"] + t["stay"] == pytest.approx(1)


def test_two_way_on_an_unbalanced_grid_matches_least_squares():
    rng = np.random.default_rng(3)
    rows = [(h, s) for h in range(12) for s in range(6) if rng.random() < 0.7]
    hosp = pd.Series([r[0] for r in rows])
    stay = pd.Series([r[1] for r in rows])
    x = pd.Series(rng.normal(size=len(rows))) + hosp * 0.2 + stay * 0.3
    t = ss.two_way(x, hosp, stay)
    a = np.column_stack(
        [pd.get_dummies(hosp).to_numpy(float), pd.get_dummies(stay).to_numpy(float)]
    )
    fit = a @ np.linalg.lstsq(a, x.to_numpy(), rcond=None)[0]
    r2 = 1 - ((x - fit) ** 2).sum() / ((x - x.mean()) ** 2).sum()
    assert t["both"] == pytest.approx(r2, abs=1e-8)
    assert t["hospital_after_stay"] == pytest.approx(r2 - t["stay"], abs=1e-8)


def test_two_way_stops_if_it_does_not_settle():
    rng = np.random.default_rng(4)
    rows = [(h, s) for h in range(10) for s in range(5) if rng.random() < 0.6]
    hosp = pd.Series([r[0] for r in rows])
    stay = pd.Series([r[1] for r in rows])
    x = pd.Series(rng.normal(size=len(rows)))
    with pytest.raises(RuntimeError, match="did not settle"):
        ss.two_way(x, hosp, stay, max_iter=1)


def test_share_interval_brackets_the_share_and_is_reproducible():
    rng = np.random.default_rng(5)
    g = pd.Series(np.repeat(np.arange(60), 8))
    x = pd.Series(rng.normal(size=480)) + g.map(pd.Series(rng.normal(size=60)))
    low, high = ss.share_interval(x, g, reps=200, seed=1)
    share = ss.decompose(x, g)["share"]
    assert low < share < high
    assert (low, high) == ss.share_interval(x, g, reps=200, seed=1)
    with pytest.raises(ValueError, match="reps"):
        ss.share_interval(x, g, reps=1)


def test_resampled_share_with_every_hospital_once_is_the_share():
    rng = np.random.default_rng(6)
    g = pd.Series(rng.integers(0, 20, 300))
    x = pd.Series(rng.normal(size=300)) + g * 0.05
    sums = ss._hospital_sums(x, g)
    picked = np.arange(len(sums["n"]))
    assert ss._share_from_sums(sums, picked) == pytest.approx(ss.decompose(x, g)["share"])


def test_anova_icc_matches_the_balanced_closed_form():
    # With equal hospital sizes n, ICC(1) = (MSB - MSW) / (MSB + (n - 1) MSW).
    rng = np.random.default_rng(7)
    g = pd.Series(np.repeat(np.arange(40), 5))
    x = pd.Series(rng.normal(size=200)) + g.map(pd.Series(rng.normal(size=40)))
    a = ss.anova(x, g)
    msb, msw = a["ms_between"], a["ms_within"]
    assert a["icc"] == pytest.approx((msb - msw) / (msb + 4 * msw))


def test_hospital_noise_own_reliability_uses_each_hospitals_own_variance():
    x = pd.Series([0.0, 0.1, 0.2, 1.0, 1.5, 2.0])
    g = pd.Series(["A", "A", "A", "B", "B", "B"])
    t = ss.hospital_noise(x, g)
    sb = ss.anova(x, g)["sigma2_between"]
    own = pd.Series([0.01, 0.25], index=["A", "B"])  # variances with ddof=1
    assert t["own_variance"].tolist() == pytest.approx(own.tolist())
    assert t["own_reliability"].tolist() == pytest.approx((sb / (sb + own / 3)).tolist())
    # The noisier hospital is the less reliable one.
    assert t.loc["B", "own_reliability"] < t.loc["A", "own_reliability"]


def test_two_way_reports_the_correlation_of_the_fitted_effects():
    # Balanced grid: the fitted effects don't overlap, so their correlation over rows is 0.
    hosp = pd.Series(np.repeat(["A", "B", "C"], 4))
    stay = pd.Series(np.tile(["1", "2", "3", "4"], 3))
    x = hosp.map({"A": -1.0, "B": 0.0, "C": 1.0}) + stay.map(
        {"1": 0.0, "2": 0.5, "3": -0.5, "4": 0.0}
    )
    assert ss.two_way(x, hosp, stay)["effect_correlation"] == pytest.approx(0, abs=1e-9)
    # High-level hospitals do the low-level stays: the effects overlap negatively, which hides
    # part of the hospital differences until type of stay is fitted.
    pairs = [("A", "1"), ("A", "2"), ("B", "1"), ("B", "2"), ("B", "3"), ("C", "2"), ("C", "3")]
    hosp = pd.Series([h for h, _ in pairs])
    stay = pd.Series([s for _, s in pairs])
    x = hosp.map({"A": -1.0, "B": 0.0, "C": 1.0}) + stay.map({"1": 1.0, "2": 0.0, "3": -1.0})
    t = ss.two_way(x, hosp, stay)
    assert t["effect_correlation"] < 0
    assert t["hospital_after_stay"] > t["hospital"]


def _grouped(seed, k=50, n=6):
    rng = np.random.default_rng(seed)
    g = pd.Series(np.repeat(np.arange(k), n))
    x = pd.Series(rng.normal(size=k * n)) + g.map(pd.Series(rng.normal(size=k)))
    return x, g


def test_share_interval_by_cluster_resamples_whole_clusters():
    x, g = _grouped(8)
    state = g // 5  # ten clusters of five hospitals, alike within a cluster
    x = x + state.map(pd.Series(np.random.default_rng(80).normal(scale=2, size=10)))
    low, high = ss.share_interval(x, g, reps=200, seed=1, cluster=state)
    share = ss.decompose(x, g)["share"]
    assert low < share < high
    assert (low, high) == ss.share_interval(x, g, reps=200, seed=1, cluster=state)
    # Fewer, larger units to resample: wider than resampling hospitals.
    plain = ss.share_interval(x, g, reps=200, seed=1)
    assert high - low > plain[1] - plain[0]


def test_share_interval_needs_each_hospital_in_one_cluster():
    x, g = _grouped(9, k=4, n=3)
    cluster = pd.Series(np.arange(12) % 2)  # hospital 0 sits in two clusters
    with pytest.raises(ValueError, match="one cluster"):
        ss.share_interval(x, g, reps=10, cluster=cluster)


def test_weighted_share_counts_weights_as_copies():
    x, g = _grouped(10, k=6, n=4)
    w = np.tile([1.0, 2.0, 0.0, 3.0], 6)
    codes, k = ss._codes(g)
    keep = w > 0
    copies = np.repeat(np.arange(len(x)), w.astype(int))
    expected = ss.decompose(x.iloc[copies], g.iloc[copies])["share"]
    assert ss._weighted_share(x.to_numpy(), codes, k, w) == pytest.approx(expected)
    assert keep.sum() < len(x)


def test_crossed_interval_resamples_hospitals_and_types_of_stay():
    rng = np.random.default_rng(11)
    hosp = pd.Series(np.repeat(np.arange(40), 8))
    stay = pd.Series(np.tile(np.arange(8), 40))
    x = (
        pd.Series(rng.normal(scale=0.3, size=320))
        + hosp.map(pd.Series(rng.normal(size=40)))
        + stay.map(pd.Series(rng.normal(scale=0.5, size=8)))
    )
    low, high = ss.crossed_interval(x, hosp, stay, reps=200, seed=1)
    share = ss.decompose(x, hosp)["share"]
    assert low < share < high
    assert (low, high) == ss.crossed_interval(x, hosp, stay, reps=200, seed=1)
    with pytest.raises(ValueError, match="reps"):
        ss.crossed_interval(x, hosp, stay, reps=1)


def _pool(seed, k=30, stays=6):
    """Rows as in peer_check.analysis_pool: hospital, type of stay, discharges, payment."""
    rng = np.random.default_rng(seed)
    pool = pd.DataFrame(
        {
            "ccn": np.repeat([f"H{i:02d}" for i in range(k)], stays),
            "drg": np.tile([f"{s:03d}" for s in range(stays)], k),
            "n": rng.integers(11, 200, k * stays),
        }
    )
    level = pd.Series(np.exp(rng.normal(scale=0.3, size=k)), index=pool["ccn"].unique())
    weight = pd.Series(1000.0 * (1 + np.arange(stays)), index=pool["drg"].unique())
    noise = np.exp(rng.normal(scale=0.1, size=len(pool)))
    pool["pay"] = pool["ccn"].map(level) * pool["drg"].map(weight) * noise
    return pool


def test_rebuilt_share_with_every_hospital_once_is_the_leave_one_out_share():
    pool = _pool(12)
    tot = (pool["pay"] * pool["n"]).groupby(pool["drg"]).transform("sum")
    nn = pool["n"].groupby(pool["drg"]).transform("sum")
    x = np.log(pool["pay"] / ((tot - pool["pay"] * pool["n"]) / (nn - pool["n"])))
    arrays = ss._pool_arrays(pool)
    once = np.ones(arrays["hospitals"])
    assert ss._rebuilt_share(arrays, once, min_rows=2) == pytest.approx(
        ss.decompose(x, pool["ccn"])["share"]
    )


def test_rebuilt_share_leaves_every_copy_of_a_hospital_out_of_its_own_benchmark():
    pool = _pool(13, k=3, stays=2)
    arrays = ss._pool_arrays(pool)
    twice = np.array([2.0, 1.0, 1.0])  # hospital H00 drawn twice
    # Its benchmark is still H01 and H02 only, so its ratios are as with one copy.
    once = np.ones(3)
    x2 = ss._rebuilt_x(arrays, twice)
    x1 = ss._rebuilt_x(arrays, once)
    first = (pool["ccn"] == "H00").to_numpy()
    assert x2[first] == pytest.approx(x1[first])
    # Other hospitals' benchmarks now count H00 twice, so theirs change.
    assert not np.allclose(x2[~first], x1[~first])


def test_rebuilt_interval_brackets_the_share_and_keeps_hospitals_with_enough_rows():
    pool = _pool(14)
    low, high = ss.rebuilt_interval(pool, reps=100, seed=1, min_rows=2)
    arrays = ss._pool_arrays(pool)
    share = ss._rebuilt_share(arrays, np.ones(arrays["hospitals"]), min_rows=2)
    assert low < share < high
    assert (low, high) == ss.rebuilt_interval(pool, reps=100, seed=1, min_rows=2)
    with pytest.raises(ValueError, match="reps"):
        ss.rebuilt_interval(pool, reps=1)
    # A hospital with too few rows is a peer but has no rows of its own in the share.
    short = pd.concat([pool, pool.iloc[[0]].assign(ccn="SHORT")], ignore_index=True)
    a2 = ss._pool_arrays(short)
    assert ss._rebuilt_share(a2, np.ones(a2["hospitals"]), min_rows=2) != pytest.approx(
        ss._rebuilt_share(a2, np.ones(a2["hospitals"]), min_rows=1)
    )
