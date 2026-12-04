import numpy as np
import pandas as pd
import pytest

from hospital_analysis import blind_test as bt


def test_ruca_group_maps_codes_to_four_groups():
    got = bt.ruca_group(pd.Series(["1.0", "3.1", "4.0", "6", "7.2", "9.0", "10.0", None]))
    assert list(got) == [
        "metropolitan",
        "metropolitan",
        "micropolitan",
        "micropolitan",
        "small town",
        "small town",
        "rural",
        "unknown",
    ]


def test_grouped_folds_keep_each_group_in_one_fold():
    groups = pd.Series(list("aabbccddeeffgg"))
    folds = bt.grouped_folds(groups, k=3, seed=1)
    assert len(folds) == len(groups)
    assert (pd.Series(folds).groupby(groups.to_numpy()).nunique() == 1).all()
    assert set(folds) == {0, 1, 2}
    assert np.array_equal(folds, bt.grouped_folds(groups, k=3, seed=1))


def test_target_encode_shrinks_towards_the_training_mean():
    keys = pd.Series(["x", "x", "y", "y"])
    y = np.array([1, 1, 0, 0])
    got = bt.target_encode(keys, y, pd.Series(["x", "z"]), prior_weight=2)
    # x: (2 * 1 + 2 * 0.5) / (2 + 2) = 0.75; unseen z gets the training mean 0.5
    assert np.allclose(got, [0.75, 0.5])


def _toy(n=400, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.normal(size=n)
    y = (x + rng.normal(scale=0.5, size=n) > 1).astype(int)
    hosp = pd.Series(np.repeat(np.arange(n // 10), 10))
    keys = pd.Series(rng.choice(list("abcd"), size=n))
    return pd.DataFrame({"S:x": x, "P:noise": rng.normal(size=n)}), y, hosp, keys


@pytest.mark.parametrize("model", ["logit", "gbm"])
def test_cv_predict_learns_a_real_signal(model):
    X, y, hosp, _keys = _toy()
    folds = bt.grouped_folds(hosp, k=5, seed=0)
    p = bt.cv_predict(X, y, folds, model)
    assert p.shape == (len(y),) and ((p >= 0) & (p <= 1)).all()
    assert bt.scores(y, p)["roc_auc"] > 0.85


def test_cv_predict_with_target_encoding_and_no_features():
    X, y, hosp, keys = _toy()
    folds = bt.grouped_folds(hosp, k=5, seed=0)
    p = bt.cv_predict(X[[]], y, folds, "logit", keys=keys)
    assert p.shape == (len(y),)
    with pytest.raises(ValueError):
        bt.cv_predict(X[[]], y, folds, "logit")
    with pytest.raises(ValueError):
        bt.cv_predict(X, y, folds, "forest")


def test_block_columns_select_by_prefix():
    X = pd.DataFrame(columns=["S:a", "P:b", "H:c", "M:d"])
    assert bt.block_columns(X, "SP") == ["S:a", "P:b"]
    assert bt.block_columns(X, "SPHD") == ["S:a", "P:b", "H:c"]


def test_scores_and_top_decile():
    y = np.array([0] * 90 + [1] * 10)
    p = np.linspace(0, 1, 100)
    s = bt.scores(y, p)
    assert np.allclose([s["roc_auc"], s["pr_auc"], s["base_rate"]], [1.0, 1.0, 0.1])
    cal = bt.top_decile(y, p)
    assert cal["rows"] == 10 and cal["observed"] == 1.0
    assert np.isclose(cal["predicted"], p[-10:].mean())


def test_shuffle_within_keeps_group_totals():
    y = np.array([1, 0, 0, 1, 1, 0])
    g = np.array([0, 0, 0, 1, 1, 1])
    out = bt.shuffle_within(y, g, np.random.default_rng(0))
    assert out[:3].sum() == 1 and out[3:].sum() == 2


def test_shuffle_hospitals_moves_whole_vectors():
    X = pd.DataFrame({"H:a": [1.0, 1.0, 2.0, 3.0], "H:b": [10.0, 10.0, 20.0, 30.0]})
    hosp = pd.Series(["h1", "h1", "h2", "h3"])
    out = bt.shuffle_hospitals(X, hosp, np.random.default_rng(3))
    assert out.iloc[0].equals(out.iloc[1])  # one hospital, one vector
    assert (out["H:b"] == out["H:a"] * 10).all()  # rows stay whole
    assert sorted(out.drop_duplicates()["H:a"]) == [1.0, 2.0, 3.0]


def test_p_value_counts_ties():
    assert bt.p_value(0.5, np.array([0.1, 0.5, 0.6])) == 3 / 4


def test_split_half_correlation():
    hosp = np.repeat(np.arange(20), 10)
    flag = (hosp < 10).astype(float)  # half the hospitals flag everything
    assert np.isclose(bt.split_half(flag, hosp, splits=5, seed=0), 1.0)
    rng = np.random.default_rng(0)
    noise = rng.integers(0, 2, size=2000).astype(float)
    assert abs(bt.split_half(noise, np.repeat(np.arange(200), 10), splits=5, seed=0)) < 0.2


def test_split_half_skips_constant_splits():
    hosp = np.repeat(np.arange(5), 4)
    assert np.isnan(bt.split_half(np.zeros(20), hosp, splits=3, seed=0))


# ---------------------------------------------------------------- peer mix check (critique F1)


def _scored(pairs):
    return pd.MultiIndex.from_tuples(pairs, names=["ccn", "drg"])


def test_peer_level_fifths_rank_types_of_stay_by_their_hospitals_mean_level():
    # Five types of stay, each treated by one hospital; levels rise from a to e.
    level = pd.Series([0.0, 0.1, 0.2, 0.3, 0.4], index=list("abcde"))
    index = _scored([("a", "1"), ("b", "2"), ("c", "3"), ("d", "4"), ("e", "5")])
    got = bt.peer_level_fifths(index, level)
    assert list(got.index) == ["1", "2", "3", "4", "5"]
    assert list(got.astype(str)) == list(bt.FIFTHS)


def test_peer_level_fifths_give_a_missing_level_the_middle_level():
    # Hospital z has no level, so it counts as the middle hospital (centred level 0).
    level = pd.Series([-2.0, -1.0, 1.0, 2.0], index=list("abcd"))
    index = _scored([("a", "1"), ("b", "2"), ("z", "3"), ("c", "4"), ("d", "5")])
    got = bt.peer_level_fifths(index, level)
    assert got["3"] == "Q3"
    assert got["1"] == bt.FIFTHS[0]
    assert got["5"] == bt.FIFTHS[-1]


def test_flags_by_fifth_counts_rows_and_flags_per_thousand():
    sides = pd.Series(
        ["low", "normal", "high", "normal", "low"],
        index=_scored([("a", "1"), ("b", "1"), ("a", "2"), ("b", "2"), ("c", "2")]),
    )
    fifth = pd.Series(pd.Categorical(["Q1 low", "Q5 high"], categories=bt.FIFTHS), index=["1", "2"])
    got = bt.flags_by_fifth(sides, fifth)
    assert list(got.index) == list(bt.FIFTHS)
    assert got.loc["Q1 low", ["rows", "high", "low"]].tolist() == [2, 0, 1]
    assert got.loc["Q5 high", ["rows", "high", "low"]].tolist() == [3, 1, 1]
    assert got.loc["Q2", "rows"] == 0
    assert got.loc["Q1 low", "low per 1,000"] == 500.0
    assert round(got.loc["Q5 high", "high per 1,000"], 1) == 333.3


def test_level_adjusted_divides_each_payment_by_its_hospitals_expected_level():
    data = pd.DataFrame(
        {"ccn": ["a", "b", "c", "d"], "drg": ["1"] * 4, "pay": [100.0, 300.0, 400.0, 300.0]}
    )
    level = pd.Series(np.log([2.0, 3.0, 4.0, 9.0]), index=["a", "b", "c", "x"])
    got = bt.level_adjusted(data, level)
    # d has no level, so it gets the middle level of the hospitals in the data (log 3);
    # x is not in the data and does not count
    assert np.allclose(got["pay"], [50.0, 100.0, 100.0, 100.0])
    assert data["pay"].tolist() == [100.0, 300.0, 400.0, 300.0]  # the input is not changed
