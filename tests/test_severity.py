from fractions import Fraction
from itertools import product

import pytest

from hospital_analysis.severity import LEVELS, mcc_share_range


def test_exactly_10_points_is_not_more_than_10_points():
    shown = {"MCC": 12, "CC": 18}
    assert 12 / 30 - 12 / 40 > 0.1  # rounding gets this wrong
    assert mcc_share_range(shown) == Fraction(1, 10)
    assert mcc_share_range({"CC": 90}) == Fraction(1, 10)
    assert mcc_share_range({"CC": 89}) > Fraction(1, 10)


@pytest.mark.parametrize(
    "shown",
    [
        {"MCC": 11},
        {"CC": 11},
        {"Neither": 40},
        {"MCC": 30, "CC": 20},
        {"MCC": 30, "Neither": 20},
        {"CC": 30, "Neither": 20},
        {"MCC": 5000, "CC": 11, "Neither": 11},
    ],
)
def test_range_matches_trying_every_possible_hidden_count(shown):
    hidden = sorted(LEVELS - set(shown))
    shares = []
    for counts in product(range(11), repeat=len(hidden)):
        stays = shown | dict(zip(hidden, counts, strict=True))
        shares.append(Fraction(stays["MCC"], sum(stays.values())))
    assert mcc_share_range(shown) == max(shares) - min(shares)


@pytest.mark.parametrize(
    "shown", [{}, {"MCC": 10}, {"CC": 0}, {"Other": 20}, {"MCC": 12, "CC": 5}, {"MCC": 5, "CC": 12}]
)
def test_impossible_input_is_rejected(shown):
    with pytest.raises(ValueError, match="more than 10 discharges"):
        mcc_share_range(shown)
