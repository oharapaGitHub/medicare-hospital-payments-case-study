"""Answers worked out by hand. Written before the code."""

import math

import pytest

from hospital_analysis.distribution import count_bins, log_edges, summarise


def test_summarise_gives_every_statistic_for_values_in_any_order():
    # 0, 10, ... 100, then 1,000 in place of 100: the average moves, but the median doesn't.
    values = [1_000, 50, 0, 90, 10, 80, 20, 70, 30, 60, 40]
    assert summarise(values) == pytest.approx(
        {
            "count": 11,
            "min": 0,
            "p10": 10,
            "p25": 25,
            "median": 50,
            "average": 1_450 / 11,
            "p75": 75,
            "p90": 90,
            "max": 1_000,
            "iqr": 50,
        }
    )


def test_summarise_finds_percentiles_between_two_values():
    result = summarise([1, 2, 3, 4])
    assert (result["p10"], result["p25"]) == pytest.approx((1.3, 1.75))
    assert (result["median"], result["iqr"]) == pytest.approx((2.5, 1.5))


def test_summarise_needs_at_least_two_values():
    with pytest.raises(ValueError, match="two"):
        summarise([1])


def test_log_edges_are_the_same_distance_apart_on_a_log_scale():
    assert log_edges(1, 1_000, 3) == pytest.approx([1, 10, 100, 1_000])


def test_log_edges_keep_the_exact_lowest_and_highest_values():
    # exp(log(x)) isn't exactly x for either of these.
    low, high = 0.1, 19.9
    assert math.exp(math.log(low)) != low and math.exp(math.log(high)) != high
    edges = log_edges(low, high, 40)
    assert (edges[0], edges[-1], len(edges)) == (low, high, 41)


@pytest.mark.parametrize(("low", "high"), [(0, 1), (-1, 1), (2, 2), (3, 2)])
def test_log_edges_need_two_rising_values_above_zero(low, high):
    with pytest.raises(ValueError, match="above zero"):
        log_edges(low, high, 3)


def test_count_bins_counts_every_value_once():
    # A value on an edge goes in the bin to its right, except the highest value.
    assert count_bins([1, 2, 10, 10, 99, 100, 1_000], [1, 10, 100, 1_000]) == [2, 3, 2]
    assert count_bins([10], [1, 10, 100, 1_000]) == [0, 1, 0]


@pytest.mark.parametrize("value", [0.5, 1_001])
def test_count_bins_rejects_a_value_outside_the_bins(value):
    with pytest.raises(ValueError, match="outside"):
        count_bins([value], [1, 10, 1_000])
