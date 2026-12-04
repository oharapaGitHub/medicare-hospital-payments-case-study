"""Describe how a set of values is spread out."""

from bisect import bisect_right
from math import exp, log
from statistics import fmean, quantiles


def summarise(values):
    """Return the count, lowest, highest, average, median, percentiles and IQR.

    IQR [interquartile range] is the 75th percentile minus the 25th. A percentile between two
    values is worked out in proportion (linear interpolation), which is also the NumPy default.
    """
    if len(values) < 2:
        raise ValueError("Expected at least two values")
    cut = quantiles(values, n=100, method="inclusive")
    return {
        "count": len(values),
        "min": min(values),
        "p10": cut[9],
        "p25": cut[24],
        "median": cut[49],
        "average": fmean(values),
        "p75": cut[74],
        "p90": cut[89],
        "max": max(values),
        "iqr": cut[74] - cut[24],
    }


def log_edges(low, high, bins):
    """Return the edges of bins that are equally wide on a log scale."""
    if not 0 < low < high:
        raise ValueError("Expected two rising values above zero")
    width = (log(high) - log(low)) / bins
    return [low, *(exp(log(low) + i * width) for i in range(1, bins)), high]


def count_bins(values, edges):
    """Count the values in each bin. A value on an edge goes to the right, except the highest."""
    counts = [0] * (len(edges) - 1)
    for value in values:
        if not edges[0] <= value <= edges[-1]:
            raise ValueError(f"{value} is outside the bins")
        counts[min(bisect_right(edges, value), len(counts)) - 1] += 1
    return counts
