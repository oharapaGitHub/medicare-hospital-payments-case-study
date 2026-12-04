"""Tests for the outlier share (OUTFACT_F) shown beside the flags as context (notebook 08).

Every value here is made up."""

from math import log

import numpy as np
import pandas as pd
import pytest

from hospital_analysis import outlier_share as os_


def impact_text(rows):
    head = [
        "Provider Number",
        "Name",
        "FY 2025 Wage Index",
        "OUTFACT_F",
        "COUTFACT_F",
    ]
    lines = ["A title line", "\t".join(head)] + ["\t".join(r) for r in rows]
    return "\n".join(lines) + "\n"


def test_read_outlier_shares_keeps_blanks_as_missing_and_strips_ccns(tmp_path):
    path = tmp_path / "impact.txt"
    path.write_text(
        impact_text(
            [
                ["010001", "Somewhere", "1.0", "0.02", "0.01"],
                [" 010002 ", "Elsewhere", "1.1", "", " 0 "],
                ["", "", "", "", ""],  # a blank line at the end of the file
            ]
        ),
        encoding="latin-1",
    )
    got = os_.read_outlier_shares(path)
    assert list(got.index) == ["010001", "010002"]
    assert list(got.columns) == ["operating", "capital"]
    assert got.loc["010001"].tolist() == pytest.approx([0.02, 0.01])
    assert np.isnan(got.loc["010002", "operating"])  # blank stays blank, not 0
    assert got.loc["010002", "capital"] == 0


def test_read_outlier_shares_never_reads_the_name_column(tmp_path, monkeypatch):
    path = tmp_path / "impact.txt"
    path.write_text(impact_text([["010001", "Secret", "1.0", "0.02", "0.01"]]))
    seen = {}
    real = pd.read_csv

    def spy(*args, **kwargs):
        seen["usecols"] = kwargs.get("usecols")
        return real(*args, **kwargs)

    monkeypatch.setattr(os_.pd, "read_csv", spy)
    os_.read_outlier_shares(path)
    assert "Name" not in seen["usecols"]


def test_describe_counts_blanks_and_zeros_and_gives_quartiles():
    s = pd.Series([0.0, 0.0, 0.01, 0.02, 0.03, 0.04, np.nan])
    d = os_.describe(s)
    assert d["hospitals"] == 7
    assert d["blank"] == 1
    assert d["zero share"] == pytest.approx(2 / 6)  # of the hospitals with a value
    assert d["median"] == pytest.approx(0.015)
    assert d["25th percentile"] == pytest.approx(0.0025)
    assert d["75th percentile"] == pytest.approx(0.0275)
    assert d["maximum"] == pytest.approx(0.04)
    assert d["mean"] == pytest.approx(0.1 / 6)


def test_with_outlier_term_adds_log_one_plus_share_with_blanks_as_zero():
    factors = pd.DataFrame({"a": [1.0, 2.0, 3.0]}, index=["x", "y", "z"])
    share = pd.Series([0.1, np.nan, 0.5, 0.2], index=["x", "y", "z", "not analysed"])
    got = os_.with_outlier_term(factors, share)
    assert list(got.columns) == ["a", os_.TERM]
    assert list(got.index) == ["x", "y", "z"]
    assert got[os_.TERM].tolist() == pytest.approx([log(1.1), 0, log(1.5)])


def test_with_outlier_term_gives_zero_to_hospitals_missing_from_the_file():
    factors = pd.DataFrame({"a": [1.0, 2.0]}, index=["x", "y"])
    got = os_.with_outlier_term(factors, pd.Series([0.1], index=["x"]))
    assert got[os_.TERM].tolist() == pytest.approx([log(1.1), 0])


def fired_rows():
    index = pd.MultiIndex.from_tuples(
        [("a", "1"), ("a", "2"), ("b", "1"), ("c", "3")], names=["ccn", "drg"]
    )
    return pd.DataFrame({"side": ["high", "low", "high", "low"]}, index=index)


def test_flag_groups_splits_hospitals_by_what_fires():
    g = os_.flag_groups(fired_rows(), ["a", "b", "c", "d", "e"])
    assert list(g) == list(os_.GROUPS)
    assert g["No row firing"] == ["d", "e"]
    assert g["At least one row firing"] == ["a", "b", "c"]
    assert g["At least one high row"] == ["a", "b"]
    assert g["At least one low row"] == ["a", "c"]


def test_flag_groups_refuses_a_firing_hospital_outside_the_analysis():
    with pytest.raises(ValueError, match="not in the analysis"):
        os_.flag_groups(fired_rows(), ["a", "b"])


def test_compare_groups_describes_each_group_against_the_middle_of_all():
    share = pd.Series([0.01, 0.02, 0.03, 0.04, np.nan], index=list("abcde"))
    groups = {"low pair": ["a", "b"], "high pair": ["c", "d", "e"]}
    t = os_.compare_groups(share, groups)
    assert list(t.index) == ["low pair", "high pair"]
    assert t.loc["low pair", "hospitals"] == 2
    assert t.loc["high pair", "blank"] == 1
    assert t.loc["low pair", "median"] == pytest.approx(0.015)
    assert t.loc["high pair", "median"] == pytest.approx(0.035)
    # The median of all hospitals with a value is 0.025.
    assert t.loc["low pair", "share above the median of all"] == 0
    assert t.loc["high pair", "share above the median of all"] == 1


def test_compare_groups_handles_an_empty_group():
    share = pd.Series([0.01, 0.02], index=["a", "b"])
    t = os_.compare_groups(share, {"none": []})
    assert t.loc["none", "hospitals"] == 0
    assert np.isnan(t.loc["none", "median"])
    assert np.isnan(t.loc["none", "share above the median of all"])


def test_beside_flags_adds_each_hospitals_outlier_share_and_its_percentile():
    index = pd.MultiIndex.from_tuples(
        [("h1", "D1"), ("h1", "D2"), ("h3", "D1"), ("h9", "D1")], names=["ccn", "drg"]
    )
    fired = pd.DataFrame({"side": ["high", "low", "high", "low"]}, index=index)
    share = pd.Series([0.01, 0.02, 0.05, 0.10, np.nan], index=["h0", "h1", "h2", "h3", "h4"])
    analysed = ["h0", "h1", "h2", "h3", "h9"]
    got = os_.beside_flags(fired, share, analysed)
    assert list(got.columns) == ["side", os_.BESIDE, os_.PERCENTILE]
    assert got[os_.BESIDE].tolist()[:3] == [0.02, 0.02, 0.10]
    # h9 has no Impact File row: no share, no percentile (not zero).
    assert np.isnan(got[os_.BESIDE].iloc[3]) and np.isnan(got[os_.PERCENTILE].iloc[3])
    # Percentile among the analysed hospitals with a share (h0, h1, h2, h3): h1 is 2nd of 4.
    assert got[os_.PERCENTILE].tolist()[:3] == pytest.approx([50.0, 50.0, 100.0])
    assert got["side"].tolist() == fired["side"].tolist()
