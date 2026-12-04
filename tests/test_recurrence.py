"""Tests for the 2023 recurrence check (notebook 15). Every test uses small made-up data; the
CCN [CMS Certification Number] values here are invented."""

import numpy as np
import pandas as pd
import pytest

from hospital_analysis import recurrence as rc

HEADER = (
    "Rndrng_Prvdr_CCN,Rndrng_Prvdr_Org_Name,Rndrng_Prvdr_City,Rndrng_Prvdr_St,"
    "Rndrng_Prvdr_State_FIPS,Rndrng_Prvdr_Zip5,Rndrng_Prvdr_State_Abrvtn,Rndrng_Prvdr_RUCA,"
    "Rndrng_Prvdr_RUCA_Desc,DRG_Cd,DRG_Desc,Tot_Dschrgs,Avg_Submtd_Cvrd_Chrg,Avg_Tot_Pymt_Amt,"
    "Avg_Mdcr_Pymt_Amt"
)


def test_read_rows_keeps_codes_as_text_and_never_reads_names(tmp_path):
    p = tmp_path / "rows.csv"
    p.write_text(
        HEADER
        + "\n"
        + '010001,Made Up,Town,1 Road,01,36301,AL,2,"desc, x",003,"ECMO",11,100.5,50,40\n'
    )
    d = rc.read_rows(p)
    assert list(d.columns) == ["ccn", "state", "drg", "n", "charge", "pay", "medicare", "desc"]
    assert d.loc[0, "ccn"] == "010001" and d.loc[0, "drg"] == "003"
    assert d.loc[0, "n"] == 11 and d.loc[0, "pay"] == 50.0


def impact_text(year, rows):
    cols = [
        "Provider Number",
        "Name",
        f"FY {year} Wage Index",
        "Cost of Living Adjustment",
        "TCHOP",
        "DSHOPP",
        "Provider Type",
        "Low Volume Hospital Adjustment",
    ]
    lines = [f"FY {year} title", "\t".join(cols)]
    lines += ["\t".join(r) for r in rows]
    return "\n".join(lines) + "\n"


def test_read_factors_before_caa_maps_mdh_from_provider_type(tmp_path):
    p = tmp_path / "impact.txt"
    p.write_text(
        impact_text(
            2024,
            [
                ["A1", "x", "1.0", "1.0", "", "", "14", ""],
                ["A2", "x", "2.0", "1.0", "0.1", "0.2", "16", "1.25"],
                ["A3", "x", "1.0", "1.0", "", "", "15", ""],
            ],
        )
    )
    f = rc.read_factors_before_caa(p)
    assert list(f.index) == ["A1", "A2", "A3"]
    assert f.loc["A1", "Medicare-Dependent Hospital"] == 1.0
    assert f.loc["A3", "Medicare-Dependent Hospital"] == 1.0
    assert f.loc["A2", "Medicare-Dependent Hospital"] == 0.0
    assert f.loc["A2", "Sole Community Hospital"] == 1.0
    assert f.loc["A2", "Wage index"] == pytest.approx(np.log(2.0))
    assert f.loc["A2", "Teaching (IME)"] == pytest.approx(np.log1p(0.1))
    assert f.loc["A2", "Low-volume adjustment"] == pytest.approx(np.log(1.25))
    assert f.loc["A1", "Teaching (IME)"] == 0.0


def test_with_fallback_fills_only_missing_hospitals():
    a = pd.DataFrame({"x": [1.0, 2.0]}, index=pd.Index(["A", "B"], name="ccn"))
    b = pd.DataFrame({"x": [9.0, 3.0]}, index=pd.Index(["B", "C"], name="ccn"))
    out = rc.with_fallback(a, b)
    assert out["x"].to_dict() == {"A": 1.0, "B": 2.0, "C": 3.0}


def test_changed_codes_finds_new_deleted_and_renamed():
    a = pd.DataFrame({"drg": ["001", "002", "003"], "desc": ["X", "Y", "Z"]})
    b = pd.DataFrame({"drg": ["001", "002", "004"], "desc": ["X", "Y NEW", "W"]})
    assert rc.changed_codes(a, b) == ["002", "003", "004"]


def test_changed_codes_ignores_case_and_spaces():
    a = pd.DataFrame({"drg": ["001"], "desc": ["Heart  failure"]})
    b = pd.DataFrame({"drg": ["001"], "desc": ["HEART FAILURE "]})
    assert rc.changed_codes(a, b) == []


def test_wilson_interval():
    lo, hi = rc.wilson(5, 10)
    assert lo == pytest.approx(0.2366, abs=1e-3) and hi == pytest.approx(0.7634, abs=1e-3)
    assert rc.wilson(0, 0) == (np.nan, np.nan) or all(np.isnan(rc.wilson(0, 0)))


def joined():
    """Six hospitals; 2024 side and 2023 side per row (NaN = not comparable in 2023)."""
    return pd.DataFrame(
        {
            "ccn": ["A", "A", "B", "B", "C", "C", "D", "D", "E", "E", "F", "F"],
            "side24": [
                "high",
                "normal",
                "high",
                "normal",
                "high",
                "normal",
                "low",
                "normal",
                "normal",
                "normal",
                "high",
                "normal",
            ],
            "side23": [
                "high",
                "normal",
                "normal",
                "high",
                "low",
                "normal",
                "low",
                "normal",
                "normal",
                "normal",
                np.nan,
                "normal",
            ],
        }
    )


def test_recurrence_counts_rate_base_and_lift():
    r = rc.recurrence(joined(), "high")
    # 2024 high: A, B, C comparable (F not); A recurs, C flips to low
    assert r["flags 2024"] == 4
    assert r["comparable"] == 3
    assert r["recur"] == 1
    assert r["opposite side"] == 1
    assert r["rate"] == pytest.approx(1 / 3)
    # base: comparable rows unflagged in 2024: 7 rows (A,B,C,D,E,E,F normals), 1 high in 2023
    assert r["base comparable"] == 7
    assert r["base hits"] == 1
    assert r["base rate"] == pytest.approx(1 / 7)
    assert r["lift"] == pytest.approx((1 / 3) / (1 / 7))


def test_recurrence_low_side():
    r = rc.recurrence(joined(), "low")
    assert (r["comparable"], r["recur"], r["base hits"]) == (1, 1, 0)
    assert np.isinf(r["lift"]) or np.isnan(r["lift"]) or r["lift"] > 0


def test_recurrence_base_restricted_to_same_hospitals():
    r = rc.recurrence(joined(), "high", same_hospitals=True)
    # hospitals with a comparable 2024 high flag: A, B, C -> their normals: 3 rows, 1 high (B)
    assert r["base comparable"] == 3
    assert r["base hits"] == 1


def test_bootstrap_lift_is_reproducible_and_brackets_estimate():
    rng = np.random.default_rng(0)
    n = 400
    d = pd.DataFrame(
        {
            "ccn": rng.integers(0, 80, n).astype(str),
            "side24": np.where(rng.random(n) < 0.2, "high", "normal"),
        }
    )
    hit = np.where(d["side24"] == "high", rng.random(n) < 0.5, rng.random(n) < 0.1)
    d["side23"] = np.where(hit, "high", "normal")
    lo, hi = rc.bootstrap_lift(d, "high", n_boot=300, seed=1)
    lo2, hi2 = rc.bootstrap_lift(d, "high", n_boot=300, seed=1)
    est = rc.recurrence(d, "high")["lift"]
    assert (lo, hi) == (lo2, hi2)
    assert lo < est < hi


def test_sides_table_marks_unscored_rows_as_missing():
    scored = pd.MultiIndex.from_tuples([("A", "1"), ("A", "2"), ("B", "1")], names=["ccn", "drg"])
    fired = pd.DataFrame(
        {"side": ["high"]}, index=pd.MultiIndex.from_tuples([("A", "2")], names=["ccn", "drg"])
    )
    s = rc.sides(scored, fired)
    assert s.to_dict() == {("A", "1"): "normal", ("A", "2"): "high", ("B", "1"): "normal"}


def test_standardised_lift_uses_base_rate_within_each_stratum():
    d = pd.DataFrame(
        {
            "ccn": list("ABCDEFGH"),
            "drg": ["1", "1", "1", "1", "2", "2", "2", "2"],
            "side24": ["high", "normal", "normal", "normal", "high", "normal", "normal", "normal"],
            "side23": ["high", "high", "normal", "normal", "normal", "normal", "normal", "normal"],
        }
    )
    r = rc.standardised_lift(d, "high", "drg")
    # expected recurrences: DRG 1 base 1/3, DRG 2 base 0 -> 1/3; observed 1 -> ratio 3
    assert r["observed"] == 1
    assert r["expected"] == pytest.approx(1 / 3)
    assert r["lift"] == pytest.approx(3.0)
    assert r["flags without a base"] == 0


def test_read_factors_before_caa_without_low_volume_column_means_none(tmp_path):
    p = tmp_path / "impact.txt"
    text = impact_text(2023, [["A1", "x", "1.0", "1.0", "", "", "16", ""]])
    lines = [line.rsplit("\t", 1)[0] for line in text.strip().split("\n")]
    p.write_text("\n".join(lines) + "\n")
    f = rc.read_factors_before_caa(p)
    assert f.loc["A1", "Low-volume adjustment"] == 0.0
