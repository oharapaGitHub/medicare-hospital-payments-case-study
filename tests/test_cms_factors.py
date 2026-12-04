"""Tests for the three CMS rural payment rules added to the CMS-expected level (3 December 2026).

Every value here is made up."""

from math import log

import numpy as np
import pandas as pd
import pytest

from hospital_analysis import cms_factors as cf


def test_the_rule_names_and_impact_columns_are_fixed():
    assert cf.RURAL == (
        "Sole Community Hospital",
        "Medicare-Dependent Hospital",
        "Low-volume adjustment",
    )
    assert cf.RURAL_COLUMNS == {
        "Provider Type": "ptype",
        "MDH Flag, CAA 2024": "mdh",
        "Low-Volume Hospital Payment Adjustment, CAA 2024": "lv",
    }


def test_rural_terms_flags_sch_and_mdh_and_logs_the_low_volume_adjustment():
    index = list("abcdef")
    got = cf.rural_terms(
        ptype=pd.Series(["16", "17", "0", "7", " 16 ", ""], index=index),
        mdh=pd.Series(["", "Y", "Y", "", "N", ""], index=index),
        lv=pd.Series([1.0, 1.25, np.nan, "1.1", "", 1.0], index=index),
    )
    assert list(got.columns) == list(cf.RURAL)
    assert list(got.index) == index
    # Provider types 16 and 17 are Sole Community Hospitals; 7 (Rural Referral Center) is not.
    assert got[cf.RURAL[0]].tolist() == [1, 1, 0, 0, 1, 0]
    assert got[cf.RURAL[1]].tolist() == [0, 1, 1, 0, 0, 0]
    # The low-volume adjustment multiplies payment, so it enters as a log; blank = none (log 1).
    assert got[cf.RURAL[2]].tolist() == pytest.approx([0, log(1.25), 0, log(1.1), 0, 0])
    assert (got.dtypes == float).all()


def test_rural_terms_refuses_a_low_volume_adjustment_below_one():
    with pytest.raises(ValueError, match="low-volume"):
        cf.rural_terms(pd.Series(["0"]), pd.Series([""]), pd.Series([0.9]))


def test_a_hospital_missing_from_the_impact_file_gets_no_rural_terms_not_zeros():
    # After a reindex, a hospital with no Impact File row has NaN in every column.
    got = cf.rural_terms(
        pd.Series(["16", np.nan], index=["a", "b"]),
        pd.Series(["Y", np.nan], index=["a", "b"]),
        pd.Series([1.25, np.nan], index=["a", "b"]),
    )
    assert got.loc["a"].tolist() == pytest.approx([1, 1, log(1.25)])
    assert got.loc["b"].isna().all()


def test_the_other_modules_read_the_rural_columns_from_here():
    from hospital_analysis import charts_area as ca
    from hospital_analysis import state_check as sc

    for columns in (ca.IMPACT_COLUMNS, sc.IMPACT_COLUMNS):
        assert cf.RURAL_COLUMNS.items() <= columns.items()


# ---------------------------------------------------------------- uncompensated care (eighth term)


def _ucp_file(path, rows):
    header = "Provider Number\tName\tUCP Per Claim Amount\tOther"
    lines = ["Made-up title\t\t\t", header, *["\t".join(r) for r in rows]]
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")
    return path


def test_read_ucp_per_claim_reads_dollars_by_ccn_and_never_the_name(tmp_path, monkeypatch):
    path = _ucp_file(
        tmp_path / "i.txt",
        [["010001", "Secret", "1200.5", "x"], [" 010002 ", "Other", "", "y"], ["", "", "", ""]],
    )
    seen = {}
    real = pd.read_csv

    def spy(*args, **kwargs):
        seen["usecols"] = kwargs.get("usecols")
        return real(*args, **kwargs)

    monkeypatch.setattr(cf.pd, "read_csv", spy)
    got = cf.read_ucp_per_claim(path)
    assert "Name" not in seen["usecols"]
    assert got.to_dict() == {"010001": 1200.5, "010002": 0.0}  # blank = no UCP


def test_calendar_2024_ucp_blends_three_quarters_fy2024_and_a_quarter_fy2025():
    fy24 = pd.Series({"a": 1000.0, "b": 400.0})
    fy25 = pd.Series({"a": 2000.0, "c": 800.0})
    got = cf.calendar_2024_ucp(fy24, fy25)
    # A hospital missing from one year's file had no UCP in that year (an assumption).
    assert got.to_dict() == pytest.approx({"a": 1250.0, "b": 300.0, "c": 200.0})


def test_net_of_ucp_takes_each_hospitals_amount_off_both_payments():
    rows = pd.DataFrame(
        {
            "ccn": ["a", "a", "b", "z"],
            "drg": ["D1", "D2", "D1", "D1"],
            "pay": [10000.0, 5000.0, 8000.0, 9000.0],
            "medicare": [8000.0, 4000.0, 6000.0, 7000.0],
        }
    )
    ucp = pd.Series({"a": 1000.0, "b": 0.0})
    net, dropped = cf.net_of_ucp(rows, ucp)
    assert net["pay"].tolist() == [9000.0, 4000.0, 8000.0, 9000.0]
    assert net["medicare"].tolist() == [7000.0, 3000.0, 6000.0, 7000.0]
    assert net.columns.tolist() == rows.columns.tolist()
    assert dropped == 0
    # z is missing from the Impact File: no UCP taken off (an assumption, stated in the docstring).
    assert rows["pay"].tolist() == [10000.0, 5000.0, 8000.0, 9000.0]  # the input is unchanged


def test_net_of_ucp_drops_rows_whose_payment_is_not_above_the_ucp_amount():
    rows = pd.DataFrame(
        {
            "ccn": ["a", "a"],
            "drg": ["D1", "D2"],
            "pay": [5000.0, 1500.0],
            "medicare": [4000.0, 900.0],
        }
    )
    net, dropped = cf.net_of_ucp(rows, pd.Series({"a": 1000.0}))
    assert net["drg"].tolist() == ["D1"] and dropped == 1


def test_net_of_ucp_scale_takes_off_that_share_of_the_amount():
    rows = pd.DataFrame(
        {
            "ccn": ["a", "b"],
            "drg": ["D1", "D1"],
            "pay": [5000.0, 3000.0],
            "medicare": [4000.0, 2000.0],
        }
    )
    ucp = pd.Series({"a": 1000.0, "b": 0.0})
    net, dropped = cf.net_of_ucp(rows, ucp, scale=0.7)
    assert net["pay"].tolist() == pytest.approx([4300.0, 3000.0])
    assert net["medicare"].tolist() == pytest.approx([3300.0, 2000.0])
    assert dropped == 0
    # The default is the whole amount.
    assert cf.net_of_ucp(rows, ucp)[0]["pay"].tolist() == [4000.0, 3000.0]


def test_net_of_ucp_drops_a_row_whose_payment_equals_the_amount():
    rows = pd.DataFrame(
        {
            "ccn": ["a", "a"],
            "drg": ["D1", "D2"],
            "pay": [1000.0, 1000.01],
            "medicare": [1500.0, 1500.0],
        }
    )
    net, dropped = cf.net_of_ucp(rows, pd.Series({"a": 1000.0}))
    assert net["drg"].tolist() == ["D2"] and dropped == 1  # net payment of exactly 0 is dropped


def test_net_of_ucp_rejects_a_negative_scale():
    rows = pd.DataFrame({"ccn": ["a"], "drg": ["D1"], "pay": [5000.0], "medicare": [4000.0]})
    with pytest.raises(ValueError, match="scale"):
        cf.net_of_ucp(rows, pd.Series({"a": 1000.0}), scale=-0.1)


@pytest.mark.parametrize("column", ["pay", "medicare"])
def test_net_of_ucp_refuses_missing_payments_instead_of_dropping_them(column):
    rows = pd.DataFrame(
        {
            "ccn": ["a", "a"],
            "drg": ["D1", "D2"],
            "pay": [5000.0, 6000.0],
            "medicare": [4000.0, 5000.0],
        }
    )
    rows.loc[1, column] = np.nan
    with pytest.raises(ValueError, match="missing"):
        cf.net_of_ucp(rows, pd.Series({"a": 1000.0}))
