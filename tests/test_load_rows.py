"""Tests for the shared row loader (the rows, filters and peer comparison the notebooks use)."""

from statistics import median

import duckdb
import numpy as np
import pandas as pd
import pytest

from hospital_analysis import load_rows as lr

COLUMNS = ["ccn", "state", "drg", "n", "pay", "charge"]


def made_up():
    """Hospital D has two rows, one too few, so it's left out but still counts as a peer. Type 003
    has exactly the minimum number of hospitals, and types 004 and 005 have one too few."""
    return pd.DataFrame(
        [("A", "XX", "001", 10, 100, 300), ("B", "XX", "001", 30, 200, 500),
         ("C", "XX", "001", 20, 400, 900), ("D", "XX", "001", 40, 300, 800),
         ("A", "XX", "002", 10, 200, 800), ("B", "XX", "002", 10, 100, 100),
         ("C", "XX", "002", 10, 100, 100), ("D", "XX", "002", 10, 100, 100),
         ("A", "XX", "003", 10, 400, 1600), ("B", "XX", "003", 10, 100, 100),
         ("C", "XX", "003", 10, 100, 100),
         ("A", "XX", "004", 10, 100, 100), ("B", "XX", "004", 10, 100, 100),
         # B's row has too few discharges
         ("A", "XX", "005", 10, 100, 100), ("B", "XX", "005", 9, 100, 100),
         ("C", "XX", "005", 10, 100, 100),
         # a changed code, and Maryland
         ("A", "XX", "453", 10, 100, 100), ("B", "XX", "453", 10, 100, 100),
         ("C", "XX", "453", 10, 100, 100),
         ("M", "MD", "001", 10, 9000, 9000), ("M", "MD", "002", 10, 9000, 9000),
         ("M", "MD", "003", 10, 9000, 9000)],
        columns=COLUMNS,
    )  # fmt: skip


def test_compare_keeps_the_right_rows_and_works_out_peers_and_levels_by_hand():
    d = lr.compare(made_up(), 10, 3, 3).set_index(["ccn", "drg"])
    assert sorted(set(d.index)) == [(h, t) for h in "ABC" for t in ("001", "002", "003")]
    a1 = d.loc[("A", "001")]
    # A's other gaps are log(2) and log(4) for payments, and log(8) and log(16) for charges.
    for col, value, peers, level in (
        ("pay", 100, (30 * 200 + 20 * 400 + 40 * 300) / 90, np.log(8) / 2),
        ("charge", 300, (30 * 500 + 20 * 900 + 40 * 800) / 90, np.log(128) / 2),
    ):
        assert np.isclose(a1[f"{col}_peers"], peers)
        assert np.isclose(a1[f"{col}_gap"], np.log(value / peers))
        assert np.isclose(a1[f"{col}_level"], level)
        assert np.isclose(a1[f"{col}_left"], np.log(value / peers) - level)


def test_compare_matches_a_row_by_row_recalculation_on_uneven_data():
    rng = np.random.default_rng(1)
    rows = [
        (h, "XX", t, int(rng.integers(11, 90)), rng.uniform(1, 9), rng.uniform(1, 99))
        for h in "ABCDEF"
        for t in ("001", "002", "003", "004", "005")
    ]
    d = lr.compare(pd.DataFrame(rows, columns=COLUMNS), 11, 2, 2).set_index(["ccn", "drg"])
    assert len(d) == len(rows)
    for at, col in ((4, "pay"), (5, "charge")):
        gaps = {}
        for row in rows:
            peers = [x for x in rows if x[2] == row[2] and x[0] != row[0]]
            average = sum(x[3] * x[at] for x in peers) / sum(x[3] for x in peers)
            gaps[row[0], row[2]] = np.log(row[at] / average)
        for (h, t), gap in gaps.items():
            level = median(v for (h2, t2), v in gaps.items() if h2 == h and t2 != t)
            assert np.isclose(d.loc[(h, t), f"{col}_level"], level)
            assert np.isclose(d.loc[(h, t), f"{col}_left"], gap - level)


def test_compare_uses_the_settings_of_the_real_results():
    assert lr.compare.__defaults__ == (11, 10, 10)


def test_changed_codes_are_the_21_from_notebook_02():
    deleted, renamed = {453, 454, 455, 459, 460}, {276, 834, 835, 836}
    added = {317, 402, *range(426, 431), 447, 448, 450, 451, 850}
    assert len(lr.CHANGED) == 21
    assert set(map(int, lr.CHANGED)) == deleted | added | renamed
    assert lr.UNUSUAL == "450289"


def test_between_is_the_share_of_variation_between_groups():
    t = pd.DataFrame({"ccn": list("aabb"), "g": list("xyxy"), "pay_gap": [0, 2, 2, 4]})
    assert lr.between(t) == 0.5  # hospital averages 1 and 3 vary by 1; all four values by 2
    t["pay_gap"] = [0, 0, 2, 2]
    assert lr.between(t) == 1 and lr.between(t, group="g") == 0
    # Uneven groups: hospital averages 1 (three rows) and 5 (one row) vary by 3; values by 4.5.
    t = pd.DataFrame({"ccn": list("aaab"), "pay_gap": [1, 2, 3, 4], "v": [0, 0, 3, 5]})
    assert np.isclose(lr.between(t, "v"), 3 / 4.5)


def test_metro_is_ruca_codes_1_to_3():
    ruca = pd.Series(["1.0", "3.1", "4.0", "10.6", "2"])
    assert lr.is_metro(ruca).tolist() == [True, True, False, False, True]


@pytest.fixture
def tiny_db(tmp_path):
    """A made-up database with the three tables and the CMS column names the loader reads."""
    path = tmp_path / "tiny.duckdb"
    rows = made_up()
    with duckdb.connect(str(path)) as con:
        inpatient = pd.DataFrame(
            {
                "Rndrng_Prvdr_CCN": rows["ccn"],
                "Rndrng_Prvdr_State_Abrvtn": rows["state"],
                "Rndrng_Prvdr_RUCA": ["1.0", "4.0"] * 11,
                "DRG_Cd": rows["drg"],
                "Tot_Dschrgs": rows["n"],
                "Avg_Submtd_Cvrd_Chrg": rows["charge"].astype(float),
                "Avg_Tot_Pymt_Amt": rows["pay"].astype(float),
                "Avg_Mdcr_Pymt_Amt": rows["pay"] * 0.75,
                "Unused": 0,
            }
        )
        geography = pd.DataFrame(
            {
                "Rndrng_Prvdr_Geo_Lvl": ["National", "National", "State"],
                "DRG_Cd": ["001", "002", "001"],
                "DRG_Desc": ["ONE", "TWO", "ONE"],
                "Tot_Dschrgs": [100, 40, 7],
                "Avg_Tot_Pymt_Amt": [250.0, 120.0, 1.0],
                "Avg_Mdcr_Pymt_Amt": [200.0, 100.0, 1.0],
            }
        )
        con.register("i", inpatient)
        con.register("g", geography)
        con.execute("CREATE TABLE inpatient AS SELECT * FROM i")
        con.execute("CREATE TABLE inpatient_geography AS SELECT * FROM g")
    return path


def test_load_screen_reads_the_rows_and_compares_them(tiny_db):
    screen = lr.load_screen(tiny_db, min_n=10, min_hospitals=3, min_rows=3)
    main, geo, base = screen["main"], screen["geo"], screen["base"]
    assert list(main.columns) == [
        "ccn", "state", "ruca", "drg", "n", "charge", "pay", "medicare", "metro", "other",
        "other_share",
    ]  # fmt: skip
    assert len(main) == 22 and main["metro"].tolist() == [True, False] * 11
    assert np.allclose(main["other"], main["pay"] * 0.25)
    assert np.allclose(main["other_share"], 0.25)
    assert geo.to_dict("list") == {
        "drg": ["001", "002"],
        "name": ["ONE", "TWO"],
        "n": [100, 40],
        "pay": [250.0, 120.0],
        "medicare": [200.0, 100.0],
    }
    # The comparison is run on the rows as read (before the 'other' columns are added).
    expected = lr.compare(main.drop(columns=["other", "other_share"]), 10, 3, 3)
    pd.testing.assert_frame_equal(base, expected)
    assert "other" not in base.columns
    assert screen["CHANGED"] is lr.CHANGED and screen["UNUSUAL"] == lr.UNUSUAL
    assert screen["between"] is lr.between


def test_load_screen_defaults_to_the_project_database():
    assert lr.load_screen.__defaults__ == (lr.DB, 11, 10, 10)
    assert lr.DB.parts[-3:] == ("data", "processed", "cms_2024.duckdb")


def test_impact_files_live_in_one_folder_under_data_raw():
    assert lr.IMPACT_DIR.parts[-3:] == ("data", "raw", "impact_files")
    assert lr.IMPACT24 == lr.IMPACT_DIR / "fy2024" / "FY 2024 IPPS Final Rule Impact File.txt"
    assert lr.IMPACT25 == (
        lr.IMPACT_DIR
        / "fy2025"
        / "FY 2025 IPPS Impact File - Interim Final Action with Comment.txt"
    )
