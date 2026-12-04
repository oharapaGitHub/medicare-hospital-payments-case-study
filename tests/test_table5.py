"""Tests for reading CMS's Table 5 and comparing flag rates by DRG group (notebook 14).

Every value here is made up."""

import pandas as pd
import pytest

from hospital_analysis import table5 as t5


def _write(path, body):
    head = [
        "MS-DRG ",
        "FY 2024 Final Post-Acute DRG",
        "FY 2024 Final Special Pay DRG",
        "MDC",
        "TYPE",
        "MS-DRG Title",
    ]
    lines = ['"TABLE 5.\x96A TITLE', 'OVER TWO LINES"', "\t".join(head)]
    lines += ["\t".join(r) for r in body]
    path.write_bytes(("\r\n".join(lines) + "\n").encode("latin-1"))


def test_read_table5_pads_codes_and_reads_yes_no_as_booleans(tmp_path):
    path = tmp_path / "table5.txt"
    _write(path, [["1", "No", "No", "PRE", "SURG", "A"], ["23", "Yes", "Yes", "01", "SURG", "B"]])
    got = t5.read_table5(path)
    assert list(got.index) == ["001", "023"]
    assert got.loc["001", "post_acute"] == False
    assert got.loc["023", "post_acute"] == True
    assert got.loc["023", "special_pay"] == True
    assert got.loc["023", "title"] == "B"


def test_read_table5_rejects_a_value_other_than_yes_or_no(tmp_path):
    path = tmp_path / "table5.txt"
    _write(path, [["1", "Maybe", "No", "PRE", "SURG", "A"]])
    with pytest.raises(ValueError, match="Yes or No"):
        t5.read_table5(path)


def test_group_labels_special_pay_before_post_acute_only():
    table = pd.DataFrame(
        {"post_acute": [True, True, False], "special_pay": [True, False, False]},
        index=["001", "002", "003"],
    )
    got = t5.group(pd.Series(["003", "001", "002", "999"]), table)
    assert list(got) == [t5.OTHER, t5.SPECIAL, t5.POST_ACUTE, t5.OTHER]


def test_fisher_exact_matches_known_values():
    # Fisher's tea-tasting table: one-sided 0.2429, two-sided 0.4857.
    assert t5.fisher_exact(3, 1, 1, 3) == pytest.approx(0.4857142857, rel=1e-9)
    assert t5.fisher_exact(10, 0, 0, 10) == pytest.approx(2 / 184756, rel=1e-9)
    assert t5.fisher_exact(5, 5, 5, 5) == pytest.approx(1.0)


def test_odds_ratio_and_zero_cells():
    assert t5.odds_ratio(2, 8, 1, 9) == pytest.approx(2 * 9 / 8)
    assert t5.odds_ratio(2, 0, 1, 9) == float("inf")


def test_rate_table_counts_rates_per_1000_and_tests_in_against_out():
    flagged = pd.Series([True, False, False, False, True, False, False, False, False, False])
    inside = pd.Series([True, True, True, True, False, False, False, False, False, False])
    got = t5.rate_comparison(flagged, inside)
    assert got["rows in"] == 4 and got["flags in"] == 1
    assert got["rows out"] == 6 and got["flags out"] == 1
    assert got["per 1,000 in"] == pytest.approx(250.0)
    assert got["per 1,000 out"] == pytest.approx(1000 / 6)
    assert got["rate ratio"] == pytest.approx(1.5)
    assert got["Fisher p"] == pytest.approx(t5.fisher_exact(1, 3, 1, 5))
