import duckdb
import pandas as pd
import pytest

from hospital_analysis.compare import count_differences

PUBLISHED = pd.DataFrame(
    {
        "id": ["01", "02", "03"],
        "code": ["", "A", "B"],
        "patients": ["11", "", "12"],
        "share": ["0.5", "0", ""],
        "total": ["100", "200", "300"],
    },
    dtype=str,
)


def saved(change=None):
    """Return the matching table as DuckDB does, after an optional change, in another order."""
    with duckdb.connect() as con:
        con.execute("""
            CREATE TABLE t (id VARCHAR, code VARCHAR, patients INTEGER, share DOUBLE, total BIGINT);
            INSERT INTO t VALUES ('03', 'B', 12, NULL, 300), ('01', NULL, 11, 0.5, 100),
                                 ('02', 'A', NULL, 0, 200)
        """)
        if change:
            con.execute(change)
        return con.sql("SELECT * FROM t").df()


def test_matching_tables_have_no_differences():
    table = saved()
    assert str(table["patients"].dtype) == "Int32"  # the nullable type that hid differences
    assert count_differences(table, PUBLISHED, ["id"]) == 0


@pytest.mark.parametrize(
    ("change", "differences"),
    [
        ("UPDATE t SET patients = NULL WHERE id = '01'", 1),  # lost
        ("UPDATE t SET patients = NULL", 2),  # every value lost
        ("UPDATE t SET patients = 15 WHERE id = '02'", 1),  # blank filled
        ("UPDATE t SET patients = 0 WHERE id = '02'", 1),  # blank filled with 0
        ("UPDATE t SET patients = 13 WHERE id = '03'", 1),  # changed
        ("UPDATE t SET total = NULL WHERE id = '03'", 1),
        ("UPDATE t SET share = NULL WHERE id = '02'", 1),
        ("UPDATE t SET share = 0 WHERE id = '03'", 1),
        ("UPDATE t SET share = 0.51 WHERE id = '01'", 1),
        ("UPDATE t SET code = NULL WHERE id = '02'", 1),
        ("UPDATE t SET code = 'C' WHERE id = '01'", 1),
        ("UPDATE t SET id = '04' WHERE id = '03'", 1),
    ],
)
def test_lost_filled_and_changed_values_are_counted(change, differences):
    assert count_differences(saved(change), PUBLISHED, ["id"]) == differences


def test_published_rows_can_be_in_any_order():
    shuffled = PUBLISHED.iloc[[2, 0, 1]].reset_index(drop=True)
    assert count_differences(saved(), shuffled, ["id"]) == 0


def test_small_decimal_differences_are_counted():
    published = PUBLISHED.assign(share=["0.50001", "0", ""])
    assert count_differences(saved(), published, ["id"]) == 1


def test_two_differences_in_one_row_both_count():
    change = "UPDATE t SET patients = 13, total = 101 WHERE id = '01'"
    assert count_differences(saved(change), PUBLISHED, ["id"]) == 2


def test_inputs_are_not_changed():
    table, published = saved(), PUBLISHED.copy()
    before = table.copy()
    count_differences(table, published, ["id"])
    pd.testing.assert_frame_equal(table, before)
    pd.testing.assert_frame_equal(published, PUBLISHED)


@pytest.mark.parametrize("published", [PUBLISHED.iloc[:2], PUBLISHED.drop(columns="code")])
def test_different_shapes_are_rejected(published):
    with pytest.raises(ValueError, match="different columns or numbers of rows"):
        count_differences(saved(), published, ["id"])
