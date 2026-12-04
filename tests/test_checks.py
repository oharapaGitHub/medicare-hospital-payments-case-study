import duckdb
import pytest

from hospital_analysis.checks import CHECKS, KNOWN_EXCEPTIONS, run_checks

VALID_DATA = """
    CREATE TABLE inpatient AS SELECT * REPLACE (
        Avg_Submtd_Cvrd_Chrg::DOUBLE AS Avg_Submtd_Cvrd_Chrg,
        Avg_Tot_Pymt_Amt::DOUBLE AS Avg_Tot_Pymt_Amt,
        Avg_Mdcr_Pymt_Amt::DOUBLE AS Avg_Mdcr_Pymt_Amt
    ) FROM (VALUES
        ('010001', '001', 11, 900.0, 100.0, 80.0),
        ('010001', '002', 20, 900.0, 100.0, 100.0),
        ('010002', '001', 30, 900.0, 100.0, 80.0)
    ) t(Rndrng_Prvdr_CCN, DRG_Cd, Tot_Dschrgs, Avg_Submtd_Cvrd_Chrg, Avg_Tot_Pymt_Amt,
        Avg_Mdcr_Pymt_Amt);
    CREATE TABLE inpatient_provider AS SELECT * REPLACE (
        Bene_CC_A_Pct::DOUBLE AS Bene_CC_A_Pct, Bene_CC_B_Pct::DOUBLE AS Bene_CC_B_Pct,
        Bene_Avg_Risk_Scre::DOUBLE AS Bene_Avg_Risk_Scre,
        Bene_Avg_Age::DOUBLE AS Bene_Avg_Age
    ) FROM (VALUES
        ('010001', 31, 30, 15, 15, 31, 31, 5000, 4000, 0.0, 0.75, 27900, 1.5, 11, 70.0),
        ('010002', 60, 35, NULL, 20, 90, 80, 6000, 6000, 0.2, 0.0, 90000, 0.8, NULL, 80.0)
    ) t(Rndrng_Prvdr_CCN, Tot_Dschrgs, Tot_Benes, Bene_Feml_Cnt, Bene_Male_Cnt, Tot_Days,
        Tot_Cvrd_Days, Tot_Pymt_Amt, Tot_Mdcr_Pymt_Amt, Bene_CC_A_Pct, Bene_CC_B_Pct,
        Tot_Submtd_Cvrd_Chrg, Bene_Avg_Risk_Scre, Bene_Age_LT_65_Cnt,
        Bene_Avg_Age);
    -- The other patient groups are blank unless a test fills them in.
    ALTER TABLE inpatient_provider ADD COLUMN Bene_Age_65_74_Cnt INTEGER;
    ALTER TABLE inpatient_provider ADD COLUMN Bene_Age_75_84_Cnt INTEGER;
    ALTER TABLE inpatient_provider ADD COLUMN Bene_Age_GT_84_Cnt INTEGER;
    ALTER TABLE inpatient_provider ADD COLUMN Bene_Race_Wht_Cnt INTEGER;
    ALTER TABLE inpatient_provider ADD COLUMN Bene_Race_Black_Cnt INTEGER;
    ALTER TABLE inpatient_provider ADD COLUMN Bene_Race_API_Cnt INTEGER;
    ALTER TABLE inpatient_provider ADD COLUMN Bene_Race_Hspnc_Cnt INTEGER;
    ALTER TABLE inpatient_provider ADD COLUMN Bene_Race_NatInd_Cnt INTEGER;
    ALTER TABLE inpatient_provider ADD COLUMN Bene_Race_Othr_Cnt INTEGER;
    ALTER TABLE inpatient_provider ADD COLUMN Bene_Dual_Cnt INTEGER;
    ALTER TABLE inpatient_provider ADD COLUMN Bene_Ndual_Cnt INTEGER;
    CREATE TABLE inpatient_geography AS
    SELECT *, 900::DOUBLE AS Avg_Submtd_Cvrd_Chrg, 100::DOUBLE AS Avg_Tot_Pymt_Amt,
           100::DOUBLE AS Avg_Mdcr_Pymt_Amt
    FROM (VALUES
        ('National', NULL, '001', 100), ('National', NULL, '002', 20), ('State', '01', '001', 41)
    ) t(Rndrng_Prvdr_Geo_Lvl, Rndrng_Prvdr_Geo_Cd, DRG_Cd, Tot_Dschrgs);
"""

H1 = "WHERE Rndrng_Prvdr_CCN = '010001'"
ROW1 = f"{H1} AND DRG_Cd = '001'"
NATIONAL1 = "WHERE Rndrng_Prvdr_Geo_Lvl = 'National' AND DRG_Cd = '001'"

# One or more ways to break each check.
PATIENT_GROUPS = {
    "age": "Bene_Age_LT_65_Cnt Bene_Age_65_74_Cnt Bene_Age_75_84_Cnt Bene_Age_GT_84_Cnt",
    "sex": "Bene_Feml_Cnt Bene_Male_Cnt",
    "race": "Bene_Race_Wht_Cnt Bene_Race_Black_Cnt Bene_Race_API_Cnt Bene_Race_Hspnc_Cnt "
    "Bene_Race_NatInd_Cnt Bene_Race_Othr_Cnt",
    "Medicaid": "Bene_Dual_Cnt Bene_Ndual_Cnt",
}
BROKEN = [
    *(
        (
            f"Patients in the {name} groups shown aren't more than all patients",
            # Made-up hospital with 35 patients. The other groups stay blank.
            (
                f"UPDATE inpatient_provider SET Bene_Male_Cnt = NULL, {column} = 36 "
                "WHERE Rndrng_Prvdr_CCN = '010002'"
            ),
        )
        for name, columns in PATIENT_GROUPS.items()
        for column in columns.split()
        if column != "Bene_Male_Cnt"
    ),
    (
        "Patients in the sex groups shown aren't more than all patients",
        "UPDATE inpatient_provider SET Bene_Male_Cnt = 36 WHERE Rndrng_Prvdr_CCN = '010002'",
    ),
    (
        "Patients aren't more than discharges",
        "UPDATE inpatient_provider SET Tot_Benes = 61 WHERE Rndrng_Prvdr_CCN = '010002'",
    ),
    *(
        (
            "Average age is present and 0 to 120",
            f"UPDATE inpatient_provider SET Bene_Avg_Age = {value} {H1}",
        )
        for value in ("NULL", "-1", "121", "'NaN'::DOUBLE")
    ),
    *(
        ("Main-file charges and payments aren't more than the hospital totals", change)
        for change in (
            f"UPDATE inpatient_provider SET Tot_Pymt_Amt = 3098, Tot_Mdcr_Pymt_Amt = 2880 {H1}",
            f"UPDATE inpatient_provider SET Tot_Mdcr_Pymt_Amt = 2878 {H1}",
            f"UPDATE inpatient_provider SET Tot_Submtd_Cvrd_Chrg = 27800 {H1}",
        )
    ),
    (
        "Main-file discharges aren't more than the national total",
        f"UPDATE inpatient_geography SET Tot_Dschrgs = 40 {NATIONAL1}",
    ),
    (
        "Condition shares are present and 0 to 0.75 (the published cap)",
        f"UPDATE inpatient_provider SET Bene_CC_B_Pct = 0.7501 {H1}",
    ),
    (
        "Main-file Medicare payment isn't more than total payment",
        f"UPDATE inpatient SET Avg_Mdcr_Pymt_Amt = 100.01 {ROW1}",
    ),
    (
        "Geography Medicare payment isn't more than total payment",
        f"UPDATE inpatient_geography SET Avg_Mdcr_Pymt_Amt = 100.01 {NATIONAL1}",
    ),
    ("Every inpatient table has rows", "DELETE FROM inpatient"),
    (
        "Hospital counts, days and amounts are present and above 0",
        f"UPDATE inpatient_provider SET Tot_Cvrd_Days = 0 {H1}",
    ),
    (
        "One geography row per level, place and DRG [Diagnosis Related Group]",
        (
            f"INSERT INTO inpatient_geography SELECT * REPLACE (50 AS Tot_Dschrgs) "
            f"FROM inpatient_geography {NATIONAL1}"
        ),
    ),
    (
        "One main-file row per hospital and DRG [Diagnosis Related Group]",
        "INSERT INTO inpatient VALUES ('010002', '001', 12, 900, 100, 80)",
    ),
    *(
        (
            "Patient-group counts are blank or at least 11",
            f"UPDATE inpatient_provider SET Bene_Age_LT_65_Cnt = {value} {H1}",
        )
        for value in (0, 10)
    ),
    (
        "Geography discharges and amounts are present and above 0",
        f"UPDATE inpatient_geography SET Avg_Submtd_Cvrd_Chrg = 0 {NATIONAL1}",
    ),
    (
        "Only national rows have no geography code",
        f"UPDATE inpatient_geography SET Rndrng_Prvdr_Geo_Cd = '99' {NATIONAL1}",
    ),
    (
        "Main-file amounts are present and above 0",
        f"UPDATE inpatient SET Avg_Submtd_Cvrd_Chrg = 0 {ROW1}",
    ),
    *(
        (
            "Geography discharges and amounts are present and above 0",
            f"UPDATE inpatient_geography SET {change} {NATIONAL1}",
        )
        for change in (
            "Tot_Dschrgs = NULL",
            "Avg_Submtd_Cvrd_Chrg = 'NaN'::DOUBLE",
            "Avg_Tot_Pymt_Amt = 'Infinity'::DOUBLE",
            "Avg_Tot_Pymt_Amt = NULL",
            "Avg_Mdcr_Pymt_Amt = 0",
        )
    ),
    (
        "Geography Medicare payment isn't more than total payment",
        f"UPDATE inpatient_geography SET Avg_Mdcr_Pymt_Amt = 101 {NATIONAL1}",
    ),
    *(
        (
            "Average risk scores are present and above 0",
            f"UPDATE inpatient_provider SET Bene_Avg_Risk_Scre = {value} {H1}",
        )
        for value in ("NULL", "0", "-1", "'NaN'::DOUBLE", "'Infinity'::DOUBLE")
    ),
    (
        "Patient-group counts are blank or at least 11",
        "UPDATE inpatient_provider SET Bene_Male_Cnt = 10 WHERE Rndrng_Prvdr_CCN = '010002'",
    ),
    *(
        (
            "Condition shares are present and 0 to 0.75 (the published cap)",
            f"UPDATE inpatient_provider SET Bene_CC_A_Pct = {value} {H1}",
        )
        for value in ("NULL", "-0.01")
    ),
    *(
        (
            "Hospital counts, days and amounts are present and above 0",
            f"UPDATE inpatient_provider SET {column} = NULL {H1}",
        )
        for column in (
            "Tot_Benes",
            "Tot_Dschrgs",
            "Tot_Days",
            "Tot_Cvrd_Days",
            "Tot_Submtd_Cvrd_Chrg",
            "Tot_Pymt_Amt",
            "Tot_Mdcr_Pymt_Amt",
        )
    ),
    (
        "One main-file row per hospital and DRG [Diagnosis Related Group]",
        "INSERT INTO inpatient SELECT * FROM inpatient WHERE Rndrng_Prvdr_CCN = '010002'",
    ),
    (
        "One row per hospital in the hospital totals",
        f"INSERT INTO inpatient_provider SELECT * FROM inpatient_provider {H1}",
    ),
    (
        "One geography row per level, place and DRG [Diagnosis Related Group]",
        f"INSERT INTO inpatient_geography SELECT * FROM inpatient_geography {NATIONAL1}",
    ),
    (
        "Every main-file hospital is in the hospital totals",
        f"DELETE FROM inpatient_provider {H1}",
    ),
    (
        "Every main-file DRG [Diagnosis Related Group] has a national row",
        "DELETE FROM inpatient_geography WHERE DRG_Cd = '001' AND Rndrng_Prvdr_Geo_Lvl = 'National'",
    ),
    (
        "Only national rows have no geography code",
        "UPDATE inpatient_geography SET Rndrng_Prvdr_Geo_Cd = NULL WHERE Rndrng_Prvdr_Geo_Cd = '01'",
    ),
    (
        "Main-file rows have more than 10 discharges",
        f"UPDATE inpatient SET Tot_Dschrgs = 10 {ROW1}",
    ),
    (
        "Main-file rows have more than 10 discharges",
        f"UPDATE inpatient SET Tot_Dschrgs = NULL {ROW1}",
    ),
    (
        "Main-file amounts are present and above 0",
        f"UPDATE inpatient SET Avg_Mdcr_Pymt_Amt = 0 {ROW1}",
    ),
    (
        "Main-file amounts are present and above 0",
        f"UPDATE inpatient SET Avg_Submtd_Cvrd_Chrg = NULL {ROW1}",
    ),
    (
        "Main-file Medicare payment isn't more than total payment",
        f"UPDATE inpatient SET Avg_Mdcr_Pymt_Amt = 101 {ROW1}",
    ),
    (
        "Hospital Medicare payment isn't more than total payment",
        f"UPDATE inpatient_provider SET Tot_Mdcr_Pymt_Amt = 5001 {H1}",
    ),
    (
        "Covered days aren't more than total days",
        f"UPDATE inpatient_provider SET Tot_Cvrd_Days = 32 {H1}",
    ),
    (
        "There is at least one day per discharge",
        f"UPDATE inpatient_provider SET Tot_Days = 30, Tot_Cvrd_Days = 30 {H1}",
    ),
    (
        "Condition shares are present and 0 to 0.75 (the published cap)",
        f"UPDATE inpatient_provider SET Bene_CC_B_Pct = 0.76 {H1}",
    ),
    (
        "Main-file discharges aren't more than the hospital total",
        f"UPDATE inpatient_provider SET Tot_Dschrgs = 30 {H1}",
    ),
    (
        "With no blanks, the sex groups add up to all patients",
        f"UPDATE inpatient_provider SET Bene_Feml_Cnt = 14 {H1}",
    ),
]


@pytest.fixture
def con():
    with duckdb.connect() as connection:
        connection.execute(VALID_DATA)
        yield connection


def failed(con):
    return {r["check"] for r in run_checks(con) if r["result"] == "Fail"}


def test_valid_data_passes_every_check(con):
    results = run_checks(con)
    assert [r["check"] for r in results] == list(CHECKS)
    assert all(
        r["result"] == "Pass" and not r["new exceptions"] and not r["known exceptions"]
        for r in results
    )


@pytest.mark.parametrize(("check", "change"), BROKEN)
def test_broken_data_fails_only_the_matching_check(con, check, change):
    con.execute(change)
    assert failed(con) == {check}


def test_every_check_has_a_broken_case():
    assert {check for check, _ in BROKEN} == set(CHECKS)


NEW_GAPS = {
    "Main-file charges and payments aren't more than the hospital totals": (
        "UPDATE inpatient_provider SET Tot_Submtd_Cvrd_Chrg = 27000 WHERE Rndrng_Prvdr_CCN = ?",
        "110209 (0.5% or more)",
    ),
    "Main-file discharges aren't more than the hospital total": (
        "UPDATE inpatient_provider SET Tot_Dschrgs = 29 WHERE Rndrng_Prvdr_CCN = ?",
        "110209 (2 more)",
    ),
    "With no blanks, the sex groups add up to all patients": (
        "UPDATE inpatient_provider SET Tot_Benes = 41 WHERE Rndrng_Prvdr_CCN = ?",
        "340132 (11 or more missing)",
    ),
}


@pytest.mark.parametrize("check", KNOWN_EXCEPTIONS)
def test_known_exception_passes_but_a_different_hospital_or_gap_fails(con, check):
    con.execute(dict(BROKEN)[check])
    results = {r["check"]: r for r in run_checks(con)}
    assert results[check]["result"] == "Fail"  # same gap, but a different hospital

    (known,) = KNOWN_EXCEPTIONS[check]
    ccn = known.split()[0]
    for table in ("inpatient", "inpatient_provider"):
        con.execute(
            f"UPDATE {table} SET Rndrng_Prvdr_CCN = ? WHERE Rndrng_Prvdr_CCN = '010001'", [ccn]
        )
    results = {r["check"]: r for r in run_checks(con)}
    assert (results[check]["result"], results[check]["known exceptions"]) == ("Pass", [known])
    assert results[check]["new exceptions"] == []

    # A new exception fails, but the known one is still listed separately.
    con.execute("""
        UPDATE inpatient_provider
        SET Tot_Dschrgs = 29, Bene_Feml_Cnt = 11, Tot_Submtd_Cvrd_Chrg = 1
        WHERE Rndrng_Prvdr_CCN = '010002'
    """)
    results = {r["check"]: r for r in run_checks(con)}
    assert (results[check]["result"], results[check]["known exceptions"]) == ("Fail", [known])
    assert [name.split()[0] for name in results[check]["new exceptions"]] == ["010002"]
    con.execute("""
        UPDATE inpatient_provider
        SET Tot_Dschrgs = 60, Bene_Feml_Cnt = NULL, Tot_Submtd_Cvrd_Chrg = 90000
        WHERE Rndrng_Prvdr_CCN = '010002'
    """)

    change, new_gap = NEW_GAPS[check]
    con.execute(change, [ccn])
    results = {r["check"]: r for r in run_checks(con)}
    assert (results[check]["result"], results[check]["new exceptions"]) == ("Fail", [new_gap])


# These changes also break a second rule, so they can't be in BROKEN.
@pytest.mark.parametrize(
    ("check", "change"),
    [
        (
            "Main-file amounts are present and above 0",
            f"UPDATE inpatient SET Avg_Mdcr_Pymt_Amt = 'NaN'::DOUBLE {ROW1}",
        ),
        (
            "Geography discharges and amounts are present and above 0",
            f"UPDATE inpatient_geography SET Avg_Mdcr_Pymt_Amt = 'NaN'::DOUBLE {NATIONAL1}",
        ),
        (
            "Hospital counts, days and amounts are present and above 0",
            f"UPDATE inpatient_provider SET Tot_Benes = 0 {H1}",
        ),
        (
            "Main-file amounts are present and above 0",
            f"UPDATE inpatient SET Avg_Tot_Pymt_Amt = 0 {ROW1}",
        ),
        (
            "Geography discharges and amounts are present and above 0",
            f"UPDATE inpatient_geography SET Avg_Tot_Pymt_Amt = 0 {NATIONAL1}",
        ),
        *(
            (
                "Hospital counts, days and amounts are present and above 0",
                f"UPDATE inpatient_provider SET {column} = 0 {H1}",
            )
            for column in ("Tot_Dschrgs", "Tot_Days", "Tot_Pymt_Amt")
        ),
        (
            "Main-file amounts are present and above 0",
            f"UPDATE inpatient SET Avg_Submtd_Cvrd_Chrg = 'NaN'::DOUBLE {ROW1}",
        ),
        (
            "Main-file amounts are present and above 0",
            f"UPDATE inpatient SET Avg_Tot_Pymt_Amt = 'Infinity'::DOUBLE {ROW1}",
        ),
        (
            "Hospital counts, days and amounts are present and above 0",
            f"UPDATE inpatient_provider SET Tot_Mdcr_Pymt_Amt = 0 {H1}",
        ),
        (
            "Hospital counts, days and amounts are present and above 0",
            f"UPDATE inpatient_provider SET Tot_Submtd_Cvrd_Chrg = 0 {H1}",
        ),
        (
            "With no blanks, the sex groups add up to all patients",
            f"UPDATE inpatient_provider SET Bene_Feml_Cnt = 16 {H1}",
        ),
        (
            "Geography discharges and amounts are present and above 0",
            f"UPDATE inpatient_geography SET Tot_Dschrgs = 0 {NATIONAL1}",
        ),
    ],
)
def test_broken_data_fails_the_matching_check_among_others(con, check, change):
    con.execute(change)
    assert check in failed(con)


def test_values_exactly_at_the_limits_pass(con):
    con.execute("""
        UPDATE inpatient_provider
        SET Tot_Benes = 60, Bene_Male_Cnt = 60, Bene_Dual_Cnt = 60, Bene_Race_Wht_Cnt = 60,
            Bene_Age_GT_84_Cnt = 60, Bene_Avg_Age = 120
        WHERE Rndrng_Prvdr_CCN = '010002'
    """)
    con.execute("""
        UPDATE inpatient_provider
        SET Tot_Submtd_Cvrd_Chrg = 27899, Tot_Pymt_Amt = 3099, Tot_Mdcr_Pymt_Amt = 2879,
            Bene_Avg_Age = 0
        WHERE Rndrng_Prvdr_CCN = '010001'
    """)  # $1 below the main-file totals, which the rule allows for rounding
    con.execute(f"UPDATE inpatient_geography SET Tot_Dschrgs = 41 {NATIONAL1}")
    assert failed(con) == set()


def test_repeated_hospital_with_a_different_total_is_found(con):
    con.execute(f"""
        INSERT INTO inpatient_provider
        SELECT * REPLACE (70 AS Tot_Dschrgs, 80 AS Tot_Days) FROM inpatient_provider {H1}
    """)
    assert "One row per hospital in the hospital totals" in failed(con)


@pytest.mark.parametrize(
    ("patients", "label"),
    [(40, "under 11 missing"), (41, "11 or more missing")],  # made-up gaps of 10 and 11
)
def test_sex_group_gap_label_changes_at_11(con, patients, label):
    check = "With no blanks, the sex groups add up to all patients"
    con.execute(f"UPDATE inpatient_provider SET Tot_Benes = {patients} {H1}")
    result = {r["check"]: r for r in run_checks(con)}[check]
    assert result["new exceptions"] == [f"010001 ({label})"]


def test_sex_groups_above_all_patients_are_not_a_known_exception(con):
    check = "With no blanks, the sex groups add up to all patients"
    con.execute(f"UPDATE inpatient_provider SET Bene_Feml_Cnt = 16 {H1}")
    result = {r["check"]: r for r in run_checks(con)}[check]
    assert result["new exceptions"] == ["010001 (more than all patients)"]


def test_empty_tables_fail(con):
    for table in ("inpatient", "inpatient_provider", "inpatient_geography"):
        con.execute(f"DELETE FROM {table}")
    (result,) = [r for r in run_checks(con) if r["result"] == "Fail"]
    assert result["check"] == "Every inpatient table has rows"
    assert len(result["new exceptions"]) == 3


def test_missing_identifiers_are_reported_with_other_failures(con):
    con.execute("""
        INSERT INTO inpatient VALUES (NULL, '001', 11, 900, 100, 80), ('999999', '001', 11, 900, 100, 80)
    """)
    results = {r["check"]: r for r in run_checks(con)}
    result = results["Every main-file hospital is in the hospital totals"]
    assert (result["result"], result["new exceptions"]) == ("Fail", ["999999", "None"])
