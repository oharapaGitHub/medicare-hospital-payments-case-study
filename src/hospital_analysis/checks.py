"""Data checks for the three inpatient tables.

Each query returns an identifier for every row that breaks its rule. Exceptions that we've looked at
are listed by identifier and size, so a different hospital or a different gap still fails the check.
"""

PATIENT_GROUPS = {
    "age": ["Bene_Age_LT_65_Cnt", "Bene_Age_65_74_Cnt", "Bene_Age_75_84_Cnt", "Bene_Age_GT_84_Cnt"],
    "sex": ["Bene_Feml_Cnt", "Bene_Male_Cnt"],
    "race": [
        "Bene_Race_Wht_Cnt",
        "Bene_Race_Black_Cnt",
        "Bene_Race_API_Cnt",
        "Bene_Race_Hspnc_Cnt",
        "Bene_Race_NatInd_Cnt",
        "Bene_Race_Othr_Cnt",
    ],
    "Medicaid": ["Bene_Dual_Cnt", "Bene_Ndual_Cnt"],
}

# Patient gaps only say whether they're under 11, so no small patient count is shown. Notebook 02
# compares every value with the published files, which catches smaller changes.
KNOWN_EXCEPTIONS = {
    # CCN [Centers for Medicare & Medicaid Services Certification Number, the hospital's identifier]
    "Main-file discharges aren't more than the hospital total": {"110209 (1 more)"},
    "Main-file charges and payments aren't more than the hospital totals": {"110209 (under 0.5%)"},
    "With no blanks, the sex groups add up to all patients": {"340132 (under 11 missing)"},
}

CHECKS = {
    "Every inpatient table has rows": """
        SELECT 'inpatient' WHERE NOT EXISTS (FROM inpatient)
        UNION ALL SELECT 'inpatient_provider' WHERE NOT EXISTS (FROM inpatient_provider)
        UNION ALL SELECT 'inpatient_geography' WHERE NOT EXISTS (FROM inpatient_geography)""",
    "One main-file row per hospital and DRG [Diagnosis Related Group]": """
        SELECT Rndrng_Prvdr_CCN || '/' || DRG_Cd FROM inpatient
        GROUP BY Rndrng_Prvdr_CCN, DRG_Cd HAVING count(*) > 1""",
    "One row per hospital in the hospital totals": """
        SELECT Rndrng_Prvdr_CCN FROM inpatient_provider
        GROUP BY Rndrng_Prvdr_CCN HAVING count(*) > 1""",
    "One geography row per level, place and DRG [Diagnosis Related Group]": """
        SELECT concat_ws('/', Rndrng_Prvdr_Geo_Lvl, Rndrng_Prvdr_Geo_Cd, DRG_Cd)
        FROM inpatient_geography
        GROUP BY Rndrng_Prvdr_Geo_Lvl, Rndrng_Prvdr_Geo_Cd, DRG_Cd HAVING count(*) > 1""",
    "Every main-file hospital is in the hospital totals": """
        SELECT DISTINCT Rndrng_Prvdr_CCN FROM inpatient
        ANTI JOIN inpatient_provider USING (Rndrng_Prvdr_CCN)""",
    "Every main-file DRG [Diagnosis Related Group] has a national row": """
        SELECT DISTINCT m.DRG_Cd FROM inpatient m
        ANTI JOIN (SELECT DRG_Cd FROM inpatient_geography WHERE Rndrng_Prvdr_Geo_Lvl = 'National') g
        USING (DRG_Cd)""",
    "Only national rows have no geography code": """
        SELECT concat_ws('/', Rndrng_Prvdr_Geo_Lvl, Rndrng_Prvdr_Geo_Cd, DRG_Cd)
        FROM inpatient_geography
        WHERE (Rndrng_Prvdr_Geo_Cd IS NULL) <> (Rndrng_Prvdr_Geo_Lvl = 'National')""",
    "Main-file rows have more than 10 discharges": """
        SELECT Rndrng_Prvdr_CCN || '/' || DRG_Cd FROM inpatient
        WHERE Tot_Dschrgs IS NULL OR Tot_Dschrgs <= 10""",
    # coalesce makes missing values fail. isfinite stops values that aren't real numbers passing.
    "Main-file amounts are present and above 0": """
        SELECT Rndrng_Prvdr_CCN || '/' || DRG_Cd FROM inpatient
        WHERE NOT coalesce(
            isfinite(Avg_Submtd_Cvrd_Chrg) AND Avg_Submtd_Cvrd_Chrg > 0
            AND isfinite(Avg_Tot_Pymt_Amt) AND Avg_Tot_Pymt_Amt > 0
            AND isfinite(Avg_Mdcr_Pymt_Amt) AND Avg_Mdcr_Pymt_Amt > 0, false)""",
    "Hospital counts, days and amounts are present and above 0": """
        SELECT Rndrng_Prvdr_CCN FROM inpatient_provider
        WHERE NOT coalesce(
            Tot_Benes > 0 AND Tot_Dschrgs > 0 AND Tot_Days > 0 AND Tot_Cvrd_Days > 0
            AND Tot_Submtd_Cvrd_Chrg > 0 AND Tot_Pymt_Amt > 0 AND Tot_Mdcr_Pymt_Amt > 0, false)""",
    "Geography discharges and amounts are present and above 0": """
        SELECT concat_ws('/', Rndrng_Prvdr_Geo_Lvl, Rndrng_Prvdr_Geo_Cd, DRG_Cd)
        FROM inpatient_geography
        WHERE NOT coalesce(
            Tot_Dschrgs > 0
            AND isfinite(Avg_Submtd_Cvrd_Chrg) AND Avg_Submtd_Cvrd_Chrg > 0
            AND isfinite(Avg_Tot_Pymt_Amt) AND Avg_Tot_Pymt_Amt > 0
            AND isfinite(Avg_Mdcr_Pymt_Amt) AND Avg_Mdcr_Pymt_Amt > 0, false)""",
    "Geography Medicare payment isn't more than total payment": """
        SELECT concat_ws('/', Rndrng_Prvdr_Geo_Lvl, Rndrng_Prvdr_Geo_Cd, DRG_Cd)
        FROM inpatient_geography WHERE Avg_Mdcr_Pymt_Amt > Avg_Tot_Pymt_Amt""",
    "Average risk scores are present and above 0": """
        SELECT Rndrng_Prvdr_CCN FROM inpatient_provider
        WHERE NOT coalesce(isfinite(Bene_Avg_Risk_Scre) AND Bene_Avg_Risk_Scre > 0, false)""",
    "Patient-group counts are blank or at least 11": """
        SELECT DISTINCT Rndrng_Prvdr_CCN
        FROM (UNPIVOT inpatient_provider ON COLUMNS('^Bene_.*_Cnt$') INTO NAME field VALUE patients)
        WHERE patients < 11""",
    "Main-file Medicare payment isn't more than total payment": """
        SELECT Rndrng_Prvdr_CCN || '/' || DRG_Cd FROM inpatient
        WHERE Avg_Mdcr_Pymt_Amt > Avg_Tot_Pymt_Amt""",
    "Hospital Medicare payment isn't more than total payment": """
        SELECT Rndrng_Prvdr_CCN FROM inpatient_provider WHERE Tot_Mdcr_Pymt_Amt > Tot_Pymt_Amt""",
    "Covered days aren't more than total days": """
        SELECT Rndrng_Prvdr_CCN FROM inpatient_provider WHERE Tot_Cvrd_Days > Tot_Days""",
    "There is at least one day per discharge": """
        SELECT Rndrng_Prvdr_CCN FROM inpatient_provider WHERE Tot_Days < Tot_Dschrgs""",
    "Condition shares are present and 0 to 0.75 (the published cap)": """
        SELECT DISTINCT Rndrng_Prvdr_CCN
        FROM (FROM inpatient_provider
              UNPIVOT INCLUDE NULLS (share FOR field IN (COLUMNS('^Bene_CC_'))))
        WHERE NOT coalesce(share BETWEEN 0 AND 0.75, false)""",
    "Main-file discharges aren't more than the hospital total": """
        SELECT Rndrng_Prvdr_CCN || ' (' || (shown - Tot_Dschrgs) || ' more)'
        FROM (SELECT Rndrng_Prvdr_CCN, sum(Tot_Dschrgs) AS shown FROM inpatient GROUP BY ALL)
        JOIN inpatient_provider USING (Rndrng_Prvdr_CCN) WHERE shown > Tot_Dschrgs""",
    # Allow $1 because the hospital totals are whole dollars and the averages are rounded.
    "Main-file charges and payments aren't more than the hospital totals": """
        SELECT Rndrng_Prvdr_CCN || CASE
            WHEN greatest(charges / Tot_Submtd_Cvrd_Chrg, payments / Tot_Pymt_Amt,
                          medicare / Tot_Mdcr_Pymt_Amt) < 1.005 THEN ' (under 0.5%)'
            ELSE ' (0.5% or more)' END
        FROM (SELECT Rndrng_Prvdr_CCN, sum(Tot_Dschrgs * Avg_Submtd_Cvrd_Chrg) AS charges,
                     sum(Tot_Dschrgs * Avg_Tot_Pymt_Amt) AS payments,
                     sum(Tot_Dschrgs * Avg_Mdcr_Pymt_Amt) AS medicare
              FROM inpatient GROUP BY ALL)
        JOIN inpatient_provider USING (Rndrng_Prvdr_CCN)
        WHERE charges > Tot_Submtd_Cvrd_Chrg + 1 OR payments > Tot_Pymt_Amt + 1
           OR medicare > Tot_Mdcr_Pymt_Amt + 1""",
    "Main-file discharges aren't more than the national total": """
        SELECT m.DRG_Cd
        FROM (SELECT DRG_Cd, sum(Tot_Dschrgs) AS shown FROM inpatient GROUP BY ALL) m
        JOIN inpatient_geography g
            ON g.Rndrng_Prvdr_Geo_Lvl = 'National' AND g.DRG_Cd = m.DRG_Cd
        WHERE m.shown > g.Tot_Dschrgs""",
    "Patients aren't more than discharges": """
        SELECT Rndrng_Prvdr_CCN FROM inpatient_provider WHERE Tot_Benes > Tot_Dschrgs""",
    "Average age is present and 0 to 120": """
        SELECT Rndrng_Prvdr_CCN FROM inpatient_provider
        WHERE NOT coalesce(Bene_Avg_Age BETWEEN 0 AND 120, false)""",
    # These report only which hospital breaks the rule, never the number of patients.
    **{
        f"Patients in the {name} groups shown aren't more than all patients": f"""
        SELECT Rndrng_Prvdr_CCN FROM inpatient_provider
        WHERE {" + ".join(f"coalesce({column}, 0)" for column in columns)} > Tot_Benes"""
        for name, columns in PATIENT_GROUPS.items()
    },
    "With no blanks, the sex groups add up to all patients": """
        SELECT Rndrng_Prvdr_CCN || CASE
            WHEN Bene_Feml_Cnt + Bene_Male_Cnt > Tot_Benes THEN ' (more than all patients)'
            WHEN Tot_Benes - Bene_Feml_Cnt - Bene_Male_Cnt < 11 THEN ' (under 11 missing)'
            ELSE ' (11 or more missing)' END
        FROM inpatient_provider WHERE Bene_Feml_Cnt + Bene_Male_Cnt <> Tot_Benes""",
}


def run_checks(con):
    """Run every check on a DuckDB connection and return one result per check."""
    results = []
    for name, query in CHECKS.items():
        found = {str(row[0]) for row in con.sql(query).fetchall()}
        known = KNOWN_EXCEPTIONS.get(name, set())
        results.append(
            {
                "check": name,
                "new exceptions": sorted(found - known),
                "known exceptions": sorted(found & known),
                "result": "Fail" if found - known else "Pass",
            }
        )
    return results
