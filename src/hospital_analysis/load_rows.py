"""The main inpatient rows, the filters and the peer comparison shared by notebooks 03 to 11.

These are the steps the rough-result script (a local working file, not in this repo) used,
moved here unchanged so that the notebooks run from the repo alone:

- the main file's rows (hospital, state, area code, type of stay, discharges, average charge and
  both average payments) and the national average for each type of stay, read-only from the
  project database built by notebook 01, naming every column read and no patient field;
- the 21 type-of-stay codes that changed on 1 October 2024 (CHANGED), left out of comparisons;
- compare(): each row against the other hospitals' weighted average for the same type of stay,
  leaving out Maryland and the changed codes;
- between(): the share of the variation in a column that lies between groups.

The FY [federal fiscal year] 2024 and 2025 IPPS [Inpatient Prospective Payment System] Impact
Files are read from IMPACT_DIR (see the README's Data section for the download links).
"""

from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DB = ROOT / "data" / "processed" / "cms_2024.duckdb"
IMPACT_DIR = ROOT / "data" / "raw" / "impact_files"
IMPACT24 = IMPACT_DIR / "fy2024" / "FY 2024 IPPS Final Rule Impact File.txt"
IMPACT25 = (
    IMPACT_DIR / "fy2025" / "FY 2025 IPPS Impact File - Interim Final Action with Comment.txt"
)

# Codes added, deleted or renamed on 1 October 2024: the same list as notebook 02, section 1x.
CHANGED = [
    "453",
    "454",
    "455",
    "459",
    "460",
    "317",
    "402",
    "426",
    "427",
    "428",
    "429",
    "430",
    "447",
    "448",
    "450",
    "451",
    "850",
    "276",
    "834",
    "835",
    "836",
]

UNUSUAL = "450289"  # log entry Q17: cause unknown, so keep it and show results without it too


def is_metro(ruca):
    """True where the RUCA [Rural-Urban Commuting Area] code's whole number is 1 to 3."""
    return ruca.str.split(".").str[0].astype(int).between(1, 3)


def compare(data, min_n=11, min_hospitals=10, min_rows=10):
    """Compare each row with the other hospitals' average for the same stay type.

    Leaves out Maryland and the changed codes. Hospitals with too few rows are left out AFTER the
    averages are calculated, so they still count as peers. `level` is the hospital's middle gap
    across its OTHER stay types, so a row can't help to set its own baseline. `left` is the gap
    once that's removed. Every gap is a natural log: 0 means the same, log(1.5) means 50% higher.
    """
    d = data[(data["state"] != "MD") & ~data["drg"].isin(CHANGED) & (data["n"] >= min_n)].copy()
    d = d[d.groupby("drg")["ccn"].transform("size") >= min_hospitals]
    for col in ("pay", "charge"):
        total = (d[col] * d["n"]).groupby(d["drg"]).transform("sum")
        others = d.groupby("drg")["n"].transform("sum") - d["n"]
        d[f"{col}_peers"] = (total - d[col] * d["n"]) / others
        d[f"{col}_gap"] = np.log(d[col] / d[f"{col}_peers"])
    d = d[d.groupby("ccn")["drg"].transform("size") >= min_rows].reset_index(drop=True)
    for col in ("pay", "charge"):
        level = pd.Series(index=d.index, dtype=float)
        for _, gaps in d.groupby("ccn")[f"{col}_gap"]:
            v = gaps.to_numpy()
            level[gaps.index] = [np.median(np.delete(v, i)) for i in range(len(v))]
        d[f"{col}_level"] = level
        d[f"{col}_left"] = d[f"{col}_gap"] - level
    return d


def between(d, col="pay_gap", group="ccn"):
    """Share of the variation in a column that is between groups (hospitals, unless stated)."""
    return d.groupby(group)[col].transform("mean").var(ddof=0) / d[col].var(ddof=0)


def load_screen(db=DB, min_n=11, min_hospitals=10, min_rows=10):
    """Read the rows and compare them, as the rough-result script did.

    Returns a dict: `main` (every main-file row, with `metro`, and `other` and `other_share`, the
    part of the total payment not paid by Medicare), `geo` (national averages per type of stay),
    `base` (compare() on `main` before `other` is added), `CHANGED`, `UNUSUAL` and `between`.
    """
    with duckdb.connect(db, read_only=True) as con:
        main = con.sql("""
            SELECT Rndrng_Prvdr_CCN AS ccn, Rndrng_Prvdr_State_Abrvtn AS state,
                   Rndrng_Prvdr_RUCA AS ruca, DRG_Cd AS drg, Tot_Dschrgs AS n,
                   Avg_Submtd_Cvrd_Chrg AS charge, Avg_Tot_Pymt_Amt AS pay,
                   Avg_Mdcr_Pymt_Amt AS medicare
            FROM inpatient
        """).df()
        geo = con.sql("""
            SELECT DRG_Cd AS drg, DRG_Desc AS name, Tot_Dschrgs AS n, Avg_Tot_Pymt_Amt AS pay,
                   Avg_Mdcr_Pymt_Amt AS medicare
            FROM inpatient_geography WHERE Rndrng_Prvdr_Geo_Lvl = 'National'
        """).df()
    main["metro"] = is_metro(main["ruca"])
    base = compare(main, min_n, min_hospitals, min_rows)
    main["other"] = main["pay"] - main["medicare"]
    main["other_share"] = main["other"] / main["pay"]
    return {
        "main": main,
        "geo": geo,
        "base": base,
        "CHANGED": CHANGED,
        "UNUSUAL": UNUSUAL,
        "between": between,
    }
