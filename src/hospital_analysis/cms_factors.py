"""The three CMS [Centers for Medicare & Medicaid Services] rural payment rules in the
CMS-expected level, decided on 3 December 2026.

Before that date the expected level used four policy factors (wage index, IME [Indirect Medical
Education] add-on, DSH [Disproportionate Share Hospital] add-on and cost of living). Notebook 07
found that these over-correct for hospitals outside cities because they leave out CMS's rural
rules, so three more terms now join them:

- Sole Community Hospital (SCH): provider type 16 or 17, as 0/1. An SCH may be paid from its own
  hospital-specific rate, a different formula, so it is a label, not an amount;
- Medicare-Dependent Hospital (MDH): the CAA [Consolidated Appropriations Act] 2024 flag, as 0/1,
  for the same reason;
- the low-volume adjustment (CAA 2024 column) as a log, because it multiplies the payment like the
  wage index does. A blank means none (1).

Every module that builds the CMS-expected level takes these terms (and the column names) from here,
so they can't drift. charts_area.status_flags() keeps a separate 0/1 coding, used only to group
hospitals and for notebook 07's step test.
"""

import numpy as np
import pandas as pd

RURAL = (
    "Sole Community Hospital",
    "Medicare-Dependent Hospital",
    "Low-volume adjustment",
)
# Impact File columns read for the rural rules, and their short names.
RURAL_COLUMNS = {
    "Provider Type": "ptype",
    "MDH Flag, CAA 2024": "mdh",
    "Low-Volume Hospital Payment Adjustment, CAA 2024": "lv",
}
SCH_TYPES = ("16", "17")


def rural_terms(ptype, mdh, lv):
    """The three rural terms, one row per hospital (the index of `ptype`): SCH and MDH as 0/1 and
    the log of the low-volume adjustment (blank = none). A hospital whose provider type is
    missing (no Impact File row, for example after a reindex) gets NaN in all three, not zeros."""
    missing = pd.Series(ptype).isna()
    ptype = pd.Series(ptype).astype(str).str.strip()
    mdh = pd.Series(mdh).astype(str).str.strip()
    lv = pd.to_numeric(pd.Series(lv).replace("", np.nan)).fillna(1.0)
    if (lv < 1).any():
        raise ValueError("A low-volume adjustment below 1 isn't possible")
    terms = pd.DataFrame(
        {
            RURAL[0]: ptype.isin(SCH_TYPES).astype(float),
            RURAL[1]: (mdh == "Y").astype(float),
            RURAL[2]: np.log(lv.astype(float)),
        },
        index=ptype.index,
    )
    terms[missing.to_numpy()] = np.nan
    return terms


# ---------------------------------------------------------------- uncompensated care (eighth term)

# Decided by the user on 3 December 2026: uncompensated care payments (UCP) are the eighth term of
# the CMS-expected level, in the additive form. UCP is paid on each claim as a flat dollar amount per
# stay (CMS transmittals for FY 2024 and FY 2025; notebook 11, section 1), and it is
# inside both payment fields (the dataset's technical specification and ResDAC [Research Data
# Assistance Center]; a slope of about 1 in notebook 11's inclusion test, section 2b). A flat
# amount raises a cheap stay by a bigger share than a costly one, so it is taken off each row's
# payment BEFORE any ratio is formed, instead of being fitted as a multiplier.
UCP_COLUMN = "UCP Per Claim Amount"
FY2024_SHARE = 0.75  # calendar 2024 = 9 months of FY 2024 (Jan-Sep) and 3 months of FY 2025


def read_ucp_per_claim(path):
    """The UCP dollars per claim by CCN [CMS Certification Number] from one Impact File (title on
    the first line, then tab-separated columns). Only two columns are read; never Name. A blank
    amount means no UCP (0)."""
    d = pd.read_csv(
        path,
        sep="\t",
        skiprows=1,
        usecols=["Provider Number", UCP_COLUMN],
        dtype=str,
        encoding="latin-1",
        keep_default_na=False,
    )
    d = d.apply(lambda s: s.str.strip())
    d = d[d["Provider Number"] != ""].set_index("Provider Number")[UCP_COLUMN]
    d.index.name = "ccn"
    return pd.to_numeric(d.replace("", np.nan)).fillna(0.0).rename("ucp")


def calendar_2024_ucp(fy2024, fy2025):
    """The per-claim amount paid during calendar 2024: 0.75 x FY 2024 + 0.25 x FY 2025. A hospital
    missing from one year's file is taken to have had no UCP in that year (an assumption)."""
    every = fy2024.index.union(fy2025.index)
    a = fy2024.reindex(every).fillna(0.0)
    b = fy2025.reindex(every).fillna(0.0)
    return (FY2024_SHARE * a + (1 - FY2024_SHARE) * b).rename("ucp")


def net_of_ucp(rows, ucp, scale=1.0):
    """Take each hospital's UCP per claim off both payment columns (pay and medicare) of every row.
    A hospital missing from `ucp` has none taken off (an assumption: no Impact File row). Rows
    whose payment is not above the amount on either column can't form a ratio, so they are dropped.
    `scale` takes off that share of the amount instead (1, the whole amount, is the decided rule;
    other values are for sensitivity checks only). A missing payment is an error, not a drop.
    Returns the net rows (same columns; the input is not changed) and the number dropped."""
    if scale < 0:
        raise ValueError("The UCP scale can't be negative")
    if rows[["pay", "medicare"]].isna().any().any():
        raise ValueError("A payment is missing; net_of_ucp needs both payments on every row")
    amount = scale * rows["ccn"].map(ucp).fillna(0.0)
    net = rows.assign(pay=rows["pay"] - amount, medicare=rows["medicare"] - amount)
    keep = (net["pay"] > 0) & (net["medicare"] > 0)
    return net[keep].reset_index(drop=True), int((~keep).sum())
