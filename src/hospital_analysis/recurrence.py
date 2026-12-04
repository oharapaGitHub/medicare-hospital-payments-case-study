"""Do the 2024 rule B flags recur in 2023? (notebook 15; pre-registered in
findings/technical/sources/recurrence_2023_preregistration.md.)

- read_rows(): the calendar 2023 (or any year's) "by Provider and Service" CSV [comma-separated
  values], with the same columns as the 2024 database and never the hospital name;
- read_factors_before_caa(): the seven terms of the CMS [Centers for Medicare & Medicaid Services]
  -expected level from an Impact File older than FY [federal fiscal year] 2025, which has no CAA
  [Consolidated Appropriations Act] 2024 columns: MDH [Medicare-Dependent Hospital] from provider
  type 14 or 15 and the low-volume adjustment from "Low Volume Hospital Adjustment" (assumptions);
- with_fallback(): fill hospitals missing from one factor table from another;
- changed_codes(): DRG [Diagnosis Related Group] codes present in only one of two files, or whose
  description differs (a data-based stand-in for CMS's list of code changes);
- sides(), recurrence(), bootstrap_lift(), wilson(): the recurrence rate, the base rate among rows
  not flagged in 2024, the lift and their intervals.

A recurring flag is a more stable reason for an expert to look, not a finding that a payment is
wrong.
"""

import numpy as np
import pandas as pd

from hospital_analysis import cms_factors as cf
from hospital_analysis import extremes_after as ea

COLUMNS = {
    "Rndrng_Prvdr_CCN": "ccn",
    "Rndrng_Prvdr_State_Abrvtn": "state",
    "DRG_Cd": "drg",
    "Tot_Dschrgs": "n",
    "Avg_Submtd_Cvrd_Chrg": "charge",
    "Avg_Tot_Pymt_Amt": "pay",
    "Avg_Mdcr_Pymt_Amt": "medicare",
    "DRG_Desc": "desc",
}
MDH_TYPES = (
    "14",
    "15",
)  # Provider Specific File: MDH, and MDH that is also a rural referral centre


def read_rows(path):
    """One year's main-file rows: ccn, state, drg, n, charge, pay, medicare and the DRG
    description. Codes stay text (leading zeros); the name and address columns are never read."""
    d = pd.read_csv(
        path,
        usecols=list(COLUMNS),
        dtype={"Rndrng_Prvdr_CCN": str, "DRG_Cd": str},
        encoding="latin-1",
    ).rename(columns=COLUMNS)
    return d[list(COLUMNS.values())]


def read_factors_before_caa(path):
    """The seven terms of the CMS-expected level from a FY 2023 or FY 2024 Impact File, indexed by
    ccn, on the same scales as extremes_after.read_policy_factors(). The Name column is never read.
    A file with no low-volume column (FY 2023) is read as no adjustment for every hospital."""
    header = pd.read_csv(path, sep="\t", skiprows=1, nrows=0, encoding="latin-1").columns
    wage = next(
        c for c in header if c.strip().startswith("FY ") and c.strip().endswith("Wage Index")
    )
    use = {
        "Provider Number": "ccn",
        wage: "wi",
        "TCHOP": "ime",
        "DSHOPP": "dsh",
        "Cost of Living Adjustment": "cola",
        "Provider Type": "ptype",
    }
    if "Low Volume Hospital Adjustment" in header:  # the FY 2023 file has no such column
        use["Low Volume Hospital Adjustment"] = "lv"
    d = pd.read_csv(
        path,
        sep="\t",
        skiprows=1,
        usecols=list(use),
        dtype=str,
        encoding="latin-1",
        keep_default_na=False,
    ).rename(columns=use)
    d = d.apply(lambda s: s.str.strip())
    d = d[d["ccn"] != ""].set_index("ccn")
    v = d[["wi", "ime", "dsh", "cola"]].apply(lambda s: pd.to_numeric(s.replace("", np.nan)))
    policy = pd.DataFrame(
        {
            ea.FACTORS[0]: np.log(v["wi"]),
            ea.FACTORS[1]: np.log1p(v["ime"].fillna(0)),
            ea.FACTORS[2]: np.log1p(v["dsh"].fillna(0)),
            ea.FACTORS[3]: np.log(v["cola"]),
        }
    )
    if "lv" not in d:
        d["lv"] = ""  # no column: no low-volume adjustment (an assumption)
    mdh = d["ptype"].isin(MDH_TYPES).map({True: "Y", False: ""})
    return policy.join(cf.rural_terms(d["ptype"], mdh, d["lv"]))


def with_fallback(primary, fallback):
    """`primary`, plus the rows of `fallback` for hospitals missing from `primary`."""
    extra = fallback.loc[fallback.index.difference(primary.index)]
    return pd.concat([primary, extra])


def _norm(s):
    return s.str.upper().str.split().str.join(" ")


def changed_codes(a, b):
    """DRG codes in only one of two years' rows (columns drg, desc), or whose description differs
    (ignoring case and spacing). Sorted list of codes."""
    da = a.drop_duplicates("drg").set_index("drg")["desc"].pipe(_norm)
    db = b.drop_duplicates("drg").set_index("drg")["desc"].pipe(_norm)
    only = da.index.symmetric_difference(db.index)
    both = da.index.intersection(db.index)
    renamed = both[(da[both] != db[both]).to_numpy()]
    return sorted(set(only) | set(renamed))


def sides(scored, fired):
    """Side of every scored row (a (ccn, drg) index): 'high', 'low' or 'normal'."""
    return fired["side"].reindex(scored).fillna("normal").rename("side")


def wilson(k, n, z=1.959964):
    """Wilson 95% interval for k successes out of n (NaN, NaN when n is 0)."""
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (centre - half, centre + half)


def _counts(d, side, same_hospitals=False):
    """Per-hospital counts: 2024 flags, comparable flags, recurring, opposite side, comparable
    unflagged rows and those that fire on `side` in 2023."""
    other = "low" if side == "high" else "high"
    comp = d["side23"].notna()
    flag = d["side24"] == side
    normal = d["side24"] == "normal"
    c = (
        pd.DataFrame(
            {
                "flags": flag,
                "comp": flag & comp,
                "recur": flag & (d["side23"] == side),
                "opp": flag & (d["side23"] == other),
                "base_n": normal & comp,
                "base_k": normal & comp & (d["side23"] == side),
            }
        )
        .groupby(d["ccn"].to_numpy())
        .sum()
    )
    if same_hospitals:
        c = c[c["comp"] > 0]
    return c


def _summarise(t):
    rate = t["recur"] / t["comp"] if t["comp"] else np.nan
    base = t["base_k"] / t["base_n"] if t["base_n"] else np.nan
    lift = rate / base if base and base > 0 else (np.inf if rate and rate > 0 else np.nan)
    return rate, base, lift


def recurrence(d, side, same_hospitals=False):
    """Recurrence of 2024 flags on `side`. `d` has one row per 2024 scored row with columns ccn,
    side24 ('high'/'low'/'normal') and side23 (the 2023 side, NaN where the row is not scored in
    2023). With same_hospitals, the base rate uses only hospitals with a comparable flag."""
    c = _counts(d, side, same_hospitals)
    t = c.sum()
    if same_hospitals:
        t["flags"] = int((d["side24"] == side).sum())
    rate, base, lift = _summarise(t)
    return {
        "flags 2024": int(t["flags"]),
        "comparable": int(t["comp"]),
        "recur": int(t["recur"]),
        "opposite side": int(t["opp"]),
        "rate": rate,
        "base comparable": int(t["base_n"]),
        "base hits": int(t["base_k"]),
        "base rate": base,
        "lift": lift,
    }


def bootstrap_lift(d, side, n_boot=2000, seed=20261203, same_hospitals=False):
    """95% percentile interval of the lift from a bootstrap that resamples hospitals."""
    c = _counts(d, side, same_hospitals)[["comp", "recur", "base_n", "base_k"]].to_numpy(float)
    rng = np.random.default_rng(seed)
    w = rng.multinomial(len(c), np.full(len(c), 1 / len(c)), size=n_boot)
    s = w @ c
    with np.errstate(divide="ignore", invalid="ignore"):
        lift = (s[:, 1] / s[:, 0]) / (s[:, 3] / s[:, 2])
    lift = lift[np.isfinite(lift)]
    return tuple(np.percentile(lift, [2.5, 97.5]))


def standardised_lift(d, side, by):
    """Observed recurrences of comparable 2024 flags on `side` ÷ the number expected if each flag
    recurred at the base rate of its own stratum (column or columns `by`, for example the DRG or
    the stays band): indirect standardisation. Flags in a stratum with no comparable unflagged
    row are left out and counted."""
    comp = d["side23"].notna()
    flags = d[(d["side24"] == side) & comp]
    base = d[(d["side24"] == "normal") & comp]
    rate = (base["side23"] == side).groupby([base[c] for c in np.atleast_1d(by)]).mean()
    key = pd.MultiIndex.from_frame(flags[list(np.atleast_1d(by))])
    p = pd.Series(rate.reindex(key).to_numpy(), index=flags.index)
    has = p.notna()
    observed = int((flags.loc[has, "side23"] == side).sum())
    expected = float(p[has].sum())
    return {
        "observed": observed,
        "expected": expected,
        "lift": observed / expected if expected > 0 else np.nan,
        "flags without a base": int((~has).sum()),
    }
