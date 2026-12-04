"""The outlier share (OUTFACT_F): shown beside the flags as context, never in the expected level.

OUTFACT_F in CMS's [Centers for Medicare & Medicaid Services] FY [federal fiscal year] 2025 IPPS
[Inpatient Prospective Payment System] Impact File is CMS's estimate of a hospital's operating
outlier payments as a share of its federal operating IPPS payments; COUTFACT_F is the same for
capital payments. CMS's variable descriptions call them percentages, but the values are stored as
proportions (0.02 means 2 per cent).

It is kept out of the CMS-expected level (decided 3 December 2026): it is built from the
hospital's own past outlier payments, and outlier payments are inside total payment, so adjusting
for it would let the outcome explain itself. Blanks stay blank here, except in
with_outlier_term(), which follows the CMS page and treats a blank as 0 for the description fit.
"""

import numpy as np
import pandas as pd

# Columns read from the Impact File. The Name column is never read.
COLUMNS = {"Provider Number": "ccn", "OUTFACT_F": "operating", "COUTFACT_F": "capital"}
TERM = "Outlier share (OUTFACT_F)"
BESIDE = "Hospital outlier share (OUTFACT_F), context"
PERCENTILE = "Outlier share percentile among analysed hospitals"
GROUPS = (
    "No row firing",
    "At least one row firing",
    "At least one high row",
    "At least one low row",
)


def read_outlier_shares(path):
    """Read OUTFACT_F (operating) and COUTFACT_F (capital) from an Impact File (title on the first
    line, then tab-separated columns), one row per hospital, indexed by ccn. Blanks are NaN."""
    d = pd.read_csv(
        path,
        sep="\t",
        skiprows=1,
        usecols=list(COLUMNS),
        dtype=str,
        encoding="latin-1",
        keep_default_na=False,
    ).rename(columns=COLUMNS)
    d = d.apply(lambda s: s.str.strip())
    d = d[d["ccn"] != ""].set_index("ccn")
    return d[["operating", "capital"]].apply(lambda s: pd.to_numeric(s.replace("", np.nan)))


def describe(share):
    """Count, blanks, the share at exactly 0 (of hospitals with a value), quartiles, maximum and
    mean of an outlier share (a proportion)."""
    v = share.dropna()
    return {
        "hospitals": len(share),
        "blank": int(share.isna().sum()),
        "zero share": float((v == 0).mean()) if len(v) else np.nan,
        "25th percentile": v.quantile(0.25),
        "median": v.median(),
        "75th percentile": v.quantile(0.75),
        "maximum": v.max(),
        "mean": v.mean(),
    }


def with_outlier_term(factors, share):
    """`factors` with the outlier share added as log(1 + share), the way the CMS page did it;
    a blank, or a hospital missing from the file, counts as 0. For description only."""
    s = share.reindex(factors.index).fillna(0)
    return factors.assign(**{TERM: np.log1p(s)})


def flag_groups(fired, hospitals):
    """Split the analysis `hospitals` by what fires in `fired` (indexed by ccn and drg, with a
    side column): none, any row, any high row, any low row. A hospital can be in both the high
    and the low group. Each group is a sorted list of ccns."""
    hospitals = sorted(hospitals)
    ccn = fired.index.get_level_values("ccn")
    outside = set(ccn) - set(hospitals)
    if outside:
        raise ValueError(f"{len(outside)} firing hospitals are not in the analysis")
    high = set(ccn[fired["side"] == "high"])
    low = set(ccn[fired["side"] == "low"])
    return dict(
        zip(
            GROUPS,
            (
                [h for h in hospitals if h not in set(ccn)],
                sorted(set(ccn)),
                sorted(high),
                sorted(low),
            ),
            strict=True,
        )
    )


def compare_groups(share, groups):
    """describe() for each group of ccns, plus the share of the group's hospitals (with a value)
    above the median of every hospital in `share` (about 0.5 for a typical group)."""
    middle = share.median()
    out = {}
    for name, ccns in groups.items():
        s = share.reindex(pd.Index(ccns, dtype=object))
        v = s.dropna()
        above = float((v > middle).mean()) if len(v) else np.nan
        out[name] = describe(s) | {"share above the median of all": above}
    return pd.DataFrame(out).T


def beside_flags(fired, share, analysed):
    """Put each flagged hospital's outlier share beside its flagged rows, as context for the
    expert (decided 3 December 2026): flagged hospitals have about three times the median outlier
    share of unflagged ones (notebook 08). Also gives the share's percentile (0 to 100) among the
    `analysed` hospitals that have a share. A hospital with no share gets NaN in both, not 0."""
    known = share.reindex(pd.Index(analysed)).dropna()
    hospital = fired.index.get_level_values("ccn")
    value = share.reindex(hospital).to_numpy()
    rank = np.array([(known <= v).mean() * 100 if not np.isnan(v) else np.nan for v in value])
    return fired.assign(**{BESIDE: value, PERCENTILE: rank})
