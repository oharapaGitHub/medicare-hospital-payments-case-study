"""Can the flags be accounted for within a hospital? Small helpers for notebook 13.

Rule B flags (payment_signal.run_signal) are tested against three explanations that the public
file can only partly settle: outlier payments (from charges and the hospital's cost-to-charge
ratios, CCRs), the hospital's outlier share, and payers other than Medicare. The helpers also work
out the payment gap behind each flag: actual minus expected payment, where expected payment is
what rule B compares with (the median benchmark of the other hospitals times the hospital's
typical payment ratio). A gap is a payment to explain, never a saving or an overpayment.
"""

import numpy as np
import pandas as pd

from hospital_analysis import peer_check as pc

# Fixed-loss amount stated in CMS's FY [federal fiscal year] 2024 IPPS [Inpatient Prospective
# Payment System] Final Rule Impact File variable descriptions (footnote to OUTFACT_F).
FIXED_LOSS_FY2024 = 42_750
CCR_COLUMNS = {"Provider Number": "ccn", "Operating CCR": "operating", "Capital CCR": "capital"}
UNEXPLAINED = "not accounted for"


def read_ccrs(path):
    """The operating and capital cost-to-charge ratios by ccn from an Impact File (title on the
    first line, then tab-separated columns). The Name column is never read. Blanks are NaN."""
    d = pd.read_csv(
        path,
        sep="\t",
        skiprows=1,
        usecols=list(CCR_COLUMNS),
        dtype=str,
        encoding="latin-1",
        keep_default_na=False,
    ).rename(columns=CCR_COLUMNS)
    d = d.apply(lambda s: s.str.strip())
    d = d[d["ccn"] != ""].set_index("ccn")
    return d[["operating", "capital"]].apply(lambda s: pd.to_numeric(s.replace("", np.nan)))


def estimated_cost(rows, ccrs):
    """Each row's estimated cost per stay: average covered charges x (operating + capital CCR),
    the way CMS estimates a stay's cost for the outlier test. NaN where a ratio is missing."""
    ratio = ccrs["operating"] + ccrs["capital"]
    return rows["charge"] * rows["ccn"].map(ratio)


def beyond_fixed_loss(cost, payment, fixed_loss=FIXED_LOSS_FY2024):
    """True where the estimated cost is more than the payment plus the fixed-loss amount. For a
    single stay, cost > payment + fixed loss holds exactly when an outlier payment is made (CMS
    pays 80% of the cost above DRG payment + fixed loss); on an average of stays it is a strict
    test. A missing cost is False."""
    return (cost > payment + fixed_loss).fillna(False)


def expected_payment(run):
    """For a compare_peers() run (columns ccn, drg, n, pay, pay_peers, pay_level), the expected
    payment per stay (benchmark x typical ratio), the gap per stay (actual - expected) and the
    gap times stays. Indexed by (ccn, drg)."""
    d = run.set_index(["ccn", "drg"])
    expected = d["pay_peers"] * np.exp(d["pay_level"])
    gap = d["pay"] - expected
    return pd.DataFrame({"expected": expected, "gap per stay": gap, "gap x stays": gap * d["n"]})


def same_side(side, left):
    """True where a log adjusted ratio `left` is beyond the rule's line on the flag's own side:
    1.5 or more for a high flag, two-thirds or less for a low one. NaN is False."""
    return ((side == "high") & (left >= pc.HIGH)) | ((side == "low") & (left <= -pc.HIGH))


def first_reason(tests):
    """For each row, the name of the first column (in order) that is True, else UNEXPLAINED, so
    every flag gets exactly one reason and the shares add up."""
    if tests.isna().any().any():
        raise ValueError("A test value is missing")
    out = pd.Series(UNEXPLAINED, index=tests.index, dtype=object)
    for name in reversed(list(tests.columns)):
        out[tests[name].astype(bool)] = name
    return out


def fit_strength(y, x):
    """How well x tracks y, on the pairs where both are present: rows, Pearson and Spearman
    correlations, and R² of a straight-line fit of y on x (the squared Pearson correlation)."""
    d = pd.DataFrame({"x": np.asarray(x, dtype=float), "y": np.asarray(y, dtype=float)}).dropna()
    if len(d) < 3:
        raise ValueError("Expected at least three complete pairs")
    pearson = float(np.corrcoef(d["x"], d["y"])[0, 1])
    ranks = d.rank()
    spearman = float(np.corrcoef(ranks["x"], ranks["y"])[0, 1])
    return {"rows": len(d), "pearson": pearson, "spearman": spearman, "r2": pearson**2}


def group_folds(groups, folds=10, seed=2024):
    """A fold number (0 to folds - 1) for each row, with all rows of a group (a hospital) in the
    same fold. Groups are shuffled with `seed`, then dealt to the folds in turn."""
    groups = np.asarray(groups)
    unique = np.unique(groups)
    if len(unique) < folds:
        raise ValueError("Expected at least as many hospitals as folds")
    order = np.random.default_rng(seed).permutation(len(unique))
    fold_of = pd.Series(np.empty(len(unique), dtype=int), index=unique)
    fold_of.iloc[order] = np.arange(len(unique)) % folds
    return fold_of.reindex(groups).to_numpy()


def grouped_cv_r2(y, X, groups, folds=10, seed=2024):
    """Out-of-fold R² of a least-squares fit (with an intercept) of y on the columns of X, with
    folds by group (hospital), so no hospital is in both the fit and the rows it predicts.
    R² = 1 - (sum of squared out-of-fold errors) / (sum of squares around the mean of y); it can
    be below 0 when the fit predicts worse than the mean."""
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float).reshape(len(y), -1)
    A = np.column_stack([np.ones(len(y)), X])
    fold = group_folds(groups, folds, seed)
    pred = np.empty(len(y))
    for f in range(folds):
        test = fold == f
        coef, *_ = np.linalg.lstsq(A[~test], y[~test], rcond=None)
        pred[test] = A[test] @ coef
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())
