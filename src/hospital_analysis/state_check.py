"""Helpers for notebook 09: does a hospital's state explain its payments, beyond the CMS factors?

Every payment gap is a natural log, so 0 means the same as the peer level and log(1.5) means 50 per
cent higher. A hospital's level ("h") is the average of its rows' log payment ratios. The CMS
[Centers for Medicare & Medicaid Services] policy factors are wage index, IME [Indirect Medical
Education] add-on, DSH [Disproportionate Share Hospital] add-on and the cost-of-living adjustment.
Since 3 December 2026 the CMS-expected level adds the three rural payment rules (cms_terms(), seven
terms in all); policy_terms() alone is kept for the four-factor comparison. Nothing here names a hospital or shows a CCN [CMS Certification
Number]; hospitals are only counted, averaged or plotted as anonymous dots.
"""

import numpy as np
import pandas as pd

from hospital_analysis import cms_factors as cf
from hospital_analysis.peer_check import compare_peers, draft_signal, leave_one_out_median

MARYLAND = "MD"
# Two separate signals (decided 3 December 2026): total payment and Medicare payment.
MEASURES = {"Total payment": "pay", "Medicare payment": "medicare"}

# Columns read from the FY [federal fiscal year] 2025 IPPS [Inpatient Prospective Payment System]
# Impact File, and their short names. The Name column is never read.
IMPACT_COLUMNS = {
    "Provider Number": "ccn",
    "FY 2025 Wage Index": "wi",
    "TCHOP": "ime",
    "DSHOPP": "dsh",
    "Cost of Living Adjustment": "cola",
} | cf.RURAL_COLUMNS
_TEXT = {"ccn", "ptype", "mdh"}
POLICY = (
    "Wage index",
    "Teaching add-on (IME)",
    "Low-income add-on (DSH)",
    "Cost of living (Alaska, Hawaii)",
)
STATUS = cf.RURAL


# ---------------------------------------------------------------- reading the Impact File


def read_impact(path):
    """Read the named columns of an Impact File (tab-separated, title on the first line), one row
    per hospital, indexed by ccn. Blank numbers become NaN."""
    d = pd.read_csv(
        path,
        sep="\t",
        skiprows=1,
        usecols=list(IMPACT_COLUMNS),
        dtype=str,
        encoding="latin-1",
        keep_default_na=False,
    ).rename(columns=IMPACT_COLUMNS)
    d = d.apply(lambda s: s.str.strip())
    d = d[d["ccn"] != ""].set_index("ccn")
    for c in set(d.columns) - _TEXT:
        d[c] = pd.to_numeric(d[c].replace("", np.nan))
    return d


def policy_terms(impact):
    """The four signed-off CMS policy factors, on a log scale. A blank add-on means none."""
    return pd.DataFrame(
        {
            POLICY[0]: np.log(impact["wi"]),
            POLICY[1]: np.log1p(impact["ime"].fillna(0)),
            POLICY[2]: np.log1p(impact["dsh"].fillna(0)),
            POLICY[3]: np.log(impact["cola"]),
        },
        index=impact.index,
    )


def status_terms(impact):
    """Three CMS rural payment rules: Sole Community Hospital (provider type 16 or 17) and
    Medicare-Dependent Hospital (the CAA [Consolidated Appropriations Act] 2024 flag) as 0/1, and
    the log of the low-volume adjustment (blank = none). Part of the CMS-expected level since
    3 December 2026 (see cms_terms())."""
    return cf.rural_terms(impact["ptype"], impact["mdh"], impact["lv"])


def cms_terms(impact):
    """The seven terms of the CMS-expected level (decided 3 December 2026): the four policy
    factors, then the three rural payment rules."""
    return policy_terms(impact).join(status_terms(impact))


# ---------------------------------------------------------------- hospitals and states


def hospital_levels(rows):
    """One row per hospital (indexed by ccn): its state, its level h (the average of its rows'
    log payment ratios) and its number of rows."""
    if (rows.groupby("ccn")["state"].nunique() > 1).any():
        raise ValueError("A hospital is in more than one state")
    return rows.groupby("ccn").agg(
        state=("state", "first"), h=("pay_gap", "mean"), rows=("pay_gap", "size")
    )


def state_counts(main, rows):
    """Hospitals and rows per state, in the whole main file and in the analysis, with a status:
    analysed, Maryland left out, or no hospital passed the minimums."""
    out = pd.DataFrame(
        {
            "hospitals in file": main.groupby("state")["ccn"].nunique(),
            "rows in file": main.groupby("state").size(),
            "hospitals analysed": rows.groupby("state")["ccn"].nunique(),
            "rows analysed": rows.groupby("state").size(),
        }
    )
    out = out.fillna(0).astype(int)
    out["status"] = np.select(
        [out.index == MARYLAND, out["hospitals analysed"] > 0],
        ["left out: sets its own rates", "analysed"],
        "no hospital passed the minimums",
    )
    return out.sort_values(["hospitals analysed", "hospitals in file"], ascending=False)


def indicators(states):
    """One 0/1 column per state, leaving out the first state alphabetically (the reference),
    so the columns don't repeat the intercept."""
    return pd.get_dummies(states, dtype=float).iloc[:, 1:]


# ---------------------------------------------------------------- fitting


def _design(x):
    x = np.asarray(x, dtype=float).reshape(len(x), -1)
    return np.column_stack([np.ones(len(x)), x])


def fit(y, x):
    """Least squares with an intercept. Returns the coefficients (intercept first), fitted values
    (same index as y), R-squared, adjusted R-squared and the number of terms (not counting the
    intercept). Adjusted R-squared charges for each extra term, so noise can't raise it for free."""
    a = _design(x)
    coef, *_ = np.linalg.lstsq(a, np.asarray(y, dtype=float), rcond=None)
    fitted = pd.Series(a @ coef, index=y.index)
    r2 = r_squared(y.to_numpy(), fitted.to_numpy())
    k, n = a.shape[1] - 1, len(y)
    return {
        "coef": pd.Series(coef, index=["intercept", *x.columns]),
        "fitted": fitted,
        "r2": r2,
        "adj_r2": 1 - (1 - r2) * (n - 1) / (n - k - 1),
        "terms": k,
    }


def r_squared(y, pred):
    """Share of the spread in y that pred explains (can be below 0 if pred is worse than the
    plain average)."""
    return float(1 - ((y - pred) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def cv_fitted(y, x, folds=10, seed=2024):
    """Out-of-fold predictions (k-fold cross-validation by hospital): the hospitals are split
    into `folds` groups at random, and each group is predicted by a fit to the other groups only,
    so no hospital ever helps predict itself."""
    yv = np.asarray(y, dtype=float)
    a = _design(x)
    idx = np.random.default_rng(seed).permutation(len(yv))
    pred = np.empty(len(yv))
    for f in range(folds):
        test = idx[f::folds]
        train = np.setdiff1d(idx, test)
        coef, *_ = np.linalg.lstsq(a[train], yv[train], rcond=None)
        pred[test] = a[test] @ coef
    return pred


def row_share(rows, fitted_by_ccn):
    """Share of the spread of every row's log payment ratio explained when each row is given its
    hospital's fitted value."""
    left = rows["pay_gap"] - rows["ccn"].map(fitted_by_ccn)
    return float(1 - left.var(ddof=0) / rows["pay_gap"].var(ddof=0))


def compare_models(hosp, rows, designs, folds=10, seed=2024):
    """For each named design (columns indexed by ccn), fit the hospital levels h and report the
    number of terms, R-squared, adjusted R-squared, out-of-sample (cross-validated) R-squared, and
    the share of row-level spread explained, in-sample and out-of-sample."""
    y = hosp["h"]
    out = {}
    for name, x in designs.items():
        x = x.loc[y.index]
        f = fit(y, x)
        cv = cv_fitted(y, x, folds, seed)
        out[name] = {
            "terms": f["terms"],
            "r2": f["r2"],
            "adj_r2": f["adj_r2"],
            "cv_r2": r_squared(y.to_numpy(), cv),
            "row_share": row_share(rows, f["fitted"]),
            "cv_row_share": row_share(rows, pd.Series(cv, index=y.index)),
        }
    return pd.DataFrame(out).T.astype({"terms": int})


# ---------------------------------------------------------------- between states, and chance


def between_share(values, groups):
    """Share of the spread (variance) of values that lies between the group averages."""
    values = pd.Series(np.asarray(values, dtype=float))
    groups = pd.Series(np.asarray(groups))
    total = values.var(ddof=0)
    if total == 0:
        return 0.0
    return float(values.groupby(groups).transform("mean").var(ddof=0) / total)


def chance_test(values, groups, draws=999, seed=2024):
    """How much of the spread lies between groups, compared with what chance gives when the same
    values are shuffled at random between groups of the same sizes. p is the share of shuffles
    (counting the real one) at least as large as the real share."""
    v = np.asarray(values, dtype=float)
    g = np.asarray(groups)
    rng = np.random.default_rng(seed)
    observed = between_share(v, g)
    sims = np.array([between_share(rng.permutation(v), g) for _ in range(draws)])
    return {
        "observed": observed,
        "chance middle": float(np.median(sims)),
        "chance 95%": float(np.percentile(sims, 95)),
        "p": float((1 + (sims >= observed).sum()) / (draws + 1)),
    }


def chance_range(num, den, sizes, draws=2000, seed=2024, level=0.95):
    """For each group size n: the range that sum(num) / sum(den) falls in for `level` of random
    sets of n hospitals, drawn from all hospitals without replacement. With den all 1 this is the
    range of an average of n hospitals; with den = rows it is a rate per row."""
    num, den = np.asarray(num, dtype=float), np.asarray(den, dtype=float)
    rng = np.random.default_rng(seed)
    tail = 100 * (1 - level) / 2
    out = {}
    for n in sizes:
        picks = np.array([rng.choice(len(num), n, replace=False) for _ in range(draws)])
        stat = num[picks].sum(axis=1) / den[picks].sum(axis=1)
        out[n] = dict(
            zip(("low", "middle", "high"), np.percentile(stat, [tail, 50, 100 - tail]), strict=True)
        )
    return pd.DataFrame(out).T


def state_table(num, den, groups, draws=2000, seed=2024, level=0.95):
    """Per state: hospitals, value (sum(num) / sum(den)), the chance range for a state of that
    size, and where the value sits: above, below or within the range. Sorted low to high."""
    num, den, groups = (pd.Series(np.asarray(s)) for s in (num, den, groups))
    out = pd.DataFrame(
        {
            "hospitals": groups.value_counts(),
            "value": num.groupby(groups).sum() / den.groupby(groups).sum(),
        }
    )
    rng = chance_range(num, den, sorted(out["hospitals"].unique()), draws, seed, level)
    out = out.join(rng, on="hospitals")
    out["where"] = np.select(
        [out["value"] > out["high"], out["value"] < out["low"]], ["above", "below"], "within"
    )
    return out.sort_values("value")


def overlap(h, expected, groups):
    """How much of the spread between state averages of h the CMS-expected level already carries:
    the variance (hospital-weighted) of state averages of h, and of h minus expected."""
    h, expected, groups = (pd.Series(np.asarray(s)) for s in (h, expected, groups))

    def between(v):
        return float(v.groupby(groups).transform("mean").var(ddof=0))

    before, after = between(h), between(h - expected)
    return {
        "between, payment level": before,
        "between, after CMS": after,
        "carried by CMS": 1 - after / before,
    }


def factor_between_shares(x, groups):
    """For each column, the share of its spread that lies between states (0 if it doesn't vary)."""
    return pd.Series({c: between_share(x[c], groups) for c in x.columns})


# ---------------------------------------------------------------- flags


def left_after_shift(rows, shift):
    """Recompute each row's log adjusted ratio after subtracting `shift` from its log payment
    ratio: the gap minus the median of the hospital's OTHER gaps. A shift that is the same for
    every row of a hospital (such as a state level) cancels out."""
    gap = rows["pay_gap"] - shift
    return gap - gap.groupby(rows["ccn"]).transform(leave_one_out_median)


def flag_counts(signal, hospitals):
    """Rows firing high, low and in total per hospital, with 0 for hospitals with no flags.
    `signal` is indexed by (ccn, drg) with a column side."""
    counts = (
        pd.crosstab(signal.index.get_level_values("ccn"), signal["side"])
        .reindex(index=hospitals, columns=["high", "low"])
        .fillna(0)
        .astype(int)
    )
    counts["flagged"] = counts.sum(axis=1)
    counts.columns.name = None
    return counts


def top_share(flagged, groups, k=1):
    """Per state, the share of its flagged rows at its `k` most-flagged hospitals (NaN with no
    flags): near 1 means a few hospitals drive the state's figure."""
    by = flagged.groupby(groups)
    top = by.apply(lambda s: s.nlargest(k).sum())
    return (top / by.sum()).where(by.sum() > 0)


def flag_summary(counts, rows, groups, min_hospitals=10, min_flags=10):
    """Per state: hospitals, rows, flagged rows (high, low and all), the rate per row, how many
    hospitals have a flag, and the share of the state's flags at its most-flagged hospital.
    `counts` comes from flag_counts(); `rows` is each hospital's number of rows. For privacy the
    top-hospital share is left blank (NaN) for states with fewer than `min_hospitals` hospitals or
    fewer than `min_flags` flagged rows, where it could point at one findable hospital; and the
    number of hospitals flagged is left blank in states with fewer than `min_hospitals`
    hospitals, where "5 of 6" would split the state's hospitals."""
    by = counts.groupby(groups)
    out = by[["high", "low", "flagged"]].sum()
    out.insert(0, "rows", rows.groupby(groups).sum())
    out.insert(0, "hospitals", by.size())
    out["rate"] = out["flagged"] / out["rows"]
    flagged_hospitals = (counts["flagged"] > 0).groupby(groups).sum()
    out["hospitals flagged"] = flagged_hospitals.where(out["hospitals"] >= min_hospitals)
    shown = (out["hospitals"] >= min_hospitals) & (out["flagged"] >= min_flags)
    out["top hospital share"] = top_share(counts["flagged"], groups).where(shown)
    return out


def share_positive(values, groups, min_hospitals=10):
    """Per state, the share of its hospitals with a value above 0. For privacy, a split (neither
    none nor all) is left blank (NaN) in states with fewer than `min_hospitals` hospitals, where
    "1 of 6" would point at single hospitals; "none" and "all" describe the whole group."""
    share = (values > 0).groupby(groups).mean()
    size = values.groupby(groups).size()
    split = (share > 0) & (share < 1)
    return share.where(~(split & (size < min_hospitals)))


def in_state_peer_share(rows, minimum=10):
    """Share of rows whose type of stay has at least `minimum` hospitals in the same state: the
    rows that could be compared with in-state peers under the project's 10-hospital minimum."""
    n = rows.groupby(["state", "drg"])["ccn"].transform("nunique")
    return float((n >= minimum).mean())


# ---------------------------------------------------------------- two measures


def _as_pay(main, column):
    if column not in MEASURES.values():
        raise ValueError("Expected the payment column to be pay or medicare")
    return main.assign(pay=main[column])


def measure_rows(main, changed, column, **minimums):
    """The rough result's rows (weighted peer level) for one payment measure: `column` is "pay"
    (total payment) or "medicare" (Medicare payment). `minimums` go to compare_peers()."""
    return compare_peers(_as_pay(main, column), changed, "weighted", **minimums)


def measure_signal(main, changed, column, rule, **minimums):
    """The draft signal's fired rows under `rule` for one payment measure ("pay" or "medicare")."""
    return draft_signal(_as_pay(main, column), changed, rule, **minimums)


def rows_control(hosp):
    """The log of each hospital's number of rows, used only as a control (allowed by decision;
    it is not a comparison by hospital size)."""
    return pd.DataFrame({"Rows per hospital (log)": np.log(hosp["rows"])}, index=hosp.index)


def state_signal(table, ratio=1.25):
    """DRAFT state-level check: the states (from state_table()) that are outside their chance range
    AND whose typical ratio is at least `ratio` or at most 1 / `ratio`. Both conditions, so a
    large state with a tiny but steady gap doesn't fire, and nor does a small state's noise."""
    material = table["value"].abs() >= np.log(ratio)
    return table.index[(table["where"] != "within") & material]


def centred(table):
    """A state table's values measured from the typical random set of hospitals (the middle of the
    chance ranges), so 0 means "as typical a random set would be"."""
    return table["value"] - table["middle"].median()


def point_gain(before, after):
    """The gain in percentage points between two shares, worked out from the shares rounded to one
    decimal place, so it always matches the rounded labels on a chart."""
    return round(round(100 * after, 1) - round(100 * before, 1), 1)


def national_rate(flagged, rows):
    """All flagged rows divided by all rows."""
    return float(flagged.sum() / rows.sum())


def without_in_state_peers(rows, hospitals, minimum=10):
    """The share of rows whose type of stay has fewer than `minimum` hospitals in the same state,
    and the share of those rows that are in small states (fewer than `minimum` hospitals in all).
    `hospitals` gives each state's number of hospitals."""
    n = rows.groupby(["state", "drg"])["ccn"].transform("nunique")
    lacking = rows[n < minimum]
    small = lacking["state"].map(hospitals) < minimum
    return {
        "share of rows": float(len(lacking) / len(rows)),
        "share of them in small states": float(small.mean()),
    }


def moves_away(before, after):
    """The states whose value after the CMS factors is further from 0 (typical) than before: the
    CMS factors expect less (or more) than these states' hospitals are paid, so the gap grows."""
    after = after.loc[before.index]
    return before.index[after.abs() > before.abs()]
