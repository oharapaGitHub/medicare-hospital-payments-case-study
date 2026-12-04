"""Judge extreme rows AFTER allowing for each hospital's expected level (notebook 08).

Notebook 05's method (iv) keeps extreme rows out of the benchmark. It judges a row extreme by how
far its log payment is from the median for its type of stay, in scaled MADs [median absolute
deviations], BEFORE allowing for the hospital's usual level. Here the same rule is applied after
removing a hospital-wide level from every row, in one of two ways:

- "cms": the level CMS [Centers for Medicare & Medicaid Services] payment policy would lead us to
  expect, fitted from four FY [federal fiscal year] 2025 IPPS [Inpatient Prospective Payment
  System] Impact File factors (wage index, IME [Indirect Medical Education], DSH [Disproportionate
  Share Hospital], cost of living), plus, since 3 December 2026, the three rural payment rules in
  cms_factors (seven terms in all);
- "typical": the hospital's own typical distance from the median, on its OTHER types of stay.

"before" is notebook 05's rule (no level removed). Every gap is a natural log. Nothing here shows
whether a payment is right or wrong.
"""

from math import ceil

import numpy as np
import pandas as pd

from hospital_analysis import cms_factors as cf
from hospital_analysis import peer_check as pc

VERSIONS = ("before", "cms", "typical")
NAMES = {
    "before": "Before",
    "cms": "After (a): CMS-expected level",
    "typical": "After (b): typical payment ratio",
}
K_CUTS = (2.5, 3, 4)

# Columns read from the FY 2025 Impact File. The Name column is never read.
IMPACT_COLUMNS = {
    "Provider Number": "ccn",
    "FY 2025 Wage Index": "wi",
    "TCHOP": "ime",
    "DSHOPP": "dsh",
    "Cost of Living Adjustment": "cola",
} | cf.RURAL_COLUMNS
FACTORS = (
    "Wage index",
    "Teaching (IME)",
    "Low-income patients (DSH)",
    "Cost of living (Alaska, Hawaii)",
    *cf.RURAL,  # the three rural payment rules, added on 3 December 2026
)


# ---------------------------------------------------------------- policy factors


def read_policy_factors(path):
    """Read an Impact File (title on the first line, then tab-separated columns) and return the
    seven terms of the CMS-expected level, one row per hospital, indexed by ccn: the four policy
    factors on a log scale (a blank IME or DSH add-on means none) and the three rural payment
    rules from cms_factors.rural_terms()."""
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
    v = d[["wi", "ime", "dsh", "cola"]].apply(lambda s: pd.to_numeric(s.replace("", np.nan)))
    policy = pd.DataFrame(
        {
            FACTORS[0]: np.log(v["wi"]),
            FACTORS[1]: np.log1p(v["ime"].fillna(0)),
            FACTORS[2]: np.log1p(v["dsh"].fillna(0)),
            FACTORS[3]: np.log(v["cola"]),
        }
    )
    return policy.join(cf.rural_terms(d["ptype"], d["mdh"], d["lv"]))


def fit_expected_level(h, factors):
    """Least squares of each hospital's level `h` (indexed by ccn) on its policy factors, with an
    intercept. Returns the fitted ("expected") level for EVERY hospital in `factors`, the share of
    the spread in h it explains (R-squared), the coefficients and the number of hospitals fitted."""
    missing = h.index.difference(factors.index)
    if len(missing):
        raise ValueError(f"{len(missing)} hospitals have no policy factors")
    x = factors.loc[h.index]
    a = np.column_stack([np.ones(len(x)), x.to_numpy(dtype=float)])
    coef, *_ = np.linalg.lstsq(a, h.to_numpy(dtype=float), rcond=None)
    fit = a @ coef
    r2 = 1 - ((h - fit) ** 2).sum() / ((h - h.mean()) ** 2).sum()
    every = np.column_stack([np.ones(len(factors)), factors.to_numpy(dtype=float)]) @ coef
    return {
        "level": pd.Series(every, index=factors.index),
        "r2": float(r2),
        "coef": pd.Series(coef, index=["intercept", *factors.columns]),
        "n": len(h),
    }


def row_share_explained(gap, hospital, fit_by_ccn):
    """Share of the spread of every row's log payment ratio `gap` that a hospital-level fit
    explains, giving each row its hospital's fitted value."""
    left = gap - hospital.map(fit_by_ccn)
    return float(1 - left.var(ddof=0) / gap.var(ddof=0))


# ---------------------------------------------------------------- hospital levels


def distance_from_median(data):
    """Each row's log payment minus the median log payment for its type of stay."""
    logs = np.log(data["pay"])
    return logs - logs.groupby(data["drg"]).transform("median")


def typical_level(data):
    """Each row's hospital level for version (b): the median of the hospital's distances from the
    median on its OTHER types of stay, so a row can't set its own level. A hospital with only one
    row has no other rows, so its level is 0 (treated as a typical hospital)."""
    r = distance_from_median(data)
    out = pd.Series(0.0, index=data.index)
    for _, g in r.groupby(data["ccn"]):
        if len(g) > 1:
            out[g.index] = pc.leave_one_out_median(g.to_numpy())
    return out


def centred_levels(hospital, level_by_ccn):
    """Give each row its hospital's level, minus the middle level of the hospitals in the rows. A
    hospital with no level is given 0, the middle hospital's level (an assumption)."""
    present = level_by_ccn.reindex(hospital.unique()).dropna()
    return (hospital.map(level_by_ccn) - present.median()).fillna(0.0)


def row_levels(data, version, cms_level=None):
    """The hospital level removed from each row before judging extremes, for one version."""
    if version == "before":
        return pd.Series(0.0, index=data.index)
    if version == "cms":
        if cms_level is None:
            raise ValueError("Version cms needs the CMS-expected level for each hospital")
        return centred_levels(data["ccn"], cms_level)
    if version == "typical":
        return typical_level(data)
    raise ValueError("Expected version before, cms or typical")


# ---------------------------------------------------------------- extremes after


def robust_distance_after(data, level):
    """Like peer_check.robust_distance(), after subtracting `level` from every row's log
    payment: (adjusted log payment - its type of stay's median) / (1.4826 x MAD)."""
    return pc.robust_distance(data.assign(pay=data["pay"] * np.exp(-level)))


def extreme_side_after(data, level, k=pc.K):
    """Label each row "high", "low" or "none", using the robust distance after `level`."""
    return pc.extreme_side(data.assign(pay=data["pay"] * np.exp(-level)), k)


def scaled_spread(data, level):
    """The ruler for each type of stay: its scaled MAD (MAD x 1.4826) of log payments after
    `level` is removed."""
    x = np.log(data["pay"]) - level
    middle = x.groupby(data["drg"]).transform("median")
    return pc.MAD_SCALE * (x - middle).abs().groupby(data["drg"]).median()


# ---------------------------------------------------------------- the benchmark and rule B


def peer_level_without(data, extreme):
    """The discharge-weighted average of the OTHER hospitals' payments for the same type of stay,
    with extreme rows given no weight. Extreme rows still get a peer level of their own."""
    weight = data["n"].where(~extreme, 0)
    total = (data["pay"] * weight).groupby(data["drg"]).transform("sum")
    others = weight.groupby(data["drg"]).transform("sum") - weight
    return (total - data["pay"] * weight) / others


def compare_without(
    data, changed, version, k=pc.K, cms_level=None, min_n=11, min_hospitals=10, min_rows=10
):
    """Method (iv), the weighted average without extremes, with extremes judged by `version`.

    The same steps as peer_check.compare_peers(): the analysis pool, each row's peer level,
    payment ratio (pay_gap), typical payment ratio (pay_level) and adjusted ratio (pay_left), all
    as logs; hospitals with fewer than `min_rows` types of stay are dropped after the peer levels
    are worked out. Adds pay_z (robust distance after the level) and extreme."""
    if min_hospitals < 2 or min_rows < 2:
        raise ValueError("Expected minimums of at least two hospitals and two types of stay")
    d = pc.analysis_pool(data, changed, min_n, min_hospitals)
    level = row_levels(d, version, cms_level)
    d["pay_z"] = robust_distance_after(d, level)
    d["extreme"] = extreme_side_after(d, level, k)
    d["pay_peers"] = peer_level_without(d, d["extreme"] != "none")
    d["pay_gap"] = np.log(d["pay"] / d["pay_peers"])
    d = d[d.groupby("ccn")["drg"].transform("size") >= min_rows].reset_index(drop=True)
    d["pay_level"] = d.groupby("ccn")["pay_gap"].transform(pc.leave_one_out_median)
    d["pay_left"] = d["pay_gap"] - d["pay_level"]
    return d


def rule_b(median_run, without_run):
    """Rule option B: a row fires if the median (iii) and the without-extremes benchmark flag it
    the same way. Returns every row's side ("high", "low" or "normal"), indexed by (ccn, drg)."""
    labels = pd.DataFrame(
        {
            "median": pc.flags(median_run.set_index(["ccn", "drg"])["pay_left"]),
            pc.NO_EXTREMES: pc.flags(without_run.set_index(["ccn", "drg"])["pay_left"]),
        }
    )
    return pc.combine(labels, "no extremes and median")


def fired(sides):
    """Only the rows that fire."""
    return sides[sides != "normal"]


# ---------------------------------------------------------------- concentration


def _per_hospital(extreme, hospital):
    return extreme.groupby(hospital).sum().sort_values(ascending=False, kind="stable")


def concentration(extreme, hospital, top=0.1):
    """How concentrated a list of extreme rows is. `extreme` is True/False per row; `hospital`
    the row's hospital. Shares at the top use the hospitals with most extreme rows; "top 10%"
    is rounded up to whole hospitals."""
    per = _per_hospital(extreme, hospital)
    listed = per[per > 0]
    rows = int(per.sum())
    rate = extreme.groupby(hospital).mean()

    def top_share(counts):
        if rows == 0:
            return 0.0
        return float(counts.head(ceil(top * len(counts))).sum() / rows)

    return {
        "rows": rows,
        "hospitals": len(listed),
        "top share of listed": top_share(listed),
        "top share of all": top_share(per),
        "every row": int((rate == 1).sum()),
        "half or more": int((rate >= 0.5).sum()),
        "half of list held by": int((listed.cumsum() < rows / 2).sum() + 1) if rows else 0,
    }


def concentration_curve(extreme, hospital):
    """Hospitals ranked from most extreme rows to fewest: the cumulative share of hospitals
    (across) and of extreme rows (up), starting at (0, 0)."""
    per = _per_hospital(extreme, hospital)
    return pd.DataFrame(
        {
            "hospitals": np.arange(len(per) + 1) / len(per),
            "rows": np.concatenate([[0], per.cumsum().to_numpy() / per.sum()]),
        }
    )


def random_top_share(hospital, n_extreme, top=0.1, reps=20, seed=2024, which="top share of listed"):
    """A benchmark: a concentration() share (`which`) if `n_extreme` rows were picked at random
    from all rows, averaged over `reps` draws. Each hospital keeps its own number of rows, so the
    benchmark shows how bunched a list would be from the number of rows alone (rows are used as
    a control only)."""
    if n_extreme > len(hospital):
        raise ValueError("Asked for more extreme rows than there are rows")
    rng = np.random.default_rng(seed)
    shares = []
    for _ in range(reps):
        pick = np.zeros(len(hospital), dtype=bool)
        pick[rng.choice(len(hospital), n_extreme, replace=False)] = True
        c = concentration(pd.Series(pick, index=hospital.index), hospital, top)
        shares.append(c[which])
    return float(np.mean(shares))


# ---------------------------------------------------------------- overlap and moves


def overlap(lists):
    """For named sets of row keys, count the keys in every combination of lists (for example
    "P and Q", "P only"), largest combination first."""
    names = list(lists)
    every = pd.Index([]).append([lists[n] for n in names]).unique()
    member = pd.DataFrame({n: every.isin(lists[n]) for n in names}, index=every)

    def label(row):
        inside = [n for n in names if row[n]]
        return " and ".join(inside) if len(inside) > 1 else f"{inside[0]} only"

    return member.apply(label, axis=1).value_counts().sort_index()


def compare_lists(before, after):
    """Rows firing (side indexed by row key) in both lists on the same side, and in only one."""
    same = before.index.intersection(after.index)
    both = int((before[same] == after[same]).sum())
    return {"both": both, "only before": len(before) - both, "only after": len(after) - both}


def move_reasons(before_run, after_run, sides_before, sides_after):
    """For every row whose side changes between two runs (both indexed by (ccn, drg)): whether it
    starts or stops firing, its side, how much its peer level and its hospital's typical payment
    ratio changed (as ratios, after ÷ before), its adjusted ratio before and after, and which of
    the two changes was bigger on the log scale."""
    keys = sides_before.index[sides_before != sides_after.reindex(sides_before.index)]
    peer = np.log(after_run.loc[keys, "pay_peers"] / before_run.loc[keys, "pay_peers"])
    typical = after_run.loc[keys, "pay_level"] - before_run.loc[keys, "pay_level"]
    stops = sides_before[keys] != "normal"
    return pd.DataFrame(
        {
            "status": np.where(stops, "stops firing", "starts firing"),
            "side": np.where(stops, sides_before[keys], sides_after[keys]),
            "peer level change": np.exp(peer),
            "typical ratio change": np.exp(typical),
            "adjusted before": np.exp(before_run.loc[keys, "pay_left"]),
            "adjusted after": np.exp(after_run.loc[keys, "pay_left"]),
            "reason": np.where(
                peer.abs() >= typical.abs(), "peer level moved", "typical ratio moved"
            ),
        },
        index=keys,
    )


# ---------------------------------------------------------------- the data-quality log


def data_quality_entries(rows, national):
    """Rebuild three data-quality log entries for each row (columns ccn, pay, charge), given the
    national average payment for the row's type of stay: Q19 (5 times national or more), Q22
    (under half national) and Q17 (of the hospitals paid above charges on every one of their
    rows, the one with the most rows, as notebook 05 rebuilds it)."""
    above = (rows["pay"] > rows["charge"]).groupby(rows["ccn"]).agg(["all", "size"])
    q17 = above.loc[above["all"], "size"].idxmax()
    return pd.DataFrame(
        {
            "Q17": rows["ccn"] == q17,
            "Q19": rows["pay"] / national >= 5,
            "Q22": rows["pay"] / national < 0.5,
        }
    )


def caught(entry, side, expected):
    """How many of a log entry's rows are extreme on the expected side."""
    return int((entry & (side == expected)).sum())


# ---------------------------------------------------------------- examples


def one_type_of_stay(data, side, drg):
    """For one type of stay: hospitals, extreme rows, whether the highest-paid row is extreme and
    how many times the median it is paid (no dollars)."""
    g = data[data["drg"] == drg]
    top = g["pay"].idxmax()
    return {
        "hospitals": len(g),
        "extreme rows": int((side[g.index] != "none").sum()),
        "top is extreme": bool(side[top] != "none"),
        "top ÷ median": float(g.loc[top, "pay"] / g["pay"].median()),
    }


def rounded_ratio(log_value, places=1):
    """A log gap shown as a ratio, rounded so it can't be matched to an exact row."""
    return round(float(np.exp(log_value)), places)


# ---------------------------------------------------------------- hospital profiles


def hospital_profile(run):
    """One row per hospital in a compare_without() run: its middle payment ratio (log-scale
    median of its payment ratios), its number of rows and the share of them that are extreme."""
    g = run.groupby("ccn")
    return pd.DataFrame(
        {
            "middle ratio": np.exp(g["pay_gap"].median()),
            "rows": g.size(),
            "extreme share": (run["extreme"] != "none").groupby(run["ccn"]).mean(),
        }
    )


def share_at_high_paid(extreme, hospital, middle_ratio, threshold=1.5):
    """Share of extreme rows at hospitals whose middle payment ratio (one fixed value per
    hospital, so every version is measured the same way) is `threshold` or more."""
    if not extreme.any():
        return 0.0
    return float((hospital[extreme].map(middle_ratio) >= threshold).mean())


def peer_level_change(before_run, after_run):
    """For each type of stay, the middle (log-scale median) of after ÷ before peer levels.
    The two runs must have the same rows in the same order."""
    log_change = np.log(after_run["pay_peers"] / before_run["pay_peers"])
    return np.exp(log_change.groupby(before_run["drg"]).median())


def cut_off_multiple(spread, k=pc.K):
    """The ruler as a payment multiple: a row is extreme high if paid more than this many times
    its expected payment (k scaled MADs above the median, on the log scale)."""
    return np.exp(k * spread)


def ratio_to_median_after(data, level):
    """Each row's payment ÷ the median hospital's for its type of stay, after `level` is removed
    from every row (as a ratio, not a log)."""
    return np.exp(distance_from_median(data.assign(pay=data["pay"] * np.exp(-level))))


# ---------------------------------------------------------------- two payment columns

PAYMENTS = {"pay": "Total payment", "medicare": "Medicare payment"}


def use_payment(rows, column):
    """The rows with the chosen payment column (total "pay" or "medicare") in column pay, so the
    same methods run on either."""
    if column not in PAYMENTS:
        raise ValueError("Expected pay or medicare")
    return rows[["ccn", "state", "drg", "n"]].assign(pay=rows[column])


def non_medicare_share(rows):
    """The share of the average total payment that Medicare doesn't pay (the patient's deductible
    and coinsurance, and any other payer)."""
    return 1 - rows["medicare"] / rows["pay"]


# ---------------------------------------------------------------- privacy-safe wording


def about(n, step=10):
    """A count rounded to the nearest `step`, in words, so it can't pin down one type of stay."""
    if n < step:
        return f"fewer than {step}"
    return f"about {round(n / step) * step:,}"


def change_in_words(ratio):
    """A ratio (after ÷ before) as a change in words, to the nearest 5%; under 2.5% is
    "unchanged"."""
    pct = round(abs(ratio - 1) * 20) * 5
    if pct == 0:
        return "unchanged"
    return f"about {pct}% {'higher' if ratio > 1 else 'lower'}"
