"""Re-run the peer comparison with three different peer levels, and with other minimums.

"Peer level" is what a hospital's average payment for a type of stay is compared with. It always
leaves out the hospital itself. Three ways to work it out:

- "weighted": the average of the other hospitals, where hospitals with more discharges count for
  more (the method of the first rough result);
- "mean": the plain average of the other hospitals, each counted once;
- "median": the middle of the other hospitals' average payments;
- "no extremes" (method iv): the weighted average of the other hospitals, leaving out rows that
  are extreme for their type of stay. Extremes are taken out of the benchmark, not out of the
  data: every row is still compared and scored.

Every gap is a natural log: 0 means the same as the peer level, log(1.5) means 50% higher.
Nothing here shows whether a payment is right or wrong.
"""

from math import log

import numpy as np
import pandas as pd

METHODS = ("weighted", "mean", "median")
NO_EXTREMES = "no extremes"  # method (iv)
ALL_METHODS = (*METHODS, NO_EXTREMES)
K = 3  # a row is extreme if it's more than K scaled MADs from its type of stay's median
MAD_SCALE = 1.4826  # makes the MAD match the standard deviation for bell-shaped data
HIGH = log(1.5)  # flag at 1.5 or more (high), or two-thirds or less (low)
BANDS = ("11–20", "21–30", "31–50", "51+")


def leave_one_out_median(values):
    """For each value, return the median of all the OTHER values, in the original order."""
    v = np.asarray(values, dtype=float)
    k = len(v)
    if k < 2:
        raise ValueError("Expected at least two values")
    order = np.argsort(v, kind="stable")
    s = v[order]
    i = np.arange(k)  # position of the left-out value in sorted order
    left = k - 1  # values remaining

    def remaining(j):
        # The j-th remaining value skips the left-out one.
        return s[np.where(j < i, j, j + 1)]

    if left % 2:
        middle = remaining(np.full(k, left // 2))
    else:
        middle = (remaining(np.full(k, left // 2 - 1)) + remaining(np.full(k, left // 2))) / 2
    out = np.empty(k)
    out[order] = middle
    return out


def robust_distance(data):
    """For each row, how far its log payment is from the median log payment for its type of stay,
    in scaled MADs: (log payment - median) / (MAD x 1.4826). The MAD [median absolute deviation]
    is the middle of the rows' distances from the median. NaN where a type of stay's MAD is 0."""
    logs = np.log(data["pay"])
    middle = logs.groupby(data["drg"]).transform("median")
    mad = (logs - middle).abs().groupby(data["drg"]).transform("median")
    return (logs - middle) / (MAD_SCALE * mad.where(mad > 0))


def extreme_side(data, k=K):
    """Label each row "high" or "low" if it's more than k scaled MADs from its type of stay's
    median log payment, otherwise "none". A type of stay with a MAD of 0 has no extremes."""
    if k < 1:
        raise ValueError("Expected k of at least 1")
    z = robust_distance(data)
    return pd.Series(np.select([z > k, z < -k], ["high", "low"], "none"), index=data.index)


def peer_level(data, method, k=K):
    """Return each row's peer level: the other hospitals' payment for the same type of stay.

    `data` has one row per hospital and type of stay, with columns drg, n (discharges) and pay.
    `k` is used only by "no extremes", to decide which rows are extreme.
    """
    if method not in ALL_METHODS:
        raise ValueError("Expected weighted, mean or median, or no extremes")
    groups = data.groupby("drg")
    if (groups["pay"].transform("size") < 2).any():
        raise ValueError("Expected at least one other hospital for every type of stay")
    if method in ("weighted", NO_EXTREMES):
        # Extreme rows get no weight, so they count for nothing in anyone's peer level. With k
        # of at least 1, at least half of each type of stay isn't extreme, so no row is left
        # without a peer.
        weight = data["n"]
        if method == NO_EXTREMES:
            weight = weight.where(extreme_side(data, k) == "none", 0)
        total = (data["pay"] * weight).groupby(data["drg"]).transform("sum")
        others = weight.groupby(data["drg"]).transform("sum") - weight
        return (total - data["pay"] * weight) / others
    if method == "mean":
        return (groups["pay"].transform("sum") - data["pay"]) / (
            groups["pay"].transform("size") - 1
        )
    return groups["pay"].transform(leave_one_out_median)


def analysis_pool(data, changed, min_n=11, min_hospitals=10):
    """Every row that can be a peer: Maryland and the `changed` codes left out, at least `min_n`
    discharges, and types of stay with at least `min_hospitals` hospitals."""
    keep = (data["state"] != "MD") & ~data["drg"].isin(list(changed)) & (data["n"] >= min_n)
    d = data[keep]
    return d[d.groupby("drg")["ccn"].transform("size") >= min_hospitals].copy()


def example_type_of_stay(pool):
    """The worked example's type of stay, picked by a fixed rule: the one whose discharge-weighted
    average payment sits furthest above its median, in `pool` (from analysis_pool). Notebooks
    use the code it returns but never show it, so no single hospital's row can be looked up."""
    weighted = (pool["pay"] * pool["n"]).groupby(pool["drg"]).sum() / pool.groupby("drg")["n"].sum()
    return (weighted / pool.groupby("drg")["pay"].median()).idxmax()


def compare_peers(data, changed, method="weighted", min_n=11, min_hospitals=10, min_rows=10, k=K):
    """Compare each row with its peer level, then allow for the hospital's typical payment ratio.

    The same steps as the first rough result's comparison, for total payment only, with a choice
    of peer level. Maryland and the `changed` codes are left out. Rows need at least `min_n`
    discharges; types of stay need at least `min_hospitals` hospitals. Hospitals with fewer than
    `min_rows` types of stay are left out AFTER the peer levels are worked out, so they still count
    as peers. Adds pay_peers, pay_gap (log payment ratio), pay_level (log typical payment ratio,
    from the hospital's OTHER types of stay) and pay_left (log adjusted ratio). With method
    "no extremes", also adds pay_z (robust distance, from the whole pool of peers) and extreme
    ("high", "low" or "none", using `k`).
    """
    if min_hospitals < 2 or min_rows < 2:
        raise ValueError("Expected minimums of at least two hospitals and two types of stay")
    d = analysis_pool(data, changed, min_n, min_hospitals)
    if method == NO_EXTREMES:
        d["pay_z"] = robust_distance(d)
        d["extreme"] = extreme_side(d, k)
    d["pay_peers"] = peer_level(d, method, k)
    d["pay_gap"] = np.log(d["pay"] / d["pay_peers"])
    d = d[d.groupby("ccn")["drg"].transform("size") >= min_rows].reset_index(drop=True)
    d["pay_level"] = d.groupby("ccn")["pay_gap"].transform(leave_one_out_median)
    d["pay_left"] = d["pay_gap"] - d["pay_level"]
    return d


def flags(left):
    """Label each log adjusted ratio high (1.5 or more), low (two-thirds or less) or normal."""
    return pd.Series(
        np.select([left >= HIGH, left <= -HIGH], ["high", "low"], "normal"), index=left.index
    )


def between_share(log_ratio, hospital):
    """Share of the spread (variance) of log payment ratios that is between hospitals."""
    return log_ratio.groupby(hospital).transform("mean").var(ddof=0) / log_ratio.var(ddof=0)


def summary(d):
    """Headline numbers for one run of compare_peers()."""
    f = flags(d["pay_left"])
    middle = np.exp(d.groupby("ccn")["pay_gap"].median())
    return {
        "rows": len(d),
        "hospitals": d["ccn"].nunique(),
        "middle ratio": float(middle.median()),
        "average ratio": float(np.exp(d["pay_gap"].mean())),
        "between hospitals": float(between_share(d["pay_gap"], d["ccn"])),
        "high": int((f == "high").sum()),
        "low": int((f == "low").sum()),
        "high hospitals": d.loc[f == "high", "ccn"].nunique(),
        "low hospitals": d.loc[f == "low", "ccn"].nunique(),
    }


def discharge_band(n):
    """Put each row's discharges in a band: 11–20, 21–30, 31–50 or 51+."""
    return pd.cut(n, [10, 20, 30, 50, np.inf], labels=list(BANDS))


def still_flagged(base, other):
    """For each side, count baseline flags, how many rows are still in `other`, and how many of
    those are still flagged the same way there. Rows are matched on hospital (ccn) and drg."""
    b = base.set_index(["ccn", "drg"])["pay_left"]
    o = other.set_index(["ccn", "drg"])["pay_left"]
    fb, fo = flags(b), flags(o)
    out = {}
    for side in ("high", "low"):
        keys = fb.index[fb == side]
        found = keys[keys.isin(fo.index)]
        out[side] = {
            "baseline": len(keys),
            "still in": len(found),
            "still flagged": int((fo.loc[found] == side).sum()),
        }
    return pd.DataFrame(out).T


def times_flagged(lefts):
    """Given {method: log adjusted ratios indexed by (ccn, drg)}, count for every row how many
    methods flag it high, and how many flag it low. A row missing from a method counts as not
    flagged by it."""
    all_keys = None
    for left in lefts.values():
        all_keys = left.index if all_keys is None else all_keys.union(left.index)
    labels = pd.DataFrame({m: flags(left).reindex(all_keys) for m, left in lefts.items()})
    return pd.DataFrame(
        {"high": (labels == "high").sum(axis=1), "low": (labels == "low").sum(axis=1)}
    )


# The DRAFT rule. Nothing here shows whether a payment is right or wrong.

RULES = ("all three", "median and one other", "median only")
NEW_RULES = ("no extremes only", "no extremes and median")
ALL_RULES = RULES + NEW_RULES
RULE_METHODS = {rule: METHODS for rule in RULES} | {
    rule: ("median", NO_EXTREMES) for rule in NEW_RULES
}
FIRST, SECOND = "first: 21+ stays", "second: 11–20 stays"


def combine(labels, rule):
    """Combine each row's flags under the three methods (columns weighted, mean and median) into
    one side: "high", "low" or "normal".

    - "all three": all three methods flag the row the same way;
    - "median and one other": the median flags it, and at least one other method agrees;
    - "median only": the median flags it, whatever the others say;
    - "no extremes only": method (iv) flags it (needs a column "no extremes");
    - "no extremes and median": method (iv) and the median both flag it the same way.
    """
    if rule not in ALL_RULES:
        raise ValueError(
            "Expected all three, median and one other or median only, "
            "or no extremes only or no extremes and median"
        )
    out = pd.Series("normal", index=labels.index)
    for side in ("high", "low"):
        median = labels["median"] == side
        if rule in NEW_RULES:
            iv = labels[NO_EXTREMES] == side
            fires = iv if rule == "no extremes only" else iv & median
        else:
            agree = (labels[list(METHODS)] == side).sum(axis=1)
            fires = {
                "all three": agree == 3,
                "median and one other": median & (agree >= 2),
                "median only": median,
            }[rule]
        out[fires] = side
    return out


def method_labels(data, changed, methods=ALL_METHODS, k=K, **minimums):
    """Flag every analysed row under each of `methods`: one column per method, indexed by
    (ccn, drg). `minimums` go to compare_peers()."""
    return pd.DataFrame(
        {
            m: flags(
                compare_peers(data, changed, m, k=k, **minimums).set_index(["ccn", "drg"])[
                    "pay_left"
                ]
            )
            for m in methods
        }
    )


def signal_sides(data, changed, rule, k=K, **minimums):
    """Run the methods `rule` needs and return every analysed row's side under it, indexed by
    (ccn, drg). `minimums` go to compare_peers()."""
    return combine(method_labels(data, changed, RULE_METHODS[rule], k, **minimums), rule)


def split_lists(discharges):
    """First list: rows with 21 or more stays; second list: 11 to 20. A judgement call."""
    return pd.Series(np.where(discharges >= 21, FIRST, SECOND), index=discharges.index)


def draft_signal(data, changed, rule, k=K, **minimums):
    """DRAFT: the rows that fire under `rule`, with their side, discharges and list."""
    sides = signal_sides(data, changed, rule, k, **minimums)
    fired = sides[sides != "normal"]
    n = data.set_index(["ccn", "drg"])["n"].loc[fired.index]
    return pd.DataFrame({"side": fired, "discharges": n, "list": split_lists(n)})


def holds_across(fired, reruns):
    """For each fired row (a side indexed by (ccn, drg)), count the re-runs that still contain it
    ("tested") and those in which it no longer fires the same way ("failed"). A row a re-run drops
    isn't tested by it, so it can't fail it."""
    tested = pd.Series(0, index=fired.index)
    failed = pd.Series(0, index=fired.index)
    for other in reruns:
        present = fired.index.isin(other.index)
        tested += present
        failed += present & (other.reindex(fired.index) != fired).to_numpy()
    return pd.DataFrame({"tested": tested, "failed": failed, "holds": failed == 0})
