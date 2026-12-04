"""The share of the spread in payment ratios that lies between hospitals, and its checks.

`x` is one number per row (one hospital and one type of stay): the natural log of the row's
payment ratio. `group` says which hospital each row belongs to. Every function here measures the
spread (variance) of x the same way: the average squared distance from the mean, with each row
counting once unless weights are given. Used by notebook 03.

Names the same calculation goes by elsewhere: the between-group share is the eta-squared of a
one-way ANOVA [analysis of variance], and the R-squared of a least-squares regression of x on one
indicator (0 or 1) per hospital. The ICC [intraclass correlation coefficient] is a different
quantity: it comes from a random-effects model and corrects for the noise in each hospital's mean.
Three bootstrap intervals are given: over hospitals (optionally over clusters of hospitals, such as
states), over hospitals and types of stay together, and over hospitals with the leave-one-out
benchmarks rebuilt in every resample. Nothing here says whether any payment is right or wrong.
"""

import numpy as np
import pandas as pd


def _check(x, group):
    if len(x) != len(group):
        raise ValueError("x and group must be the same length")
    if len(x) == 0:
        raise ValueError("Expected at least one row")


def decompose(x, group, weight=None):
    """Split the spread of x into a between-hospital part and a within-hospital part.

    total = mean((x - m)^2); between = mean((h - m)^2), where h is the row's hospital mean of x;
    within = mean((x - h)^2). The identity total = between + within is exact. With `weight`, every
    mean (m, each h, and the three averages) is weighted, so a row with weight 3 counts as three
    copies of itself. Returns mean, total, between, within, share (= between / total), rows and
    hospitals."""
    _check(x, group)
    x = pd.Series(np.asarray(x, dtype=float))
    group = pd.Series(np.asarray(group))
    w = pd.Series(np.ones(len(x)) if weight is None else np.asarray(weight, dtype=float))
    if (w <= 0).any():
        raise ValueError("Weights must be positive")
    m = float(np.average(x, weights=w))
    h = (x * w).groupby(group).transform("sum") / w.groupby(group).transform("sum")
    total = float(np.average((x - m) ** 2, weights=w))
    if total == 0:
        raise ValueError("x has no spread, so a share can't be formed")
    between = float(np.average((h - m) ** 2, weights=w))
    within = float(np.average((x - h) ** 2, weights=w))
    return {
        "mean": m,
        "total": total,
        "between": between,
        "within": within,
        "share": between / total,
        "rows": len(x),
        "hospitals": int(group.nunique()),
    }


def dummy_r2(x, group):
    """R-squared of a least-squares regression of x on one indicator per hospital (no separate
    intercept: the indicators add up to one). Dense, so only for small examples."""
    _check(x, group)
    a = pd.get_dummies(pd.Series(np.asarray(group))).to_numpy(dtype=float)
    y = np.asarray(x, dtype=float)
    fit = a @ np.linalg.lstsq(a, y, rcond=None)[0]
    return float(1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def anova(x, group):
    """One-way ANOVA of x by hospital, with the usual corrections for unequal groups.

    - eta2: SSB / SST, the plain share (the same as decompose()'s share).
    - expected_eta2_if_no_hospital_effect: (k - 1) / (N - 1), what eta2 averages if hospitals
      did not differ at all and every row were independent noise.
    - epsilon2: (SSB - (k - 1) MSW) / SST, eta2 with that expected noise taken off.
    - icc: ICC(1), the one-way random-effects ICC estimated from the ANOVA mean squares,
      sigma2_b / (sigma2_b + MSW), with sigma2_b = (MSB - MSW) / n0 and
      n0 = (N - sum(n_i^2) / N) / (k - 1), the usual size for unequal hospitals. MSB weights each
      hospital by its number of rows, exactly as eta2 does, which is why icc and epsilon2 agree.
    - noise_share_of_between: (k - 1) MSW / SSB, the part of the between-hospital sum of squares
      that noise in the hospital means would produce on its own.
    - f: MSB / MSW.
    """
    _check(x, group)
    x = pd.Series(np.asarray(x, dtype=float))
    group = pd.Series(np.asarray(group))
    big_n, k = len(x), int(group.nunique())
    if k < 2:
        raise ValueError("Expected at least two hospitals")
    if big_n <= k:
        raise ValueError("Expected more rows than hospitals")
    sizes = group.value_counts().to_numpy(dtype=float)
    h = x.groupby(group).transform("mean")
    sst = float(((x - x.mean()) ** 2).sum())
    ssb = float(((h - x.mean()) ** 2).sum())
    ssw = float(((x - h) ** 2).sum())
    msb, msw = ssb / (k - 1), ssw / (big_n - k)
    n0 = (big_n - (sizes**2).sum() / big_n) / (k - 1)
    sigma2_b = (msb - msw) / n0
    return {
        "rows": big_n,
        "hospitals": k,
        "ss_total": sst,
        "ss_between": ssb,
        "ss_within": ssw,
        "ms_between": msb,
        "ms_within": msw,
        "f": msb / msw,
        "eta2": ssb / sst,
        "expected_eta2_if_no_hospital_effect": (k - 1) / (big_n - 1),
        "epsilon2": (ssb - (k - 1) * msw) / sst,
        "n0": float(n0),
        "sigma2_between": float(sigma2_b),
        "icc": float(sigma2_b / (sigma2_b + msw)),
        "noise_share_of_between": (k - 1) * msw / ssb,
    }


def hospital_noise(x, group):
    """For each hospital: its rows, its mean of x, the standard error of that mean
    (sqrt(MSW / rows), using the pooled within-hospital spread) and its reliability,
    sigma2_b / (sigma2_b + MSW / rows): of the spread among hospital means based on that many
    rows, the share that is true difference rather than noise. A property of the set of such
    means, not of one hospital's mean. own_variance is the hospital's own within variance
    (ddof=1) and own_reliability the same reliability with it in place of the pooled MSW."""
    a = anova(x, group)
    x = pd.Series(np.asarray(x, dtype=float))
    group = pd.Series(np.asarray(group))
    t = x.groupby(group).agg(rows="size", mean="mean", own_variance="var")
    noise = a["ms_within"] / t["rows"]
    t["standard_error"] = np.sqrt(noise)
    t["reliability"] = a["sigma2_between"] / (a["sigma2_between"] + noise)
    t["own_reliability"] = a["sigma2_between"] / (
        a["sigma2_between"] + t["own_variance"] / t["rows"]
    )
    return t


def median_share(x, group):
    """1 - sum((x - hospital median)^2) / sum((x - m)^2): how much of the spread is accounted for
    if each row is predicted by its hospital's median instead of its mean. Less swayed by a few
    extreme rows; never higher than the mean version, because the mean minimises squared
    distance."""
    _check(x, group)
    x = pd.Series(np.asarray(x, dtype=float))
    med = x.groupby(pd.Series(np.asarray(group))).transform("median")
    return float(1 - ((x - med) ** 2).sum() / ((x - x.mean()) ** 2).sum())


def _codes(values):
    codes, uniques = pd.factorize(pd.Series(np.asarray(values)))
    return codes, len(uniques)


def two_way(x, hospital, stay, tol=1e-12, max_iter=5000):
    """Least-squares fit of x on hospital plus type of stay (additive, no interaction), by
    alternating group means. Returns the share of the spread explained by hospital alone, type
    of stay alone, both together, hospital added after type of stay (the increase in R-squared, in
    points of all the spread), type of stay added after hospital, and effect_correlation: the
    correlation over rows of the fitted hospital and type-of-stay effects. A negative correlation
    means the two hide each other, so hospital adds more after type of stay than on its own.
    Raises RuntimeError if the fit hasn't settled after `max_iter` rounds."""
    _check(x, hospital)
    _check(x, stay)
    y = np.asarray(x, dtype=float)
    hc, nh = _codes(hospital)
    sc, ns = _codes(stay)
    size_h = np.bincount(hc, minlength=nh)
    size_s = np.bincount(sc, minlength=ns)
    sst = ((y - y.mean()) ** 2).sum()

    def r2(fit):
        return float(1 - ((y - fit) ** 2).sum() / sst)

    a = np.bincount(hc, y, nh) / size_h
    b = np.zeros(ns)
    fit = a[hc]
    for _ in range(max_iter):
        b = np.bincount(sc, y - a[hc], ns) / size_s
        a = np.bincount(hc, y - b[sc], nh) / size_h
        new = a[hc] + b[sc]
        settled = np.abs(new - fit).max() < tol
        fit = new
        if settled:
            break
    else:
        raise RuntimeError("The two-way fit did not settle; raise max_iter")
    hospital_alone = r2((np.bincount(hc, y, nh) / size_h)[hc])
    stay_alone = r2((np.bincount(sc, y, ns) / size_s)[sc])
    both = r2(fit)
    return {
        "hospital": hospital_alone,
        "stay": stay_alone,
        "both": both,
        "hospital_after_stay": both - stay_alone,
        "stay_after_hospital": both - hospital_alone,
        "effect_correlation": float(np.corrcoef(a[hc], b[sc])[0, 1]),
    }


def _hospital_sums(x, group):
    """Per hospital: rows, sum of x and sum of x squared (the inputs to a resampled share)."""
    y = np.asarray(x, dtype=float)
    codes, k = _codes(group)
    return {
        "n": np.bincount(codes, minlength=k).astype(float),
        "s": np.bincount(codes, y, k),
        "q": np.bincount(codes, y * y, k),
    }


def _share_from_sums(sums, picked):
    """The between-hospital share for a set of hospitals (indices may repeat)."""
    n, s, q = sums["n"][picked], sums["s"][picked], sums["q"][picked]
    big_n = n.sum()
    sst = q.sum() - s.sum() ** 2 / big_n
    ssw = (q - s**2 / n).sum()
    return float(1 - ssw / sst)


def _quantiles(shares, level):
    tail = (1 - level) / 2
    return float(np.quantile(shares, tail)), float(np.quantile(shares, 1 - tail))


def _check_reps(reps):
    if reps < 2:
        raise ValueError("Expected at least two reps")


def share_interval(x, group, reps=1000, seed=2024, level=0.95, cluster=None):
    """A bootstrap interval for the share: resample whole hospitals with replacement `reps`
    times and take the middle `level` of the resampled shares. With `cluster` (one label per row,
    for example the state), whole clusters of hospitals are resampled instead, which allows for
    hospitals in one cluster being alike. Each hospital must sit in one cluster."""
    _check_reps(reps)
    sums = _hospital_sums(x, group)
    k = len(sums["n"])
    rng = np.random.default_rng(seed)
    if cluster is None:
        shares = [_share_from_sums(sums, rng.integers(0, k, k)) for _ in range(reps)]
        return _quantiles(shares, level)
    codes, _ = _codes(group)
    per_hospital = pd.Series(np.asarray(cluster)).groupby(codes).agg(["nunique", "first"])
    if (per_hospital["nunique"] > 1).any():
        raise ValueError("Each hospital must sit in one cluster")
    cc, c = _codes(per_hospital["first"])
    members = [np.flatnonzero(cc == j) for j in range(c)]
    shares = [
        _share_from_sums(sums, np.concatenate([members[j] for j in rng.integers(0, c, c)]))
        for _ in range(reps)
    ]
    return _quantiles(shares, level)


def _weighted_share(y, codes, k, w):
    """Between-hospital share with row weights (a weight of 2 counts the row twice); rows with
    weight 0 are left out."""
    keep = w > 0
    y, codes, w = y[keep], codes[keep], w[keep]
    m = np.sum(w * y) / w.sum()
    hm = np.bincount(codes, w * y, k) / np.maximum(np.bincount(codes, w, k), 1e-300)
    total = np.sum(w * (y - m) ** 2)
    return float(1 - np.sum(w * (y - hm[codes]) ** 2) / total)


def crossed_interval(x, hospital, stay, reps=500, seed=2024, level=0.95):
    """A bootstrap interval that resamples hospitals and types of stay at the same time (each
    with replacement); a row's weight is how often its hospital was drawn times how often its
    type of stay was drawn. Allows for types of stay that move together across hospitals."""
    _check_reps(reps)
    _check(x, hospital)
    _check(x, stay)
    y = np.asarray(x, dtype=float)
    hc, nh = _codes(hospital)
    sc, ns = _codes(stay)
    rng = np.random.default_rng(seed)
    shares = []
    for _ in range(reps):
        ch = np.bincount(rng.integers(0, nh, nh), minlength=nh)
        cs = np.bincount(rng.integers(0, ns, ns), minlength=ns)
        shares.append(_weighted_share(y, hc, nh, (ch[hc] * cs[sc]).astype(float)))
    return _quantiles(shares, level)


def _pool_arrays(pool):
    """The arrays a rebuilt-benchmark resample needs, from rows with columns ccn, drg, n, pay
    (every row that can be a peer, as from peer_check.analysis_pool)."""
    hc, nh = _codes(pool["ccn"])
    dc, nd = _codes(pool["drg"])
    return {
        "hc": hc,
        "dc": dc,
        "hospitals": nh,
        "stays": nd,
        "n": pool["n"].to_numpy(dtype=float),
        "pay": pool["pay"].to_numpy(dtype=float),
        "rows_per_hospital": np.bincount(hc, minlength=nh),
    }


def _rebuilt_x(arrays, counts):
    """log(payment ratio) for every pool row when hospital j is drawn counts[j] times: the
    benchmark is the discharge-weighted average payment of the drawn copies of all other
    hospitals (every copy of the hospital itself is left out). NaN where there is no benchmark."""
    hc, dc, nd = arrays["hc"], arrays["dc"], arrays["stays"]
    cw = counts[hc] * arrays["n"]
    pay = arrays["pay"]
    total = np.bincount(dc, cw * pay, nd)
    weight = np.bincount(dc, cw, nd)
    others = weight[dc] - cw
    with np.errstate(divide="ignore", invalid="ignore"):
        bench = (total[dc] - cw * pay) / others
        return np.where(others > 0, np.log(pay / bench), np.nan)


def _rebuilt_share(arrays, counts, min_rows=10):
    """The share for one draw of hospitals, with the benchmarks rebuilt from that draw. Only
    drawn hospitals with at least `min_rows` types of stay have rows of their own in the share."""
    x = _rebuilt_x(arrays, counts)
    hc = arrays["hc"]
    w = counts[hc].astype(float)
    w[np.isnan(x) | (arrays["rows_per_hospital"][hc] < min_rows)] = 0.0
    return _weighted_share(np.nan_to_num(x), hc, arrays["hospitals"], w)


def rebuilt_interval(pool, reps=500, seed=2024, level=0.95, min_rows=10):
    """A bootstrap interval over hospitals that rebuilds the leave-one-out benchmarks inside
    every resample, so it allows for rows of different hospitals sharing benchmark terms. `pool`
    has columns ccn, drg, n and pay: every row that can be a peer."""
    _check_reps(reps)
    arrays = _pool_arrays(pool)
    k = arrays["hospitals"]
    rng = np.random.default_rng(seed)
    shares = [
        _rebuilt_share(arrays, np.bincount(rng.integers(0, k, k), minlength=k), min_rows)
        for _ in range(reps)
    ]
    return _quantiles(shares, level)
