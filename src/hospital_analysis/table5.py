"""DRGs with special payment rules, from CMS's FY 2024 IPPS final rule Table 5 (notebook 14).

Table 5 lists every MS-DRG [Medicare Severity Diagnosis Related Group] with two flags: post-acute
care transfer DRGs (a stay transferred early to post-acute care is paid a per-diem amount instead
of the full DRG payment) and special-pay DRGs (a subset whose transfer payment is front-loaded).
The helpers read those flags and compare how often rule B flags fire inside and outside a group,
with Fisher's exact test.
"""

from io import StringIO
from math import exp, inf, lgamma, log
from pathlib import Path

import pandas as pd

POST_ACUTE_COLUMN = "FY 2024 Final Post-Acute DRG"
SPECIAL_PAY_COLUMN = "FY 2024 Final Special Pay DRG"
SPECIAL = "special pay (and post-acute transfer)"
POST_ACUTE = "post-acute transfer only"
OTHER = "other DRGs"


def read_table5(path):
    """Table 5 by three-digit DRG code: post_acute and special_pay as booleans, and the title.

    The file is tab-separated, Latin-1, with a two-line quoted title before the header."""
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    start = next(i for i, line in enumerate(lines) if line.startswith("MS-DRG"))
    raw = pd.read_csv(StringIO("\n".join(lines[start:])), sep="\t", dtype=str)
    raw.columns = raw.columns.str.strip()
    out = pd.DataFrame(index=raw["MS-DRG"].str.strip().str.zfill(3).rename("drg"))
    for name, col in (("post_acute", POST_ACUTE_COLUMN), ("special_pay", SPECIAL_PAY_COLUMN)):
        v = raw[col].str.strip()
        if not v.isin(["Yes", "No"]).all():
            raise ValueError(f"{col}: every value must be Yes or No")
        out[name] = (v == "Yes").to_numpy()
    out["title"] = raw["MS-DRG Title"].str.strip().to_numpy()
    return out


def group(drg, table):
    """The payment-rule group of each DRG code; a code missing from Table 5 counts as other."""
    t = table.reindex(drg.to_numpy())
    special = t["special_pay"].fillna(False).astype(bool).to_numpy()
    post = t["post_acute"].fillna(False).astype(bool).to_numpy()
    labels = [
        SPECIAL if s else POST_ACUTE if p else OTHER for s, p in zip(special, post, strict=True)
    ]
    return pd.Series(labels, index=drg.index)


def _log_hypergeom(k, row1, row2, col1):
    """Log probability of k in the top-left cell, given the margins."""

    def log_comb(n, r):
        return lgamma(n + 1) - lgamma(r + 1) - lgamma(n - r + 1)

    return log_comb(row1, k) + log_comb(row2, col1 - k) - log_comb(row1 + row2, col1)


def fisher_exact(a, b, c, d):
    """Two-sided p-value of Fisher's exact test for the table [[a, b], [c, d]]: the sum of the
    probabilities of every table with the same margins that is no more likely than this one."""
    row1, row2, col1 = a + b, c + d, a + c
    lo, hi = max(0, col1 - row2), min(row1, col1)
    observed = _log_hypergeom(a, row1, row2, col1)
    logs = [_log_hypergeom(k, row1, row2, col1) for k in range(lo, hi + 1)]
    p = sum(exp(x) for x in logs if x <= observed + 1e-7)
    return min(1.0, p)


def odds_ratio(a, b, c, d):
    """Sample odds ratio (a × d) / (b × c); infinite when b × c is 0."""
    return inf if b * c == 0 else a * d / (b * c)


def rate_comparison(flagged, inside):
    """Flags per 1,000 rows inside and outside a group, the rate ratio and Fisher's p-value."""
    flagged, inside = flagged.astype(bool), inside.astype(bool)
    a, n_in = int((flagged & inside).sum()), int(inside.sum())
    c, n_out = int((flagged & ~inside).sum()), int((~inside).sum())
    r_in, r_out = 1000 * a / n_in, 1000 * c / n_out
    return {
        "rows in": n_in,
        "flags in": a,
        "per 1,000 in": r_in,
        "rows out": n_out,
        "flags out": c,
        "per 1,000 out": r_out,
        "rate ratio": r_in / r_out if r_out else inf,
        "odds ratio": odds_ratio(a, n_in - a, c, n_out - c),
        "log odds ratio": log(odds_ratio(a, n_in - a, c, n_out - c)) if a and c else None,
        "Fisher p": fisher_exact(a, n_in - a, c, n_out - c),
    }
