"""The payment signal as decided on 3 December 2026, in one reproducible function.

Rule B ("no extremes and median"): a row (one hospital, one type of stay) fires HIGH if its
adjusted ratio is 1.5 or more against BOTH benchmarks, and LOW if it is two-thirds or less against
both:

- (iii) the median of the OTHER hospitals' payments for the same type of stay;
- (iv) the discharge-weighted average of the other hospitals, with extreme rows given no weight.

A row is extreme if, after dividing its payment by its hospital's CMS [Centers for Medicare &
Medicaid Services]-expected level, it is more than k scaled MADs [median absolute deviations] from
its type of stay's median (version (a), notebook 08). The CMS-expected level is a least-squares fit
of each hospital's mean log payment ratio (against the weighted average of the other hospitals) on
seven FY [federal fiscal year] 2025 Impact File terms: wage index, IME [Indirect Medical
Education], DSH [Disproportionate Share Hospital] and cost of living, plus the three rural payment
rules from cms_factors (added on 3 December 2026).

Since 3 December 2026 the level has an eighth term, uncompensated care (UCP), in additive form: pass
rows that are already NET of UCP (cms_factors.net_of_ucp(), applied once where the rows are loaded).
This function never takes UCP off itself, so it can't be taken off twice.

The same function runs on total payment ("pay") and on Medicare payment ("medicare"): two separate
signals. A signal is a reason for an expert to look, not a finding that any payment is wrong.
"""

import numpy as np
import pandas as pd

from hospital_analysis import extremes_after as ea
from hospital_analysis import peer_check as pc

RULE = "no extremes and median"  # rule B, decided 3 December 2026
VERSION = "cms"  # extremes judged after the CMS-expected level: version (a), decided 3 Dec 2026


def cms_expected_level(data, changed, factors):
    """Each hospital's CMS-expected level (log scale), fitted on the policy factors. `data` has
    the chosen payment in column pay. The fit always uses the default minimums, so that minimum
    re-runs hold the level fixed (it is a hospital-level input, like the factors themselves)."""
    weighted = pc.compare_peers(data, changed, "weighted")
    h = weighted.groupby("ccn")["pay_gap"].mean()
    return ea.fit_expected_level(h, factors)["level"]


def run_signal(rows, changed, factors, payment="pay", k=pc.K, level=None, **minimums):
    """Run rule B (version (a)) on `rows` and return only the rows that fire.

    `rows` has columns ccn, state, drg, n (discharges), pay (total payment) and medicare
    (Medicare payment). `changed` lists type-of-stay codes to leave out; `factors` is the output
    of extremes_after.read_policy_factors(). `minimums` (min_n, min_hospitals, min_rows) go to
    both comparisons, but NOT to the CMS-expected level, which is fitted once with the default
    minimums (as on the rough page's re-runs). Pass `level` (log scale, by ccn) to hold a level
    fitted elsewhere, for example on the full data when rows are removed. Hospitals with no
    level get the middle level. Returns one row per (ccn, drg) that fires, with its side,
    discharges, list and both adjusted ratios (as plain ratios, not logs)."""
    data = ea.use_payment(rows, payment)
    if level is None:
        level = cms_expected_level(data, changed, factors)
    median_run = pc.compare_peers(data, changed, "median", **minimums)
    without = ea.compare_without(data, changed, VERSION, k, level, **minimums)
    fired = ea.fired(ea.rule_b(median_run, without))
    m = median_run.set_index(["ccn", "drg"]).loc[fired.index]
    w = without.set_index(["ccn", "drg"]).loc[fired.index]
    out = pd.DataFrame(
        {
            "side": fired,
            "discharges": m["n"],
            "list": pc.split_lists(m["n"]),
            "adjusted ratio, median": np.exp(m["pay_left"]),
            "adjusted ratio, without extremes": np.exp(w["pay_left"]),
        }
    )
    return out.sort_index()


def summary(fired):
    """How often the signal fires: rows, high, low and hospitals."""
    return {
        "rows": len(fired),
        "high": int((fired["side"] == "high").sum()),
        "low": int((fired["side"] == "low").sum()),
        "hospitals": fired.index.get_level_values("ccn").nunique() if len(fired) else 0,
    }
