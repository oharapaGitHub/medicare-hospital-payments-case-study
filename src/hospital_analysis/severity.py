"""How far hidden rows could move a share of severe stays."""

from fractions import Fraction

LEVELS = {
    "MCC",
    "CC",
    "Neither",
}  # MCC [major complication or comorbidity], CC [complication or comorbidity]
MOST_HIDDEN = 10  # the main file leaves out groups of 10 or fewer discharges


def mcc_share_range(shown):
    """Return the highest minus the lowest possible MCC [major complication or comorbidity] share.

    `shown` gives the discharges at each level that isn't hidden, for one hospital and one family.
    Each hidden level could have 0 to 10 discharges. The result is an exact fraction, because
    rounding can push a range of exactly 10 points over the limit.
    """
    if not shown or not set(shown) <= LEVELS or any(n <= MOST_HIDDEN for n in shown.values()):
        raise ValueError(f"Expected one to three levels with more than 10 discharges: {shown}")
    visible = sum(shown.values())
    if "MCC" not in shown:
        # Lowest: no severe stays. Highest: 10 severe stays and none at any other hidden level.
        return Fraction(MOST_HIDDEN, visible + MOST_HIDDEN)
    hidden = MOST_HIDDEN * (len(LEVELS) - len(shown))
    return Fraction(shown["MCC"], visible) - Fraction(shown["MCC"], visible + hidden)
