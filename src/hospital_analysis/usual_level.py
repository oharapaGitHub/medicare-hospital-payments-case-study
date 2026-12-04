"""Work out a hospital's usual level, one step at a time."""

from collections import defaultdict
from math import exp, log
from statistics import median


def peer_average(peers):
    """Average (discharges, amount) pairs, so hospitals with more discharges count for more."""
    if not peers:
        raise ValueError("Expected at least one peer")
    return sum(n * amount for n, amount in peers) / sum(n for n, _ in peers)


def usual_level(gaps, checking):
    """Return the middle gap across the other stay types, and which stay types are in the middle.

    With two middle gaps, the level is halfway between them on a log scale.
    """
    others = sorted((gap, stay_type) for stay_type, gap in gaps.items() if stay_type != checking)
    if not others:
        raise ValueError("Expected at least one other stay type")
    level = exp(median(log(gap) for gap, _ in others))
    middle = others[(len(others) - 1) // 2 : len(others) // 2 + 1]
    return level, [stay_type for _, stay_type in middle]


def check_rows(rows):
    """Stop if a row is repeated, or its discharges or amount aren't above zero."""
    keys = {(h, t) for h, t, _, _ in rows}
    if len(keys) != len(rows):
        raise ValueError("A hospital and stay type appear more than once")
    if any(n <= 0 or amount <= 0 for _, _, n, amount in rows):
        raise ValueError("Expected discharges and amounts above zero")
    return keys


def work_out(rows, hospital, checking):
    """Return every step for one hospital and stay type.

    `rows` has (hospital, stay type, discharges, average amount). Leave out any rows that shouldn't
    be compared first. The result doesn't show whether an amount is right or wrong.
    """
    if (hospital, checking) not in check_rows(rows):
        raise ValueError(f"No row for {hospital} and {checking}")
    own = {t: (n, amount) for h, t, n, amount in rows if h == hospital}
    peers = defaultdict(list)
    for h, t, n, amount in rows:
        if h != hospital:
            peers[t].append((n, amount))
    averages = {t: peer_average(peers[t]) for t in own}
    gaps = {t: own[t][1] / averages[t] for t in own}
    level, middle = usual_level(gaps, checking)
    discharges, amount = own[checking]
    expected = averages[checking] * level
    return {
        "discharges": discharges,
        "amount": amount,
        "peer_hospitals": len(peers[checking]),
        "peer_discharges": sum(n for n, _ in peers[checking]),
        "peer_total": sum(n * a for n, a in peers[checking]),
        "peer_average": averages[checking],
        "amounts": {t: a for t, (_, a) in own.items()},
        "averages": averages,
        "gaps": gaps,
        "usual_level": level,
        "middle": middle,
        "expected": expected,
        "left": amount / expected,
        "dollars": (amount - expected) * discharges,
    }


def work_out_all(rows, min_rows):
    """Return the main steps for every row, at hospitals with at least `min_rows` rows.

    Smaller hospitals have no results, but they still count as peers. To avoid comparing every pair
    of hospitals, each row is taken away from its stay type's total. The answers match work_out().
    """
    if min_rows < 2:
        raise ValueError("Expected a minimum of at least two rows")
    check_rows(rows)
    by_type, by_hospital = defaultdict(list), defaultdict(dict)
    for h, t, n, amount in rows:
        by_type[t].append((n, amount))
        by_hospital[h][t] = (n, amount)
    if any(len(found) < 2 for found in by_type.values()):
        raise ValueError("Expected at least one peer for every stay type")
    discharges = {t: sum(n for n, _ in found) for t, found in by_type.items()}
    totals = {t: sum(n * a for n, a in found) for t, found in by_type.items()}

    results = {}
    for hospital, own in by_hospital.items():
        if len(own) < min_rows:
            continue
        averages = {t: (totals[t] - n * a) / (discharges[t] - n) for t, (n, a) in own.items()}
        gaps = {t: a / averages[t] for t, (_, a) in own.items()}
        for t in own:
            level, _ = usual_level(gaps, t)
            results[hospital, t] = {
                "peer_average": averages[t],
                "gap": gaps[t],
                "usual_level": level,
                "left": gaps[t] / level,
            }
    return results
