"""Answers worked out by hand for a made-up hospital. Written before the code."""

import pytest

from hospital_analysis.usual_level import peer_average, usual_level, work_out, work_out_all

# The made-up hospital's gap for each stay type: its average payment divided by its peer average.
GAPS = {"a": 1.10, "b": 1.15, "c": 1.20, "d": 1.22, "e": 1.25, "f": 2.00}


def test_peer_average_gives_more_weight_to_hospitals_with_more_discharges():
    # ($420,000 + $180,000) / 40. The simple average would be $16,000.
    assert peer_average([(30, 14_000), (10, 18_000)]) == 15_000


def test_peer_average_needs_at_least_one_peer():
    with pytest.raises(ValueError, match="peer"):
        peer_average([])


def test_usual_level_leaves_out_the_stay_type_being_checked():
    # With f included, the answer would be about 1.21.
    assert usual_level(GAPS, "f") == (pytest.approx(1.20), ["c"])


def test_usual_level_changes_with_the_stay_type_being_checked():
    assert usual_level(GAPS, "a") == (pytest.approx(1.22), ["d"])


def test_usual_level_is_halfway_on_a_log_scale_between_two_middle_gaps():
    # Halfway between half as much and twice as much is "the same". A simple average gives 1.25.
    gaps = {"w": 0.5, "x": 2.0, "y": 9.0}
    assert usual_level(gaps, "y") == (pytest.approx(1.0), ["w", "x"])


def test_usual_level_sorts_the_gaps_first():
    assert usual_level({"z": 3.0, "x": 1.0, "y": 2.0, "check": 9.0}, "check")[1] == ["y"]


def test_usual_level_needs_another_stay_type():
    with pytest.raises(ValueError, match="other"):
        usual_level({"f": 2.0}, "f")


def rows():
    """Return (hospital, stay type, discharges, average payment) rows."""
    own = {"a": 11_000, "b": 9_200, "c": 14_400, "d": 24_400, "e": 17_500}
    peers = {"a": 10_000, "b": 8_000, "c": 12_000, "d": 20_000, "e": 14_000}
    made_up = [("Own", t, 20, amount) for t, amount in own.items()]
    made_up += [("Peer 1", t, 30, amount) for t, amount in peers.items()]
    return made_up + [
        ("Own", "f", 20, 30_000),
        ("Peer 1", "f", 30, 14_000),
        ("Peer 2", "f", 10, 18_000),
    ]


def test_work_out_gives_every_step():
    result = work_out(rows(), "Own", "f")
    assert (result["discharges"], result["amount"]) == (20, 30_000)
    assert (result["peer_hospitals"], result["peer_discharges"]) == (2, 40)
    assert (result["peer_total"], result["peer_average"]) == (600_000, 15_000)
    assert result["gaps"] == pytest.approx(GAPS)
    assert result["amounts"]["a"] == 11_000 and result["amounts"]["f"] == 30_000
    assert result["averages"]["a"] == 10_000 and result["averages"]["f"] == 15_000
    assert (result["usual_level"], result["middle"]) == (pytest.approx(1.20), ["c"])
    assert result["expected"] == pytest.approx(18_000)
    assert result["left"] == pytest.approx(5 / 3)
    assert result["dollars"] == pytest.approx(240_000)


def test_work_out_keeps_the_hospital_out_of_its_own_peer_average():
    changed = [(h, t, 999 if h == "Own" else n, amount) for h, t, n, amount in rows()]
    assert work_out(changed, "Own", "f")["peer_average"] == 15_000


@pytest.mark.parametrize(("hospital", "checking"), [("Unknown", "f"), ("Own", "unknown")])
def test_work_out_needs_a_row_for_the_hospital_and_stay_type(hospital, checking):
    with pytest.raises(ValueError, match="No row"):
        work_out(rows(), hospital, checking)


def test_work_out_needs_a_peer_for_every_stay_type():
    with pytest.raises(ValueError, match="peer"):
        work_out([("Own", "a", 20, 100), ("Own", "f", 20, 100), ("Peer", "f", 20, 100)], "Own", "f")


def test_work_out_rejects_a_repeated_row():
    with pytest.raises(ValueError, match="more than once"):
        work_out([*rows(), ("Peer 1", "f", 30, 14_000)], "Own", "f")


@pytest.mark.parametrize(("n", "amount"), [(0, 100), (-1, 100), (10, 0), (10, -1)])
def test_work_out_needs_discharges_and_amounts_above_zero(n, amount):
    with pytest.raises(ValueError, match="above zero"):
        work_out([*rows(), ("Peer 3", "f", n, amount)], "Own", "f")


def test_work_out_all_matches_work_out_for_every_row():
    uneven = [
        (h, t, 11 + 7 * i + j, 1_000 + 311 * ((i * 5 + j * 3) % 11))
        for i, h in enumerate("PQRS")
        for j, t in enumerate("abcdef")
    ]
    results = work_out_all(uneven, 2)
    assert len(results) == len(uneven)
    for (hospital, stay_type), row in results.items():
        one = work_out(uneven, hospital, stay_type)
        assert row == pytest.approx(
            {
                "peer_average": one["peer_average"],
                "gap": one["gaps"][stay_type],
                "usual_level": one["usual_level"],
                "left": one["left"],
            }
        )


def test_work_out_all_leaves_out_small_hospitals_but_keeps_them_as_peers():
    results = work_out_all(rows(), 6)
    # Peer 1 also has six rows. Peer 2 has one, so it has no result, but it's still a peer for f.
    assert {hospital for hospital, _ in results} == {"Own", "Peer 1"}
    assert results["Own", "f"]["peer_average"] == 15_000
    assert results["Own", "f"]["left"] == pytest.approx(5 / 3)
    assert work_out_all(rows(), 7) == {}


def test_work_out_all_rejects_the_same_bad_rows():
    with pytest.raises(ValueError, match="more than once"):
        work_out_all([*rows(), ("Peer 1", "f", 30, 14_000)], 2)
    with pytest.raises(ValueError, match="above zero"):
        work_out_all([*rows(), ("Peer 3", "f", 0, 100)], 2)
    with pytest.raises(ValueError, match="peer"):
        work_out_all([*rows(), ("Own", "only here", 20, 100)], 2)
    with pytest.raises(ValueError, match="at least two"):
        work_out_all(rows(), 1)
