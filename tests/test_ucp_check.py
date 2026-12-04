"""Tests for the uncompensated care (UCP) checks behind notebook 11. Every value here is made up."""

import hashlib
import zlib

import numpy as np
import pandas as pd
import pytest

from hospital_analysis import ucp_check as uc

# ---------------------------------------------------------------- sources


def test_file_sha256_matches_hashlib(tmp_path):
    p = tmp_path / "a.txt"
    p.write_bytes(b"made-up bytes")
    assert uc.file_sha256(p) == hashlib.sha256(b"made-up bytes").hexdigest()


def test_source_text_strips_html_tags_scripts_and_entities(tmp_path):
    p = tmp_path / "page.html"
    p.write_text(
        "<html><script>var x = 'hidden';</script><style>p {}</style>"
        "<p>Paid &amp; <b>added</b>\n to each claim</p></html>"
    )
    got = uc.source_text(p)
    assert "Paid & added to each claim" in got
    assert "hidden" not in got and "<" not in got


def test_source_text_reads_plain_text_files(tmp_path):
    p = tmp_path / "notes.txt"
    p.write_bytes("UCP per claim é\n".encode("latin-1"))
    assert uc.source_text(p) == "UCP per claim é\n"


def _pdf(*chunks):
    """A tiny made-up PDF body: compressed text streams, a broken stream and one with no text."""
    body = b"%PDF-1.4\n"
    for c in chunks:
        body += b"1 0 obj\nstream\n" + c + b"\nendstream\nendobj\n"
    return body


def test_source_text_pulls_the_text_out_of_compressed_pdf_streams(tmp_path):
    text = zlib.compress(b"BT (paid on the) Tj T* (claim \\(interim\\)) Tj ET")
    no_text = zlib.compress(b"0 0 m 10 10 l S")
    p = tmp_path / "t.pdf"
    p.write_bytes(_pdf(text, b"not compressed", no_text))
    got = uc.source_text(p)
    assert uc.has_quote(got, "paid on the claim (interim)")


def test_has_quote_ignores_spacing_case_and_curly_quotes():
    text = "The  estimated per  discharge amou nt will be ADDED to each “claim”."
    assert uc.has_quote(text, 'estimated per discharge amount will be added to each "claim"')
    assert not uc.has_quote(text, "deducted from each claim")


@pytest.mark.parametrize("quote", ["", "   ", "\n\t"])
def test_has_quote_rejects_an_empty_quote(quote):
    # An empty quote would be "found" in any text, so it is an error, not a pass.
    with pytest.raises(ValueError, match="empty"):
        uc.has_quote("any text at all", quote)


# ---------------------------------------------------------------- Impact File columns

HEADER = (
    "Provider Number\tName\tUCP Per Claim Amount\tProvider Type\tFY {fy} Wage Index\tTCHOP\t"
    "DSHOPP\tOUTFACT_F\tCost of Living Adjustment"
)


def _impact(tmp_path, fy, lines):
    p = tmp_path / f"impact{fy}.txt"
    p.write_text("A made-up title line\n" + HEADER.format(fy=fy) + "\n" + "\n".join(lines) + "\n")
    return p


def test_read_test_columns_reads_the_named_columns_and_never_the_name(tmp_path):
    p = _impact(
        tmp_path,
        2024,
        [
            "010001\tSECRET NAME\t 100.5\t 16 \t1.1\t0.2\t0.1\t0.03\t1",
            "010002\tSECRET NAME\t\t0\t0.9\t\t\t\t1.2",
            "\tSECRET NAME\t9\t0\t1\t0\t0\t0\t1",  # a blank Provider Number is dropped
        ],
    )
    got = uc.read_test_columns(p, 2024)
    assert list(got.index) == ["010001", "010002"]
    assert "Name" not in got.columns and "SECRET NAME" not in got.to_string()
    assert got.loc["010001", "ptype"] == "16"
    assert got.loc["010001"][["ucp", "wi", "ime", "dsh", "out", "cola"]].tolist() == pytest.approx(
        [100.5, 1.1, 0.2, 0.1, 0.03, 1]
    )
    # Blank UCP, IME, DSH and outlier share mean none (0).
    assert got.loc["010002"][["ucp", "ime", "dsh", "out"]].tolist() == [0, 0, 0, 0]


def test_hospital_table_blends_the_two_years_for_hospitals_in_both(tmp_path):
    a = uc.read_test_columns(
        _impact(
            tmp_path,
            2024,
            ["H1\tx\t100\t16\t1\t0\t0\t0.02\t1", "H2\tx\t0\t0\t1\t0.1\t0\t0\t1"],
        ),
        2024,
    )
    b = uc.read_test_columns(
        _impact(
            tmp_path,
            2025,
            ["H1\tx\t200\t16\t1\t0\t0\t0.02\t1", "H3\tx\t5\t0\t1\t0\t0\t0\t1"],
        ),
        2025,
    )
    got = uc.hospital_table(a, b)
    assert list(got.index) == ["H1"]  # only hospitals in both files
    row = got.loc["H1"]
    assert row["u"] == pytest.approx(0.75 * 100 + 0.25 * 200)
    assert (row["u24"], row["u25"]) == (100, 200)
    assert row["sch_mdh"] == 1.0 and row["lwi"] == pytest.approx(0.0)
    assert row["out"] == pytest.approx(0.02)


# ---------------------------------------------------------------- stage 1 and stage 2


def _made_up_rows(slopes, ucp, deductible=0.0, noise=0.0, seed=1, k=12):
    """Rows for made-up hospitals: payment = a_h x national level + UCP_h (+ deductible)."""
    rng = np.random.default_rng(seed)
    national = pd.Series(np.linspace(5_000, 60_000, k), index=[f"D{i}" for i in range(k)])
    out = []
    for h, (a, u) in enumerate(zip(slopes, ucp, strict=True)):
        pay = a * national.to_numpy() + u + deductible + rng.normal(0, noise, k)
        out.append(pd.DataFrame({"ccn": f"H{h}", "drg": national.index, "n": 20, "pay": pay}))
    return pd.concat(out, ignore_index=True), national


def test_hospital_lines_recovers_slope_and_intercept_and_skips_small_hospitals():
    rows, national = _made_up_rows([1.0, 1.2], [500.0, 2_000.0])
    rows = pd.concat(
        [
            rows,
            rows[rows["ccn"] == "H0"].head(3).assign(ccn="small"),
            rows.head(1).assign(drg="no national level", pay=1e9),  # left out
        ]
    )
    got = uc.hospital_lines(rows, "pay", national)
    assert list(got.index) == ["H0", "H1"]  # "small" has fewer than 10 rows
    assert got.loc["H1", "a"] == pytest.approx(1.2)
    assert got.loc["H1", "b"] == pytest.approx(2_000.0)
    assert got.loc["H0", "k"] == 12
    assert (got["r2"] > 0.999).all()


def test_ols_hc1_matches_a_plain_least_squares_fit_and_weights_change_nothing_on_exact_data():
    x = np.arange(10.0)
    X = np.column_stack([np.ones(10), x])
    coef, se = uc.ols_hc1(3 + 2 * x, X)
    assert coef == pytest.approx([3, 2])
    assert se == pytest.approx([0, 0], abs=1e-9)
    coef_w, _ = uc.ols_hc1(3 + 2 * x, X, weights=np.arange(1.0, 11.0))
    assert coef_w == pytest.approx([3, 2])


def test_slope_test_end_to_end_from_made_up_rows_through_stage_1_and_stage_2():
    # Made-up hospitals are paid a_h x (base level of the type of stay) + their UCP u_h + a flat
    # patient deductible, with noise. Hospitals with more UCP have a higher level a_h (as DSH
    # hospitals do), and the national level is computed from these rows, so it contains the
    # average UCP and deductible: the identification problem the stage-2 slope term solves.
    rng = np.random.default_rng(11)
    n = 300
    u = np.where(rng.random(n) < 0.2, 0.0, rng.gamma(1.5, 1_000, n))
    a = 1 + 0.0001 * u + rng.normal(0, 0.1, n)
    rows, _ = _made_up_rows(a, u, deductible=1_600.0, noise=200.0, seed=5)
    national = rows.groupby("drg")["pay"].mean()  # contains the average flat amount
    lines = uc.hospital_lines(rows, "pay", national)
    hospitals = pd.DataFrame({"u": u}, index=[f"H{h}" for h in range(n)])
    got = uc.intercept_slope(lines, hospitals, boot=0)
    assert got["n_hospitals"] == n
    assert got["slope_ucp"] == pytest.approx(1.0, abs=0.05)
    # Leaving the slope a_h out of stage 2 biases the UCP coefficient well below 1.
    d = lines.join(hospitals)
    X = np.column_stack([np.ones(n), d["u"].to_numpy(float)])
    without_a = uc.ols_hc1(d["b"].to_numpy(float), X)[0][1]
    assert without_a < 0.8


def _made_up_test(ucp_slope, n=300, seed=7):
    rng = np.random.default_rng(seed)
    u = np.where(rng.random(n) < 0.2, 0.0, rng.gamma(1.5, 800, n))
    a = rng.normal(1, 0.15, n)
    hospitals = pd.DataFrame(
        {"u": u, "u24": u, "sch_mdh": (rng.random(n) < 0.1).astype(float), "c": rng.random(n)},
        index=[f"H{i}" for i in range(n)],
    )
    lines = pd.DataFrame(
        {
            "a": a,
            "b": ucp_slope * u - 900 * a + rng.normal(0, 150, n),
            "se_b": rng.uniform(100, 400, n),
        },
        index=hospitals.index,
    )
    return lines, hospitals


def test_intercept_slope_finds_one_dollar_per_ucp_dollar_when_ucp_is_inside():
    lines, hospitals = _made_up_test(1.0)
    got = uc.intercept_slope(lines, hospitals, boot=200, rng=np.random.default_rng(1))
    assert got["slope_ucp"] == pytest.approx(1.0, abs=0.03)
    assert got["coef_a"] == pytest.approx(-900, abs=100)
    lo, hi = got["ci95_bootstrap"]
    assert lo < 1 < hi
    assert got["n_hospitals"] == 300 and got["n_with_ucp"] == int((hospitals["u"] > 0).sum())


def test_intercept_slope_finds_no_link_when_ucp_is_outside():
    lines, hospitals = _made_up_test(0.0)
    got = uc.intercept_slope(lines, hospitals, boot=0)
    assert got["slope_ucp"] == pytest.approx(0.0, abs=0.03)
    assert "ci95_bootstrap" not in got
    lo, hi = got["ci95_normal"]
    assert lo < 0 < hi


def test_intercept_slope_variants_controls_subsets_weights_and_another_amount():
    lines, hospitals = _made_up_test(1.0)
    with_c = uc.intercept_slope(lines, hospitals, controls=("c",), boot=0)
    assert with_c["slope_ucp"] == pytest.approx(1.0, abs=0.03)
    subset = uc.intercept_slope(lines, hospitals, keep=lambda d: d["sch_mdh"] == 0, boot=0)
    assert subset["n_hospitals"] == int((hospitals["sch_mdh"] == 0).sum())
    weighted = uc.intercept_slope(lines, hospitals, weighted=True, boot=0)
    assert weighted["slope_ucp"] == pytest.approx(1.0, abs=0.03)
    other = uc.intercept_slope(lines, hospitals, u_col="u24", boot=0)
    assert other["slope_ucp"] == pytest.approx(1.0, abs=0.03)


def test_intercept_slope_makes_its_own_random_draws_if_given_none():
    lines, hospitals = _made_up_test(1.0)
    got = uc.intercept_slope(lines, hospitals, boot=20)
    assert len(got["ci95_bootstrap"]) == 2


def test_the_same_seed_gives_the_same_bootstrap_interval():
    lines, hospitals = _made_up_test(1.0)
    one = uc.intercept_slope(lines, hospitals, boot=50, rng=np.random.default_rng(3))
    two = uc.intercept_slope(lines, hospitals, boot=50, rng=np.random.default_rng(3))
    assert one["ci95_bootstrap"] == two["ci95_bootstrap"]


def test_placebo_slopes_centre_on_zero_when_ucp_is_shuffled():
    lines, hospitals = _made_up_test(1.0)
    got = uc.placebo_slopes(lines, hospitals, reps=50, rng=np.random.default_rng(2))
    assert len(got) == 50
    assert abs(got.mean()) < 0.05


def test_banded_intercepts_average_the_intercept_after_allowing_for_the_slope():
    lines, hospitals = _made_up_test(1.0)
    got = uc.banded_intercepts(lines, hospitals)
    assert list(got.index) == list(uc.BAND_LABELS[: len(got)])
    assert got["hospitals"].sum() == 300
    # With UCP inside, the intercept rises about one dollar per UCP dollar from band to band.
    rise = np.polyfit(got["mean_ucp"], got["mean_intercept"], 1)[0]
    assert rise == pytest.approx(1.0, abs=0.1)
    each = uc.intercepts_after_slope(lines, hospitals)
    assert list(each.columns) == ["u", "after_a"] and len(each) == 300
    assert each["after_a"].mean() == pytest.approx(0, abs=1e-6)  # a residual, so it averages 0


def test_banded_intercepts_put_each_band_edge_in_the_band_it_starts_as_the_flag_bands_do():
    hospitals = pd.DataFrame(
        {"u": [0.0, 499.0, 500.0, 4_000.0, 9_999.0, 10_000.0]},
        index=[f"H{i}" for i in range(6)],
    )
    lines = pd.DataFrame(
        {"a": [1.0, 1.1, 0.9, 1.0, 1.2, 0.8], "b": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]},
        index=hospitals.index,
    )
    got = uc.banded_intercepts(lines, hospitals)["hospitals"]
    assert got.to_dict() == {
        "None": 1,
        "$1 to $499": 1,
        "$500 to $999": 1,
        "$4,000 to $9,999": 2,
        "$10,000 or more": 1,
    }
    # The same left-closed edges as the flag bands, which merge the top two.
    assert uc.BAND_LABELS[:5] == uc.FLAG_BANDS[:5]


# ---------------------------------------------------------------- flags before and after


def test_flag_changes_sorts_flags_into_unchanged_dropped_and_new():
    key = pd.MultiIndex.from_tuples
    before = pd.Series(
        ["high", "low", "high"],
        index=key([("A", "1"), ("A", "2"), ("B", "1")], names=["ccn", "drg"]),
    )
    after = pd.Series(
        ["high", "high", "low"],
        index=key([("A", "1"), ("A", "2"), ("C", "9")], names=["ccn", "drg"]),
    )
    got = uc.flag_changes(before, after)
    assert list(got.columns) == ["ccn", "drg", "change", "side"]
    counts = got.groupby(["change", "side"]).size().to_dict()
    # A/1 is unchanged; A/2 switched side (dropped low, new high); B/1 dropped; C/9 new.
    assert counts == {
        ("unchanged", "high"): 1,
        ("dropped", "low"): 1,
        ("dropped", "high"): 1,
        ("new", "high"): 1,
        ("new", "low"): 1,
    }
    assert (got["change"] == "unchanged").sum() + (got["change"] == "dropped").sum() == 3


def test_ucp_band_labels_amounts_and_counts_each_band():
    got = uc.ucp_band(pd.Series([0.0, 10.0, 499.0, 500.0, 1_500.0, 3_000.0, 9_000.0, 50_000.0]))
    assert got.astype(str).tolist() == [
        "None",
        "$1 to $499",
        "$1 to $499",
        "$500 to $999",
        "$1,000 to $1,999",
        "$2,000 to $3,999",
        "$4,000 or more",
        "$4,000 or more",
    ]
    assert list(got.cat.categories) == list(uc.FLAG_BANDS)
