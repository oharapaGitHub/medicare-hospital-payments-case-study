"""Tests for the patient-characteristics helpers and charts (notebook 06)."""

import math

import duckdb
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from hospital_analysis import cms_factors as cf
from hospital_analysis.charts_patients import (
    CONDITION_COLUMNS,
    COUNT_COLUMNS,
    FIELDS,
    SELECT_COLUMNS,
    between_share,
    binned_means,
    bonferroni_rho,
    corner_note,
    cv_fitted,
    describe_fields,
    field_gains,
    fit_ols,
    headline,
    hospital_outcomes,
    label,
    load_patient_fields,
    note,
    panel,
    partial_rank_corr,
    plot_binned,
    plot_budget,
    plot_coverage,
    plot_dumbbell,
    plot_effects,
    plot_gains,
    plot_histogram,
    plot_ranges,
    policy_design,
    rank_corr,
    ratio_axis,
    read_policy_factors,
    relationships,
    row_share_explained,
    signed,
    to_shares,
)


@pytest.fixture(autouse=True)
def _close_figures():
    yield
    plt.close("all")


# ---------------------------------------------------------------- the fields and loading them


def test_every_selected_column_is_named_and_labelled():
    assert SELECT_COLUMNS[0] == "Rndrng_Prvdr_CCN"
    assert "*" not in "".join(SELECT_COLUMNS)
    assert len(CONDITION_COLUMNS) == 25 and len(COUNT_COLUMNS) == 14
    for column in SELECT_COLUMNS[1:]:
        shown = column.replace("_Cnt", "_Shr")
        assert shown in FIELDS, column
    assert label("Bene_Avg_Risk_Scre") == FIELDS["Bene_Avg_Risk_Scre"][0]
    assert label("not a field") == "not a field"


def _fake_db():
    con = duckdb.connect()
    cols = ", ".join(f"{c} DOUBLE" for c in SELECT_COLUMNS[1:])
    con.sql(f"CREATE TABLE inpatient_provider (Rndrng_Prvdr_CCN VARCHAR, secret VARCHAR, {cols})")
    values = ", ".join("1" for _ in SELECT_COLUMNS[1:])
    con.sql(f"INSERT INTO inpatient_provider VALUES ('010001', 'name', {values})")
    return con


def test_load_patient_fields_reads_only_the_named_columns():
    got = load_patient_fields(_fake_db())
    assert list(got.columns) == ["ccn", *SELECT_COLUMNS[1:]]
    assert "secret" not in got.columns
    assert got.loc[0, "ccn"] == "010001"


def test_to_shares_turns_counts_into_shares_and_keeps_blanks_blank():
    raw = pd.DataFrame(
        {
            "ccn": ["a", "b"],
            "Tot_Benes": [200, 400],
            "Bene_Dual_Cnt": [50, np.nan],
            "Bene_Avg_Age": [70.0, 80.0],
        }
    )
    got = to_shares(raw)
    assert list(got.columns) == ["ccn", "Tot_Benes", "Bene_Dual_Shr", "Bene_Avg_Age"]
    assert got["Bene_Dual_Shr"].iloc[0] == 0.25
    assert np.isnan(got["Bene_Dual_Shr"].iloc[1])  # never filled in


def test_read_policy_factors_reads_named_columns_and_skips_the_name(tmp_path):
    header = [
        "Provider Number",
        "Name",
        "FY 2025 Wage Index",
        "TCHOP",
        "DSHOPP",
        "Cost of Living Adjustment",
        "Provider Type",
        "MDH Flag, CAA 2024",
        "Low-Volume Hospital Payment Adjustment, CAA 2024",
    ]
    lines = [
        "Title line\t\t\t\t\t\t\t\t",
        "\t".join(header),
        "010001\tSome Hospital\t0.9\t0.1\t\t1\t16\t\t1.25",
        " 010002 \tOther\t1.1\t\t0.2\t1.05\t0\tY\t",
        "\t\t\t\t\t\t\t\t",
    ]
    path = tmp_path / "impact.txt"
    path.write_text("\n".join(lines) + "\n", encoding="latin-1")
    got = read_policy_factors(path)
    assert list(got.columns) == ["ccn", "wage_index", "ime", "dsh", "cola", "ptype", "mdh", "lv"]
    assert got["ccn"].tolist() == ["010001", "010002"]
    assert got.loc[0, "wage_index"] == 0.9 and np.isnan(got.loc[0, "dsh"])
    # Provider type and the MDH flag stay text; the low-volume adjustment is a number.
    assert got["ptype"].tolist() == ["16", "0"] and got["mdh"].tolist() == ["", "Y"]
    assert got.loc[0, "lv"] == 1.25 and np.isnan(got.loc[1, "lv"])


def test_policy_design_uses_logs_and_treats_blank_add_ons_as_none():
    f = pd.DataFrame(
        {
            "wage_index": [1.0, math.e],
            "ime": [np.nan, 0.5],
            "dsh": [0.0, 1.0],
            "cola": [1.0, 1.0],
            "ptype": ["17", "0"],
            "mdh": ["", "Y"],
            "lv": [np.nan, 1.25],
        }
    )
    X = policy_design(f)
    assert list(X.columns) == [
        "Wage index",
        "Teaching add-on (IME)",
        "Low-income add-on (DSH)",
        "Cost of living (Alaska, Hawaii)",
        *cf.RURAL,
    ]
    assert X[cf.RURAL[0]].tolist() == [1, 0] and X[cf.RURAL[1]].tolist() == [0, 1]
    assert X[cf.RURAL[2]].tolist() == pytest.approx([0, np.log(1.25)])
    assert np.allclose(X.iloc[:, 0], [0, 1])
    assert np.allclose(X.iloc[:, 1], [0, np.log(1.5)])
    assert np.allclose(X.iloc[:, 2], [0, np.log(2)])


# ---------------------------------------------------------------- hospital outcomes and fits


ROWS = pd.DataFrame(
    {
        "ccn": ["a", "a", "a", "b", "b"],
        "n": [11, 21, 31, 40, 50],
        "pay_gap": [0.1, 0.2, 0.3, -0.1, -0.3],
        "pay_left": [np.log(1.5), 0.0, -np.log(1.5), 0.1, 0.0],
    }
)


def test_hospital_outcomes_average_the_ratio_and_count_flags_as_shares():
    got = hospital_outcomes(ROWS).set_index("ccn")
    assert np.isclose(got.loc["a", "h"], 0.2) and np.isclose(got.loc["b", "h"], -0.2)
    assert got.loc["a", "rows"] == 3
    assert np.isclose(got.loc["a", "high_share"], 1 / 3)  # exactly 1.5 counts as high
    assert np.isclose(got.loc["a", "low_share"], 1 / 3)  # exactly 1/1.5 counts as low
    assert np.isclose(got.loc["a", "flag_share"], 2 / 3)
    assert got.loc["b", "flag_share"] == 0
    assert got.loc["a", "median_n"] == 21


def test_fit_ols_recovers_a_straight_line():
    x = np.arange(10.0)
    coef, fitted = fit_ols(2 + 3 * x, x[:, None])
    assert np.allclose(coef, [2, 3]) and np.allclose(fitted, 2 + 3 * x)


def test_cv_fitted_predicts_each_hospital_without_seeing_it():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(50, 1))
    y = 1 + 2 * x[:, 0]
    assert np.allclose(cv_fitted(y, x, folds=5), y)  # exact line: out-of-fold is still exact
    noisy = y + rng.normal(size=50)
    oof = cv_fitted(noisy, x, folds=5)
    assert not np.allclose(oof, fit_ols(noisy, x)[1])


def test_row_share_explained_and_between_share_on_a_hand_example():
    rows = ROWS[["ccn", "pay_gap"]]
    fitted = pd.Series({"a": 0.2, "b": -0.2})  # each hospital's own average: the best possible
    assert np.isclose(row_share_explained(rows, fitted), between_share(rows))
    total = rows["pay_gap"].var(ddof=0)
    within = ((rows["pay_gap"] - rows["ccn"].map(fitted)) ** 2).mean()
    assert np.isclose(between_share(rows), 1 - within / total)
    assert row_share_explained(rows, pd.Series({"a": 0.0, "b": 0.0})) < 0.1


# ---------------------------------------------------------------- describing fields


def test_describe_fields_gives_every_statistic_and_counts_blanks_zeros_and_caps():
    t = pd.DataFrame({"x": [0.0, 0.25, 0.5, 0.75, np.nan], "y": [1.0, 2, 3, 4, 5]})
    d = describe_fields(t, ["x", "y"])
    assert list(d.columns) == [
        "label",
        "hospitals with a value",
        "blank (hidden)",
        "exactly 0",
        "at the 75% cap",
        "min",
        "P10",
        "P25",
        "median",
        "mean",
        "P75",
        "P90",
        "max",
    ]
    assert d.loc["x", "hospitals with a value"] == 4 and d.loc["x", "blank (hidden)"] == 1
    assert d.loc["x", "exactly 0"] == 1 and d.loc["x", "at the 75% cap"] == 1
    assert d.loc["y", "at the 75% cap"] == 0  # only share fields can be capped
    assert np.isclose(d.loc["y", "P10"], 1.4) and d.loc["y", "median"] == 3


# ---------------------------------------------------------------- relationships


def test_rank_corr_matches_pearson_on_ranks_with_a_fisher_interval():
    x = pd.Series([1, 2, 3, 4, 5, 6, 7, 8, 9, 10.0])
    y = pd.Series([2, 1, 4, 3, 6, 5, 8, 7, 10, 9.0])
    r = rank_corr(x, y)
    expect = np.corrcoef(x.rank(), y.rank())[0, 1]
    assert np.isclose(r["rho"], expect) and r["n"] == 10
    half = 1.96 * 1.06 / np.sqrt(10 - 3)
    assert np.isclose(r["low"], np.tanh(np.arctanh(expect) - half), atol=1e-3)
    assert np.isclose(r["high"], np.tanh(np.arctanh(expect) + half), atol=1e-3)


def test_rank_corr_drops_blank_pairs():
    x = pd.Series([1, 2, np.nan, 4, 5, 6.0])
    y = pd.Series([1, 2, 3, np.nan, 5, 6.0])
    assert rank_corr(x, y)["n"] == 4


def test_partial_rank_corr_removes_a_shared_cause():
    rng = np.random.default_rng(1)
    z = rng.normal(size=2000)
    x = z + rng.normal(scale=0.3, size=2000)
    y = z + rng.normal(scale=0.3, size=2000)
    raw = rank_corr(pd.Series(x), pd.Series(y))["rho"]
    part = partial_rank_corr(pd.Series(x), pd.Series(y), pd.DataFrame({"z": z}))
    assert raw > 0.8 and abs(part["rho"]) < 0.1 and part["n"] == 2000


def test_partial_rank_corr_with_group_controls_removes_a_group_effect():
    rng = np.random.default_rng(2)
    g = np.repeat(["a", "b", "c", "d"], 500)
    shift = pd.Series(g).map({"a": 0.0, "b": 2.0, "c": 4.0, "d": 6.0}).to_numpy()
    x = pd.Series(shift + rng.normal(size=2000))
    y = pd.Series(shift + rng.normal(size=2000))
    dummies = pd.get_dummies(pd.Series(g), dtype=float).iloc[:, 1:]
    assert rank_corr(x, y)["rho"] > 0.7
    assert abs(partial_rank_corr(x, y, dummies)["rho"]) < 0.1


def test_partial_rank_corr_drops_rows_with_a_blank_control_and_copes_with_an_empty_dummy():
    rng = np.random.default_rng(3)
    x = pd.Series(rng.normal(size=300))
    y = pd.Series(x + rng.normal(size=300))
    z = pd.Series(rng.normal(size=300))
    z[:20] = np.nan
    controls = pd.DataFrame({"z": z, "never": 0.0})  # a dummy that is 0 for every hospital
    r = partial_rank_corr(x, y, controls)
    assert r["n"] == 280 and np.isfinite([r["rho"], r["low"], r["high"]]).all()


def test_partial_rank_corr_refuses_too_few_rows_for_its_controls():
    x = pd.Series([1.0, 2, 3, 4, 5])
    controls = pd.DataFrame({"a": [0.0, 1, 0, 1, 0], "b": [1.0, 1, 0, 0, 1]})
    with pytest.raises(ValueError, match="too few"):
        partial_rank_corr(x, x[::-1].reset_index(drop=True), controls)


def test_rank_corr_and_bonferroni_rho_refuse_too_few_rows():
    x = pd.Series([1.0, 2, 3])
    with pytest.raises(ValueError, match="too few"):
        rank_corr(x, x)
    with pytest.raises(ValueError, match="too few"):
        bonferroni_rho(10, 60, k=57)
    assert rank_corr(pd.Series([1.0, 2, 3, 4]), pd.Series([1.0, 2, 4, 3]))["n"] == 4


def test_bonferroni_rho_allows_for_controls_like_the_partial_intervals():
    assert np.isclose(
        bonferroni_rho(24, 1600, k=55), np.tanh(3.0781 * 1.06 / np.sqrt(1600 - 3 - 55)), atol=1e-4
    )
    assert bonferroni_rho(24, 1600, k=55) > bonferroni_rho(24, 1600)


def test_bonferroni_rho_gets_stricter_with_more_tests_and_looser_with_more_data():
    one = bonferroni_rho(1, 1000)
    assert np.isclose(one, np.tanh(1.959964 * 1.06 / np.sqrt(997)), atol=1e-4)
    assert bonferroni_rho(100, 1000) > one > bonferroni_rho(1, 4000)


def test_relationships_builds_one_row_per_field_and_outcome():
    rng = np.random.default_rng(2)
    t = pd.DataFrame(rng.normal(size=(200, 4)), columns=["f1", "f2", "out", "ctl"])
    got = relationships(t, ["f1", "f2"], {"raw": ("out", []), "kept": ("out", ["ctl"])})
    assert list(got.columns) == ["field", "label", "outcome", "rho", "low", "high", "n"]
    assert len(got) == 4
    raw = got[(got.field == "f1") & (got.outcome == "raw")].iloc[0]
    assert np.isclose(raw["rho"], rank_corr(t["f1"], t["out"])["rho"])


def test_field_gains_measures_the_extra_share_each_field_explains():
    rng = np.random.default_rng(3)
    hosp = pd.DataFrame({"ccn": list("abcdefghij") * 3})
    hosp["ccn"] = hosp["ccn"] + hosp.index.astype(str)
    hosp["p"] = rng.normal(size=30)
    hosp["useful"] = rng.normal(size=30)
    hosp["useless"] = rng.normal(size=30)
    hosp.loc[0, "useless"] = np.nan
    hosp["h"] = hosp["p"] + hosp["useful"]
    rows = hosp.loc[hosp.index.repeat(3), ["ccn", "h"]].rename(columns={"h": "pay_gap"})
    g = hosp.pipe(field_gains, rows, ["useful", "useless"], ["p"]).set_index("field")
    assert list(g.columns) == ["label", "hospitals", "cms_only", "with_field", "gain"]
    assert g.loc["useful", "gain"] > 0.3 and abs(g.loc["useless", "gain"]) < 0.1
    assert g.loc["useless", "hospitals"] == 29


def test_binned_means_puts_equal_numbers_in_each_bin_with_an_interval():
    x = pd.Series(np.arange(100.0))
    y = pd.Series(np.r_[np.zeros(50), np.ones(50)])
    b = binned_means(x, y, bins=4)
    assert list(b.columns) == ["x", "mean", "low", "high", "n"]
    assert b["n"].tolist() == [25, 25, 25, 25]
    assert b["mean"].tolist() == [0, 0, 1, 1]
    assert (b["low"] <= b["mean"]).all() and (b["high"] >= b["mean"]).all()
    assert np.isclose(b["x"].iloc[0], 12)


# ---------------------------------------------------------------- charts


def _texts(ax):
    return " ".join(t.get_text() for t in ax.texts)


def test_ratio_axis_shows_log_ratios_as_plain_ratios():
    _, ax = plt.subplots()
    ax.plot([np.log(0.8), np.log(1.25)], [0, 1])
    ratio_axis(ax, "x")
    fmt = ax.xaxis.get_major_formatter()
    assert fmt(np.log(1.25), 0) == "1.25" and fmt(0.0, 0) == "1.00"
    ratio_axis(ax, "y")
    assert ax.yaxis.get_major_formatter()(np.log(0.8), 0) == "0.80"


def test_plot_coverage_draws_two_bars_per_field_and_labels_the_share():
    cov = pd.DataFrame(
        {"analysis": [1.0, 0.5], "all": [0.9, 0.4]}, index=["Average age", "Black patients"]
    )
    _, ax = plt.subplots()
    plot_coverage(cov, ax)
    assert len(ax.patches) == 4
    assert "50%" in _texts(ax) and "100%" not in _texts(ax)  # only bars below 100% are labelled
    assert ax.get_legend() is not None
    assert [t.get_text() for t in ax.get_yticklabels()] == ["Average age", "Black patients"]


def test_plot_histogram_marks_the_median_and_the_middle_80_per_cent():
    _, ax = plt.subplots()
    plot_histogram(pd.Series(np.arange(101.0)), ax, "Average age (years)", "{:.0f}")
    text = _texts(ax)
    assert "Median 50" in text and "P10 10" in text and "P90 90" in text
    assert ax.get_xlabel() == "Average age (years)"
    assert "hospitals" in ax.get_ylabel().lower()


def test_plot_ranges_draws_one_row_per_field_and_shows_the_cap():
    d = describe_fields(
        pd.DataFrame({"a": [0.1, 0.2, 0.3, 0.75], "b": [0.5, 0.6, 0.7, 0.75]}), ["a", "b"]
    )
    _, ax = plt.subplots()
    plot_ranges(d, ax, cap=0.75)
    assert [t.get_text() for t in ax.get_yticklabels()] == ["a", "b"]
    assert "75% cap" in _texts(ax)
    assert ax.get_legend() is not None
    assert ax.xaxis.get_major_formatter()(0.25, 0) == "25%"
    _, ax2 = plt.subplots()
    plot_ranges(d, ax2)
    assert "cap" not in _texts(ax2)


def test_plot_dumbbell_links_before_and_after_and_shades_the_noise_band():
    t = pd.DataFrame(
        {"label": ["x", "y"], "before": [0.5, -0.3], "after": [0.05, -0.25]}
    ).set_index("label")
    _, ax = plt.subplots()
    plot_dumbbell(t, ax, "before", "after", cut=0.1, names=("Raw", "After CMS"))
    assert [t.get_text() for t in ax.get_yticklabels()] == ["x", "y"]
    legend = [t.get_text() for t in ax.get_legend().get_texts()]
    assert legend[:2] == ["Raw", "After CMS"]
    assert "0.10" in legend[2]  # the chance band is explained in the legend
    assert ax.get_xlim()[0] <= -0.5 and ax.get_xlim()[1] >= 0.5


def test_plot_effects_draws_a_dot_and_whisker_per_field():
    t = pd.DataFrame(
        {"rho": [0.2, -0.05], "low": [0.15, -0.1], "high": [0.25, 0.0]}, index=["x", "y"]
    )
    _, ax = plt.subplots()
    plot_effects(t, ax, cut=0.08, tests=102)
    assert [t.get_text() for t in ax.get_yticklabels()] == ["x", "y"]
    assert len(ax.lines) >= 2
    legend = " ".join(t.get_text() for t in ax.get_legend().get_texts())
    assert "0.08" in legend and "95%" in legend


def test_plot_binned_draws_the_hospitals_and_the_binned_averages():
    rng = np.random.default_rng(4)
    x = pd.Series(rng.normal(size=300))
    y = pd.Series(0.1 * x + rng.normal(scale=0.1, size=300))
    _, ax = plt.subplots()
    b = plot_binned(x, y, ax, "Risk score", "Payment ratio", bins=5)
    assert len(b) == 5
    assert ax.get_xlabel() == "Risk score" and ax.get_ylabel() == "Payment ratio"
    assert len(ax.collections) >= 2  # hospitals and the interval band
    assert ax.get_legend() is not None
    _, ax2 = plt.subplots()
    plot_binned(x, y, ax2, "Risk score", "Payment ratio", bins=5, ratio=True, percent_x=True)
    assert ax2.yaxis.get_major_formatter()(0.0, 0) == "1.00"
    assert ax2.xaxis.get_major_formatter()(0.25, 0) == "25%"


def test_plot_gains_draws_one_bar_per_field_and_labels_the_largest():
    g = pd.DataFrame({"label": ["a", "b"], "gain": [0.012, -0.001]})
    _, ax = plt.subplots()
    plot_gains(g, ax)
    assert len(ax.patches) == 2
    assert "+1.2" in _texts(ax)
    assert "percentage points" in ax.get_xlabel()


def test_plot_budget_stacks_the_parts_to_100_per_cent_and_names_each():
    parts = {"CMS factors": 0.592, "Patient fields": 0.03, "Rest": 0.378}
    _, ax = plt.subplots()
    plot_budget(parts, ax)
    widths = [p.get_width() for p in ax.patches]
    assert np.isclose(sum(widths), 1.0)
    text = _texts(ax)
    assert "59.2%" in text and "3.0%" in text
    with pytest.raises(ValueError):
        plot_budget({"a": 0.5}, ax)


def test_headline_and_panel_put_the_finding_top_left():
    fig, (ax, _) = plt.subplots(1, 2)
    headline(fig, "Finding in words")
    panel(ax, "A. One panel")
    assert fig._suptitle.get_text() == "Finding in words"
    assert fig._suptitle.get_ha() == "left"
    assert ax.get_title(loc="left") == "A. One panel"


def test_note_writes_a_boxed_annotation_with_an_arrow_or_without():
    _, ax = plt.subplots()
    note(ax, "Key number", (0.5, 0.5), (0.8, 0.8))
    note(ax, "No arrow", (0.2, 0.2))
    texts = [t.get_text() for t in ax.texts]
    assert texts == ["Key number", "No arrow"]
    assert ax.texts[0].arrow_patch is not None and ax.texts[1].arrow_patch is None


def test_plot_binned_can_show_a_percentage_y_axis():
    x = pd.Series(np.arange(50.0))
    _, ax = plt.subplots()
    plot_binned(x, x / 100, ax, "x", "y", bins=5, percent_y=True)
    assert ax.yaxis.get_major_formatter()(0.25, 0) == "25%"


def test_plot_binned_keeps_extreme_hospitals_from_squashing_the_chart_and_says_so():
    x = pd.Series(np.arange(1000.0))
    y = pd.Series(np.r_[np.zeros(998), [50.0, -50.0]])
    _, ax = plt.subplots()
    plot_binned(x, y, ax, "x", "y", bins=5)
    low, high = ax.get_ylim()
    assert high < 50 and low > -50
    assert "2 hospitals beyond the chart's edges" in _texts(ax)
    _, ax2 = plt.subplots()
    plot_binned(x, pd.Series(np.zeros(1000)), ax2, "x", "y", bins=5)
    assert "beyond" not in _texts(ax2)


def test_range_effect_and_dumbbell_charts_take_an_axis_label():
    d = describe_fields(pd.DataFrame({"a": [0.1, 0.2, 0.3]}), ["a"])
    _, ax = plt.subplots()
    plot_ranges(d, ax, xlabel="Share of patients")
    assert ax.get_xlabel() == "Share of patients"
    t = pd.DataFrame({"rho": [0.2], "low": [0.1], "high": [0.3]}, index=["x"])
    _, ax2 = plt.subplots()
    plot_effects(t, ax2, cut=0.08, xlabel="Rank correlation", tests=102)
    assert ax2.get_xlabel() == "Rank correlation"
    t2 = pd.DataFrame({"b": [0.3], "a": [0.1]}, index=["x"])
    _, ax3 = plt.subplots()
    plot_dumbbell(t2, ax3, "b", "a", 0.1, ("B", "A"), xlabel="Rank correlation (ρ)")
    assert ax3.get_xlabel() == "Rank correlation (ρ)"


def test_plot_binned_says_one_hospital_not_one_hospitals():
    x = pd.Series(np.arange(1000.0))
    y = pd.Series(np.r_[np.zeros(999), [50.0]])
    _, ax = plt.subplots()
    plot_binned(x, y, ax, "x", "y", bins=5)
    assert "1 hospital beyond" in _texts(ax)


def test_plot_histogram_writes_tick_labels_in_the_same_format():
    _, ax = plt.subplots()
    plot_histogram(pd.Series([500.0, 1500, 2500]), ax, "Patients", "{:,.0f}")
    assert ax.xaxis.get_major_formatter()(1000, 0) == "1,000"


def test_ratio_axis_puts_ticks_at_round_ratios_inside_the_range():
    _, ax = plt.subplots()
    ax.plot([0, 1], [np.log(0.85), np.log(1.3)])
    ratio_axis(ax, "y")
    ticks = np.round(np.exp(ax.get_yticks()), 2).tolist()
    assert ticks == [0.9, 1.0, 1.1, 1.25]


# ---------------------------------------------------------------- review fixes (round 2)


def test_signed_uses_a_true_minus_sign():
    assert signed(-0.237) == "\u22120.24"
    assert signed(0.15) == "0.15" and signed(0.15, plus=True) == "+0.15"
    assert signed(-0.1047, 1) == "\u22120.1"


def test_corner_note_sits_in_a_corner_of_the_panel():
    _, ax = plt.subplots()
    corner_note(ax, "rho", "lower right")
    corner_note(ax, "top", "upper left")
    a, b = ax.texts
    assert a.get_position() == (0.98, 0.04) and a.get_ha() == "right"
    assert b.get_position() == (0.02, 0.96) and b.get_ha() == "left"


def test_plot_coverage_can_draw_the_threshold_used_later():
    cov = pd.DataFrame({"analysis": [1.0, 0.5], "all": [0.9, 0.4]}, index=["a", "b"])
    _, ax = plt.subplots()
    plot_coverage(cov, ax, threshold=0.80)
    assert "80%" in _texts(ax)
    assert "Coverage rule (80%, our choice)" in _texts(ax)
    assert ax.patches[2].get_facecolor()[:3] != ax.patches[0].get_facecolor()[:3]


def test_plot_histogram_can_put_the_box_on_the_left_and_use_a_log_scale():
    _, ax = plt.subplots()
    plot_histogram(
        pd.Series([300.0, 900, 2000, 5000, 15000]), ax, "Patients", "{:,.0f}", box="left", log=True
    )
    assert ax.get_xscale() == "log"
    assert ax.texts[0].get_position()[0] == 0.02 and ax.texts[0].get_ha() == "left"
    assert ax.xaxis.get_major_formatter()(2000, 0) == "2,000"
    assert 1000 in ax.get_xticks()


def test_plot_ranges_groups_rows_mutes_some_and_writes_notes_in_place_of_marks():
    t = pd.DataFrame({"a": [0.1, 0.2, 0.3], "b": [0.4, 0.5, 0.6], "c": [0.75, 0.75, 0.75]})
    d = describe_fields(t, ["a", "b", "c"])
    _, ax = plt.subplots()
    plot_ranges(
        d,
        ax,
        cap=0.75,
        groups=["G1", "G1", "G2"],
        muted=["b"],
        row_notes={"c": "3 of 3 at the cap"},
    )
    text = _texts(ax)
    assert "G1" in text and "G2" in text and "3 of 3 at the cap" in text
    separators = [ln for ln in ax.lines if ln.get_gid() == "separator"]
    assert len(separators) == 1
    labels = {t.get_text(): t for t in ax.get_yticklabels()}
    assert labels["b"].get_color() != labels["a"].get_color()
    medians = next(ln for ln in ax.lines if ln.get_gid() == "median")
    assert len(medians.get_xdata()) == 2  # no median mark for the noted row


def test_plot_dumbbell_draws_an_arrow_per_row_fixed_limits_and_moderate_guides():
    t = pd.DataFrame({"b": [0.3, -0.2], "a": [0.1, 0.05]}, index=["x", "y"])
    _, ax = plt.subplots()
    plot_dumbbell(t, ax, "b", "a", 0.08, ("B", "A"), lim=0.55, guides=0.3)
    arrows = [t for t in ax.texts if getattr(t, "arrow_patch", None) is not None]
    assert len(arrows) == 2
    assert ax.get_xlim() == (-0.55, 0.55)
    assert "moderate" in _texts(ax)


def test_plot_effects_takes_fixed_limits_and_moderate_guides():
    t = pd.DataFrame({"rho": [0.1], "low": [0.05], "high": [0.15]}, index=["x"])
    _, ax = plt.subplots()
    plot_effects(t, ax, 0.08, lim=0.55, guides=0.3, tests=102)
    assert ax.get_xlim() == (-0.55, 0.55) and "moderate" in _texts(ax)


def test_plot_effects_names_the_number_of_tests_in_the_chance_band():
    t = pd.DataFrame({"rho": [0.1], "low": [0.05], "high": [0.15]}, index=["x"])
    _, ax = plt.subplots()
    plot_effects(t, ax, 0.08, tests=24)
    legend = " ".join(x.get_text() for x in ax.get_legend().get_texts())
    assert "after 24 tests" in legend and "102" not in legend
    with pytest.raises(TypeError):
        plot_effects(t, ax, 0.08)  # the number of tests must be given: no silent default


def test_plot_effects_can_name_what_the_dots_are():
    t = pd.DataFrame({"rho": [0.1], "low": [0.05], "high": [0.15]}, index=["x"])
    _, ax = plt.subplots()
    plot_effects(t, ax, 0.08, tests=24, what="Rank or partial rank correlation")
    legend = " ".join(x.get_text() for x in ax.get_legend().get_texts())
    assert "Rank or partial rank correlation, with its ordinary 95% interval" in legend
    _, ax = plt.subplots()
    plot_effects(t, ax, 0.08, tests=24)
    assert "Rank correlation, with" in " ".join(x.get_text() for x in ax.get_legend().get_texts())


def test_plot_binned_takes_shared_limits_five_point_ticks_and_can_skip_the_legend():
    x = pd.Series(np.arange(200.0))
    _, ax = plt.subplots()
    plot_binned(x, x / 1000, ax, "x", "y", bins=5, percent_y=True, legend=False, ylim=(0, 0.2))
    assert ax.get_legend() is None
    assert ax.get_ylim() == (0, 0.2)
    ticks = ax.get_yticks()
    assert np.allclose(np.round(ticks / 0.05), ticks / 0.05)


def test_plot_gains_uses_orange_for_gains_and_marks_the_gap_for_scale():
    g = pd.DataFrame({"label": ["a", "b"], "gain": [0.012, -0.001]})
    _, ax = plt.subplots()
    plot_gains(g, ax, gap=0.174)
    assert ax.patches[0].get_facecolor()[:3] != ax.patches[1].get_facecolor()[:3]
    assert "17.4" in _texts(ax) and ax.get_xlim()[1] >= 17.4


def test_plot_budget_has_no_legend_and_can_mark_a_bracket_and_the_ceiling():
    parts = {"CMS": 0.592, "Patients": 0.028, "Other": 0.146, "Within": 0.234}
    _, ax = plt.subplots()
    plot_budget(parts, ax, bracket=(0.592, 0.766, "17.4-point gap"), ceiling=(0.766, "Ceiling"))
    assert ax.get_legend() is None
    assert "17.4-point gap" in _texts(ax) and "Ceiling" in _texts(ax)
    assert ax.patches[2].get_hatch()


def test_plot_binned_can_put_its_legend_in_another_corner():
    x = pd.Series(np.arange(100.0))
    _, ax = plt.subplots()
    plot_binned(x, x, ax, "x", "y", bins=5, legend_loc="lower left")
    assert ax.get_legend()._loc == 3  # matplotlib's code for "lower left"


def test_moderate_guide_labels_sit_at_the_bottom_so_notes_at_the_top_stay_clear():
    t = pd.DataFrame({"rho": [0.1], "low": [0.05], "high": [0.15]}, index=["x"])
    _, ax = plt.subplots()
    plot_effects(t, ax, 0.08, lim=0.55, guides=0.3, tests=102)
    labels = [t for t in ax.texts if "moderate" in t.get_text()]
    assert len(labels) == 2 and all(t.get_position()[1] < 0.1 for t in labels)


def test_plot_binned_writes_the_hidden_count_top_left_away_from_a_bottom_legend():
    x = pd.Series(np.arange(1000.0))
    y = pd.Series(np.r_[np.zeros(998), [50.0, -50.0]])
    _, ax = plt.subplots()
    plot_binned(x, y, ax, "x", "y", bins=5, legend_loc="lower left")
    hidden = next(t for t in ax.texts if "beyond" in t.get_text())
    assert hidden.get_position() == (0.01, 0.96) and hidden.get_va() == "top"


def test_plot_binned_hidden_count_can_be_placed_anywhere():
    x = pd.Series(np.arange(1000.0))
    y = pd.Series(np.r_[np.zeros(998), [50.0, -50.0]])
    _, ax = plt.subplots()
    plot_binned(x, y, ax, "x", "y", bins=5, hidden_at=(0.98, 0.8, "right"))
    hidden = next(t for t in ax.texts if "beyond" in t.get_text())
    assert hidden.get_position() == (0.98, 0.8) and hidden.get_ha() == "right"


def test_plot_coverage_writes_the_threshold_label_above_the_bars():
    cov = pd.DataFrame({"analysis": [1.0, 0.5], "all": [0.9, 0.4]}, index=["a", "b"])
    _, ax = plt.subplots()
    plot_coverage(cov, ax, threshold=0.80)
    lab = next(t for t in ax.texts if "80%" in t.get_text())
    assert lab.get_position()[1] < -0.5 and lab.get_ha() == "left"


def test_log_histogram_ticks_are_far_enough_apart_for_their_labels():
    _, ax = plt.subplots()
    plot_histogram(pd.Series([300.0, 900, 2000, 5000, 21000]), ax, "P", "{:,.0f}", log=True)
    ticks = np.array(ax.get_xticks())
    assert (np.diff(np.log10(ticks)) >= 0.45).all()
