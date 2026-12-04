"""Patient characteristics of each hospital and how they relate to payments (notebook 06).

The by-Provider file gives one row per hospital with averages, counts and shares that describe
its Medicare patients. This module loads the named patient columns (never `SELECT *`), turns
published counts into shares of the hospital's patients (blanks stay blank: CMS [Centers for
Medicare & Medicaid Services] hides counts below 11, and nothing here works them out), and
provides the simple measures and charts the notebook uses. Each chart draws on an axis you pass in.
"""

from statistics import NormalDist

import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, MultipleLocator, PercentFormatter

from hospital_analysis import cms_factors as cf

# Colours. Blue (4.1:1 on white) is the main series and, in section 3e, only the CMS factors.
# Orange is the darker step of the palette's orange (3.9:1), so it passes the 3:1 guide for
# meaningful marks; it means "what the patient fields add" and, in section 2, the 75% cap.
# Meaningful greys are at least 3.4:1; the pale tints are only for decoration and context.
BLUE, ORANGE = "#257de0", "#d9591b"
PALE_BLUE, GREY, LIGHT_GREY = "#9dc8f7", "#8a8a8a", "#c2c2c2"
DARK_GREY, FAINT = "#767676", "#d9d9d9"
INK, INK_2, GRID = "#191919", "#666666", "#e7e7e7"
MINUS = "\u2212"

HIGH = np.log(1.5)  # a row is flagged at an adjusted ratio of 1.5 or more, or 1/1.5 or less
CAP = 0.75  # CMS top-codes condition shares: 0.75 means 75 per cent or more
Z95 = NormalDist().inv_cdf(0.975)
FIELLER = 1.06  # widens the Fisher interval for rank correlations (Fieller, Hartley and Pearson)

# column -> (plain label, group). Count columns are shown as shares, so they end in _Shr here.
FIELDS = {
    "Tot_Benes": ("Medicare patients (people)", "Size"),
    "Bene_Avg_Age": ("Average age", "Age"),
    "Bene_Age_LT_65_Shr": ("Under 65 (mostly disability)", "Age"),
    "Bene_Age_65_74_Shr": ("Aged 65 to 74", "Age"),
    "Bene_Age_75_84_Shr": ("Aged 75 to 84", "Age"),
    "Bene_Age_GT_84_Shr": ("Aged 85 and over", "Age"),
    "Bene_Feml_Shr": ("Female", "Sex"),
    "Bene_Male_Shr": ("Male", "Sex"),
    "Bene_Race_Wht_Shr": ("White (non-Hispanic)", "Race and ethnicity"),
    "Bene_Race_Black_Shr": ("Black", "Race and ethnicity"),
    "Bene_Race_API_Shr": ("Asian or Pacific Islander", "Race and ethnicity"),
    "Bene_Race_Hspnc_Shr": ("Hispanic", "Race and ethnicity"),
    "Bene_Race_NatInd_Shr": ("American Indian or Alaska Native", "Race and ethnicity"),
    "Bene_Race_Othr_Shr": ("Other race", "Race and ethnicity"),
    "Bene_Dual_Shr": ("Also on Medicaid (dual-eligible)", "Medicaid"),
    "Bene_Ndual_Shr": ("Medicare only", "Medicaid"),
    "Bene_CC_BH_ADHD_OthCD_V1_Pct": ("Attention deficit and conduct disorders", "Behavioural"),
    "Bene_CC_BH_Alcohol_Drug_V1_Pct": ("Alcohol or drug use disorder", "Behavioural"),
    "Bene_CC_BH_Tobacco_V1_Pct": ("Tobacco use disorder", "Behavioural"),
    "Bene_CC_BH_Alz_NonAlzdem_V2_Pct": ("Alzheimer's or other dementia", "Behavioural"),
    "Bene_CC_BH_Anxiety_V1_Pct": ("Anxiety disorders", "Behavioural"),
    "Bene_CC_BH_Bipolar_V1_Pct": ("Bipolar disorder", "Behavioural"),
    "Bene_CC_BH_Mood_V2_Pct": ("Depression, bipolar or other mood disorder", "Behavioural"),
    "Bene_CC_BH_Depress_V1_Pct": ("Major depressive disorder", "Behavioural"),
    "Bene_CC_BH_PD_V1_Pct": ("Personality disorders", "Behavioural"),
    "Bene_CC_BH_PTSD_V1_Pct": ("Post-traumatic stress disorder", "Behavioural"),
    "Bene_CC_BH_Schizo_OthPsy_V1_Pct": ("Schizophrenia or other psychosis", "Behavioural"),
    "Bene_CC_PH_Asthma_V2_Pct": ("Asthma", "Physical"),
    "Bene_CC_PH_Afib_V2_Pct": ("Atrial fibrillation (irregular heartbeat)", "Physical"),
    "Bene_CC_PH_Cancer6_V2_Pct": ("Cancer (six common types)", "Physical"),
    "Bene_CC_PH_CKD_V2_Pct": ("Chronic kidney disease", "Physical"),
    "Bene_CC_PH_COPD_V2_Pct": ("Chronic obstructive lung disease", "Physical"),
    "Bene_CC_PH_Diabetes_V2_Pct": ("Diabetes", "Physical"),
    "Bene_CC_PH_HF_NonIHD_V2_Pct": ("Heart failure", "Physical"),
    "Bene_CC_PH_Hyperlipidemia_V2_Pct": ("High cholesterol (hyperlipidaemia)", "Physical"),
    "Bene_CC_PH_Hypertension_V2_Pct": ("High blood pressure (hypertension)", "Physical"),
    "Bene_CC_PH_IschemicHeart_V2_Pct": ("Ischaemic (coronary) heart disease", "Physical"),
    "Bene_CC_PH_Osteoporosis_V2_Pct": ("Osteoporosis", "Physical"),
    "Bene_CC_PH_Parkinson_V2_Pct": ("Parkinson's disease", "Physical"),
    "Bene_CC_PH_Arthritis_V2_Pct": ("Rheumatoid or osteoarthritis", "Physical"),
    "Bene_CC_PH_Stroke_TIA_V2_Pct": ("Stroke or mini-stroke", "Physical"),
    "Bene_Avg_Risk_Scre": ("Average risk score", "Risk score"),
}
CONDITION_COLUMNS = [c for c in FIELDS if c.startswith("Bene_CC_")]
COUNT_COLUMNS = [c.replace("_Shr", "_Cnt") for c in FIELDS if c.endswith("_Shr")]
SELECT_COLUMNS = [
    "Rndrng_Prvdr_CCN",
    "Tot_Benes",
    "Bene_Avg_Age",
    *COUNT_COLUMNS,
    *CONDITION_COLUMNS,
    "Bene_Avg_Risk_Scre",
]

# Impact File columns read for the CMS policy factors (the Name column is never read).
IMPACT_COLUMNS = {
    "Provider Number": "ccn",
    "FY 2025 Wage Index": "wage_index",
    "TCHOP": "ime",
    "DSHOPP": "dsh",
    "Cost of Living Adjustment": "cola",
} | cf.RURAL_COLUMNS
_IMPACT_TEXT = ("ccn", "ptype", "mdh")


def label(column):
    """The plain-English label for a field (or the column name if it isn't a known field)."""
    return FIELDS.get(column, (column,))[0]


def load_patient_fields(con, table="inpatient_provider"):
    """Read the hospital identifier and the named patient columns from the by-Provider table."""
    cols = ", ".join(["Rndrng_Prvdr_CCN AS ccn", *SELECT_COLUMNS[1:]])
    return con.sql(f"SELECT {cols} FROM {table}").df()


def to_shares(raw):
    """Turn each published count into a share of the hospital's patients. Blanks stay blank."""
    out = raw.copy()
    for col in [c for c in raw.columns if c.endswith("_Cnt")]:
        out[col] = raw[col] / raw["Tot_Benes"]
    return out.rename(columns=lambda c: c.replace("_Cnt", "_Shr"))


def read_policy_factors(path):
    """Read the CMS policy factors and the three rural-rule columns from an IPPS Impact File
    TXT, by column name. Provider type and the MDH flag stay text; the rest are numbers."""
    d = pd.read_csv(
        path,
        sep="\t",
        skiprows=1,
        usecols=list(IMPACT_COLUMNS),
        dtype=str,
        encoding="latin-1",
        keep_default_na=False,
    ).rename(columns=IMPACT_COLUMNS)
    d = d[list(IMPACT_COLUMNS.values())]
    for col in _IMPACT_TEXT:
        d[col] = d[col].str.strip()
    d = d[d["ccn"] != ""].reset_index(drop=True)
    for col in [c for c in d.columns if c not in _IMPACT_TEXT]:
        d[col] = pd.to_numeric(d[col].str.strip().replace("", np.nan), errors="coerce")
    return d


def policy_design(factors):
    """The seven terms of the CMS-expected level: the four policy terms in logs (blank add-on =
    none) and the three rural payment rules from cms_factors (added on 3 December 2026)."""
    policy = pd.DataFrame(
        {
            "Wage index": np.log(factors["wage_index"]),
            "Teaching add-on (IME)": np.log1p(factors["ime"].fillna(0)),
            "Low-income add-on (DSH)": np.log1p(factors["dsh"].fillna(0)),
            "Cost of living (Alaska, Hawaii)": np.log(factors["cola"]),
        },
        index=factors.index,
    )
    return policy.join(cf.rural_terms(factors["ptype"], factors["mdh"], factors["lv"]))


def hospital_outcomes(rows, high=HIGH):
    """Per hospital: mean log payment ratio (h), number of rows, and shares of rows flagged."""
    r = rows.assign(
        is_high=rows["pay_left"] >= high,
        is_low=rows["pay_left"] <= -high,
    )
    out = r.groupby("ccn").agg(
        h=("pay_gap", "mean"),
        rows=("pay_gap", "size"),
        high_share=("is_high", "mean"),
        low_share=("is_low", "mean"),
        median_n=("n", "median"),
    )
    out["flag_share"] = out["high_share"] + out["low_share"]
    return out.reset_index()


def _design(X):
    X = np.asarray(X, dtype=float)
    return np.column_stack([np.ones(len(X)), X.reshape(len(X), -1)])


def fit_ols(y, X):
    """Least squares with an intercept. Returns (coefficients, fitted values)."""
    A = _design(X)
    coef, *_ = np.linalg.lstsq(A, np.asarray(y, dtype=float), rcond=None)
    return coef, A @ coef


def cv_fitted(y, X, folds=10, seed=2024):
    """Out-of-fold fitted values: each hospital is predicted by a fit that didn't see it."""
    y = np.asarray(y, dtype=float)
    A = _design(X)
    idx = np.random.default_rng(seed).permutation(len(y))
    pred = np.empty(len(y))
    for f in range(folds):
        test = idx[f::folds]
        train = np.setdiff1d(idx, test)
        coef, *_ = np.linalg.lstsq(A[train], y[train], rcond=None)
        pred[test] = A[test] @ coef
    return pred


def row_share_explained(rows, fitted_by_ccn):
    """Share of the row-level spread in pay_gap explained when every row gets its hospital's fit."""
    r = rows[rows["ccn"].isin(fitted_by_ccn.index)]
    resid = r["pay_gap"] - r["ccn"].map(fitted_by_ccn)
    return float(1 - resid.var(ddof=0) / r["pay_gap"].var(ddof=0))


def between_share(rows):
    """Share of row-level spread that is between hospitals: the ceiling for any hospital-level fit."""
    means = rows.groupby("ccn")["pay_gap"].transform("mean")
    return float(means.var(ddof=0) / rows["pay_gap"].var(ddof=0))


def describe_fields(table, fields, cap=CAP):
    """Count, blanks, zeros, values at the cap and the spread of each field across hospitals."""
    out = []
    for f in fields:
        s = table[f]
        v = s.dropna()
        is_share = v.max() <= 1
        q = v.quantile([0.1, 0.25, 0.5, 0.75, 0.9])
        out.append(
            {
                "label": label(f),
                "hospitals with a value": int(v.size),
                "blank (hidden)": int(s.isna().sum()),
                "exactly 0": int((v == 0).sum()),
                "at the 75% cap": int((v == cap).sum()) if is_share else 0,
                "min": v.min(),
                "P10": q[0.1],
                "P25": q[0.25],
                "median": q[0.5],
                "mean": v.mean(),
                "P75": q[0.75],
                "P90": q[0.9],
                "max": v.max(),
            }
        )
    return pd.DataFrame(out, index=list(fields))


def _enough_rows(n, k=0):
    """Stop with a clear error when there are too few rows for the number of controls."""
    if n - 3 - k <= 0:
        raise ValueError(f"too few rows ({n}) for {k} controls")


def _interval(rho, n, k=0):
    _enough_rows(n, k)
    half = Z95 * FIELLER / np.sqrt(n - 3 - k)
    z = np.arctanh(np.clip(rho, -0.999999, 0.999999))
    return float(np.tanh(z - half)), float(np.tanh(z + half))


def rank_corr(x, y):
    """Spearman rank correlation with a 95 per cent interval; pairs with a blank are dropped."""
    d = pd.DataFrame({"x": x, "y": y}).dropna().rank()
    _enough_rows(len(d))
    rho = float(np.corrcoef(d["x"], d["y"])[0, 1])
    low, high = _interval(rho, len(d))
    return {"rho": rho, "low": low, "high": high, "n": len(d)}


def partial_rank_corr(x, y, controls):
    """Rank correlation of x and y after removing what the controls' ranks explain in each.

    Everything is ranked first; a straight-line fit on the controls' ranks is removed from the
    ranks of x and y; the ordinary correlation of what is left is the partial rho. Rows with a
    blank anywhere are dropped."""
    d = pd.concat([x.rename("x"), y.rename("y"), controls], axis=1).dropna().rank()
    C = d.drop(columns=["x", "y"])
    _enough_rows(len(d), C.shape[1])
    rx = d["x"] - fit_ols(d["x"], C)[1]
    ry = d["y"] - fit_ols(d["y"], C)[1]
    rho = float(np.corrcoef(rx, ry)[0, 1])
    low, high = _interval(rho, len(d), C.shape[1])
    return {"rho": rho, "low": low, "high": high, "n": len(d)}


def bonferroni_rho(n_tests, n, alpha=0.05, k=0):
    """Smallest rank correlation that is still 'not chance' after n_tests tests (Bonferroni);
    k is the number of controls, as in the partial rank correlation's interval."""
    _enough_rows(n, k)
    z = NormalDist().inv_cdf(1 - alpha / (2 * n_tests))
    return float(np.tanh(z * FIELLER / np.sqrt(n - 3 - k)))


def relationships(table, fields, outcomes):
    """Rank correlation of each field with each outcome; outcomes = {name: (column, controls)}."""
    out = []
    for f in fields:
        for name, (col, controls) in outcomes.items():
            if controls:
                r = partial_rank_corr(table[f], table[col], table[controls])
            else:
                r = rank_corr(table[f], table[col])
            out.append({"field": f, "label": label(f), "outcome": name, **r})
    return pd.DataFrame(out, columns=["field", "label", "outcome", "rho", "low", "high", "n"])


def field_gains(hosp, rows, fields, design_cols):
    """Extra share of row-level spread explained when one field is added to the CMS factors.

    Each field is compared on the hospitals that have a value for it, so a blank never helps.
    """
    out = []
    for f in fields:
        ok = hosp[f].notna()
        h = hosp[ok]
        ccn = h["ccn"].to_numpy()
        base_fit = fit_ols(h["h"], h[design_cols])[1]
        with_fit = fit_ols(h["h"], h[[*design_cols, f]])[1]
        cms_only = row_share_explained(rows, pd.Series(base_fit, index=ccn))
        with_field = row_share_explained(rows, pd.Series(with_fit, index=ccn))
        out.append(
            {
                "field": f,
                "label": label(f),
                "hospitals": int(ok.sum()),
                "cms_only": cms_only,
                "with_field": with_field,
                "gain": with_field - cms_only,
            }
        )
    return pd.DataFrame(out)


def binned_means(x, y, bins=10):
    """Split hospitals into equal-sized bins of x; mean y per bin with a 95 per cent interval."""
    d = pd.DataFrame({"x": x, "y": y}).dropna()
    d["bin"] = pd.qcut(d["x"].rank(method="first"), bins, labels=False)
    g = d.groupby("bin")
    mean = g["y"].mean()
    se = g["y"].std(ddof=1) / np.sqrt(g.size())
    return pd.DataFrame(
        {
            "x": g["x"].median(),
            "mean": mean,
            "low": mean - Z95 * se,
            "high": mean + Z95 * se,
            "n": g.size(),
        }
    ).reset_index(drop=True)


# ---------------------------------------------------------------------------------- charts


def signed(x, places=2, plus=False):
    """A number with a true minus sign (−0.24), and a plus sign if asked (+0.15)."""
    text = f"{x:+.{places}f}" if plus else f"{x:.{places}f}"
    return text.replace("-", MINUS)


def _quiet(ax, grid="x"):
    """Recessive chrome: no box, hairline grey axes, a light grid on one axis."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(LIGHT_GREY)
    ax.tick_params(colors=INK_2, labelcolor=INK)
    ax.grid(axis=grid, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


NICE_RATIOS = [0.25, 0.33, 0.5, 0.67, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 2, 3, 4]


def ratio_axis(ax, which="y"):
    """Show a log-ratio axis as plain ratios (0 -> 1.00), with ticks at round ratios in range."""
    axis = ax.yaxis if which == "y" else ax.xaxis
    low, high = ax.get_ylim() if which == "y" else ax.get_xlim()
    ticks = [np.log(r) for r in NICE_RATIOS if low <= np.log(r) <= high]
    axis.set_major_locator(FixedLocator(ticks))
    axis.set_major_formatter(FuncFormatter(lambda v, _: f"{np.exp(v):.2f}"))


def _rows(ax, labels, positions=None):
    """Put one labelled row per item, first item at the top."""
    positions = list(range(len(labels))) if positions is None else list(positions)
    ax.set_yticks(positions, labels)
    ax.set_ylim(max(positions) + 0.6, min(positions) - 0.6)


def _box():
    return {"facecolor": "white", "edgecolor": LIGHT_GREY, "pad": 3}


def corner_note(ax, text, loc="lower right"):
    """A boxed note in a corner of the panel (axes coordinates, so it never covers the middle)."""
    x = 0.98 if "right" in loc else 0.02
    y = 0.04 if "lower" in loc else 0.96
    ax.text(
        x,
        y,
        text,
        transform=ax.transAxes,
        ha="right" if x > 0.5 else "left",
        va="bottom" if y < 0.5 else "top",
        fontsize=9,
        color=INK,
        bbox=_box(),
    )


def _moderate_guides(ax, guides):
    """Faint vertical lines at ±guides, labelled at the bottom of the plot."""
    for x in (-guides, guides):
        ax.axvline(x, color=GREY, linestyle=(0, (4, 3)), linewidth=0.9, zorder=0)
        ax.text(
            x,
            0.005,
            f" moderate ({signed(x, 1)})",
            transform=ax.get_xaxis_transform(),
            ha="left",
            va="bottom",
            fontsize=8,
            color=INK_2,
        )


def plot_coverage(cov, ax, threshold=None):
    """Share of hospitals with a published value: analysis hospitals and all hospitals."""
    y = np.arange(len(cov))
    ax.barh(y - 0.2, cov["analysis"], height=0.38, color=BLUE, label="The 2,160 analysis hospitals")
    ax.barh(y + 0.2, cov["all"], height=0.38, color=GREY, label="All 3,044 hospitals in the file")
    for i, v in enumerate(cov["analysis"]):
        if v < 0.995:
            ax.text(v + 0.01, i - 0.2, f"{v:.0%}", va="center", fontsize=8, color=INK)
    if threshold is not None:
        ax.axvline(threshold, color=INK, linestyle=(0, (4, 3)), linewidth=1)
        ax.text(
            threshold + 0.01,
            -0.65,
            f"Coverage rule ({threshold:.0%}, our choice):\nused in section 3 only if\nthe blue bar reaches this line",
            ha="left",
            va="bottom",
            fontsize=8,
            color=INK,
        )
    _rows(ax, list(cov.index))
    ax.set_xlim(0, 1.12)
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Share of hospitals with a published value (blank = hidden small group)")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.0), ncol=2, frameon=False, fontsize=9)
    _quiet(ax)


LOG_TICKS = [100, 300, 1000, 3000, 10000, 30000]


def plot_histogram(values, ax, xlabel, fmt, bins=40, color=BLUE, box="right", log=False):
    """Histogram of one field across hospitals, with the median and P10 / P90 marked."""
    v = pd.Series(values).dropna()
    if log:
        edges = np.geomspace(v.min(), v.max(), bins + 1)
        ax.hist(v, bins=edges, color=color, edgecolor="white", linewidth=0.5)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([t for t in LOG_TICKS if v.min() <= t <= v.max()]))
        ax.xaxis.set_minor_locator(FixedLocator([]))
    else:
        ax.hist(v, bins=bins, color=color, edgecolor="white", linewidth=0.5)
    p10, med, p90 = v.quantile([0.1, 0.5, 0.9])
    ax.axvline(med, color=INK, linestyle="-", linewidth=1.5)
    for x in (p10, p90):
        ax.axvline(x, color=INK, linestyle=":", linewidth=1.2)
    left = box == "left"
    ax.text(
        0.02 if left else 0.98,
        0.97,
        f"Median {fmt.format(med)} (solid line)\nP10 {fmt.format(p10)} and "
        f"P90 {fmt.format(p90)} (dotted)",
        transform=ax.transAxes,
        ha="left" if left else "right",
        va="top",
        fontsize=8,
        color=INK,
        bbox=_box(),
    )
    ax.set_ylim(0, ax.get_ylim()[1] * 1.3)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: fmt.format(x)))
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Number of hospitals")
    _quiet(ax, "y")


def plot_ranges(
    desc,
    ax,
    cap=None,
    xlabel="Share of the hospital's Medicare patients",
    groups=None,
    muted=(),
    row_notes=None,
):
    """One row per field: the middle 80 per cent (thin), middle half (thick) and median (dot).

    groups: a group name per row; rows are spaced into groups with a separator and a header.
    muted: row labels drawn in grey (for example, fields with too many hidden values).
    row_notes: {row label: text} written in place of the marks (for example, capped fields).
    """
    labels = list(desc["label"])
    row_notes = row_notes or {}
    groups = groups or [""] * len(labels)
    pos, p, starts = [], 0.0, []
    for i, g in enumerate(groups):
        if i > 0 and g != groups[i - 1]:
            p += 0.8
            starts.append((i, p))
        pos.append(p)
        p += 1
    pos = np.array(pos)
    if groups[0]:
        starts.insert(0, (0, 0.0))
    colours = [GREY if lab in muted else BLUE for lab in labels]
    marked = np.array([lab not in row_notes for lab in labels])
    d = desc[marked]
    y = pos[marked]
    c = [col for col, m in zip(colours, marked, strict=True) if m]
    ax.hlines(y, d["min"], d["max"], color=FAINT, linewidth=0.8, zorder=1)
    ax.hlines(y, d["P10"], d["P90"], color=INK_2, linewidth=1.5, zorder=2)
    ax.hlines(y, d["P25"], d["P75"], color=c, linewidth=7, zorder=3)
    ax.plot(
        d["median"],
        y,
        "o",
        color=INK,
        markersize=5,
        markeredgecolor="white",
        zorder=4,
        gid="median",
    )
    ax.plot(d["min"], y, "|", color=DARK_GREY, markersize=8, zorder=2)
    ax.plot(d["max"], y, "|", color=DARK_GREY, markersize=8, zorder=2)
    for lab, text in row_notes.items():
        x = (cap if cap is not None else desc["max"].max()) - 0.01
        ax.text(
            x,
            pos[labels.index(lab)],
            text,
            ha="right",
            va="center",
            fontsize=8.5,
            color=INK,
            bbox=_box(),
            zorder=5,
        )
    _rows(ax, labels, pos)
    for i, (first, at) in enumerate(starts):
        if i > 0:
            ax.axhline(at - 0.9, color=LIGHT_GREY, linewidth=0.8, gid="separator")
        ax.text(
            1.0,
            at - 0.45,
            groups[first],
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            fontsize=8.5,
            color=INK_2,
            fontstyle="italic",
        )
    if starts:
        ax.set_ylim(pos.max() + 0.6, -0.9)
    if cap is not None:
        ax.axvline(cap, color=ORANGE, linestyle="--", linewidth=1.2, zorder=0)
        ax.text(
            cap - 0.01,
            pos.max(),
            "75% cap: CMS shows\n75% or more as 75%",
            color=INK,
            fontsize=8,
            ha="right",
            va="center",
        )
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel(xlabel)
    handles = [
        Line2D(
            [],
            [],
            color=DARK_GREY,
            marker="|",
            linestyle="-",
            markersize=8,
            linewidth=0.8,
            markerfacecolor=DARK_GREY,
            label="Lowest / highest",
        ),
        Line2D([], [], color=INK_2, linewidth=1.5, label="Middle 80% of hospitals (P10–P90)"),
        Line2D([], [], color=BLUE, linewidth=7, label="Middle half (P25–P75)"),
        Line2D([], [], color=INK, marker="o", linestyle="", label="Median hospital"),
    ]
    ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=4,
        frameon=False,
        fontsize=8,
    )
    _quiet(ax)
    for lab in ax.get_yticklabels():  # after _quiet, which sets every label's colour
        if lab.get_text() in muted or lab.get_text() in row_notes:
            lab.set_color(DARK_GREY)


def plot_dumbbell(
    table,
    ax,
    before,
    after,
    cut,
    names,
    xlabel="Rank correlation (ρ, from −1 to +1)",
    lim=None,
    guides=None,
):
    """Each field's rank correlation before (open grey) and after (filled blue), with an arrow."""
    y = np.arange(len(table))
    if lim is None:
        lim = max(0.1, float(np.nanmax(np.abs(table[[before, after]].to_numpy())))) * 1.15
    ax.axvspan(
        -cut,
        cut,
        color=GRID,
        zorder=0,
        label=f"Could be chance: ρ between {signed(-cut)} and {cut:.2f}",
    )
    if guides:
        _moderate_guides(ax, guides)
    for yi, b, a in zip(y, table[before], table[after], strict=True):
        ax.annotate(
            "",
            xy=(a, yi),
            xytext=(b, yi),
            zorder=1,
            arrowprops={
                "arrowstyle": "-|>",
                "color": GREY,
                "linewidth": 1.2,
                "shrinkA": 4,
                "shrinkB": 5,
                "mutation_scale": 9,
            },
        )
    ax.plot(
        table[before],
        y,
        "o",
        markerfacecolor="white",
        markeredgecolor=DARK_GREY,
        markersize=7,
        markeredgewidth=1.5,
        linestyle="",
        label=names[0],
        zorder=2,
    )
    ax.plot(
        table[after],
        y,
        "o",
        color=BLUE,
        markersize=7,
        markeredgecolor="white",
        linestyle="",
        label=names[1],
        zorder=3,
    )
    ax.axvline(0, color=INK_2, linewidth=0.8)
    _rows(ax, list(table.index))
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(xlabel)
    handles, labels = ax.get_legend_handles_labels()
    order = [1, 2, 0]  # before, after, then the band
    ax.legend(
        [handles[i] for i in order],
        [labels[i] for i in order],
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    _quiet(ax)


def plot_effects(
    table,
    ax,
    cut,
    xlabel="Rank correlation (ρ, from −1 to +1)",
    lim=None,
    guides=None,
    *,
    tests,
    what="Rank correlation",
):
    """Each field's rank correlation as a dot with its 95 per cent interval. `tests` (required)
    is the number of tests the chance band (`cut`) allows for; `what` names the dots."""
    y = np.arange(len(table))
    ax.axvspan(
        -cut,
        cut,
        color=GRID,
        zorder=0,
        label=f"Could be chance after {tests} tests: ρ between {signed(-cut)} and {cut:.2f}",
    )
    if guides:
        _moderate_guides(ax, guides)
    err = [table["rho"] - table["low"], table["high"] - table["rho"]]
    ax.errorbar(
        table["rho"],
        y,
        xerr=err,
        fmt="o",
        color=BLUE,
        ecolor=INK_2,
        elinewidth=1.3,
        markersize=6,
        markeredgecolor="white",
        label=f"{what}, with its ordinary 95% interval",
    )
    ax.axvline(0, color=INK_2, linewidth=0.8)
    _rows(ax, list(table.index))
    if lim is None:
        lim = max(0.1, float(np.abs(table[["low", "high"]].to_numpy()).max())) * 1.15
    ax.set_xlim(-lim, lim)
    ax.set_xlabel(xlabel)
    handles, labels = ax.get_legend_handles_labels()
    ax.legend(
        handles[::-1],
        labels[::-1],
        loc="lower left",
        bbox_to_anchor=(0, 1.0),
        ncol=2,
        frameon=False,
        fontsize=9,
    )
    _quiet(ax)


def plot_binned(
    x,
    y,
    ax,
    xlabel,
    ylabel,
    bins=10,
    ratio=False,
    percent_x=False,
    percent_y=False,
    legend=True,
    ylim=None,
    legend_loc="lower left",
    hidden_at=(0.01, 0.96, "left"),
):
    """Every hospital as a faint dot, plus the average in equal-sized bins with its interval.

    Unless ylim is given, the vertical axis covers the middle 99 per cent of hospitals (plus a
    margin), so a handful of extreme hospitals can't squash the chart; the number left beyond the
    edges is written on it.
    """
    ax.scatter(x, y, s=5, color=LIGHT_GREY, alpha=0.5, edgecolor="none", label="One hospital")
    b = binned_means(x, y, bins)
    ax.errorbar(
        b["x"],
        b["mean"],
        yerr=[b["mean"] - b["low"], b["high"] - b["mean"]],
        fmt="-o",
        color=BLUE,
        ecolor=INK_2,
        elinewidth=1.3,
        capsize=3,
        markersize=5,
        linewidth=2,
        label=(
            "Average of each tenth of hospitals, with its 95% interval"
            if bins == 10
            else "Average per bin, with its 95% interval"
        ),
    )
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    v = pd.Series(y).dropna()
    if ylim is None:
        lo, hi = v.quantile([0.005, 0.995])
        pad = 0.08 * (hi - lo) if hi > lo else 1.0
        ylim = (min(lo, b["low"].min()) - pad, max(hi, b["high"].max()) + 3 * pad)
    lo, hi = ylim
    ax.set_ylim(lo, hi)
    hidden = int(((v < lo) | (v > hi)).sum())
    if hidden:
        hx, hy, ha = hidden_at
        ax.text(
            hx,
            hy,
            f"{hidden} hospital{'s' if hidden > 1 else ''} beyond the chart's edges",
            transform=ax.transAxes,
            ha=ha,
            va="top",
            fontsize=8,
            color=INK_2,
        )
    if ratio:
        ax.axhline(0, color=INK_2, linewidth=0.8)
        ratio_axis(ax, "y")
    if percent_x:
        ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if percent_y:
        ax.yaxis.set_major_locator(MultipleLocator(0.05))
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    if legend:
        ax.legend(loc=legend_loc, frameon=True, fontsize=8, framealpha=0.95)
    _quiet(ax, "y")
    return b


def plot_gains(gains, ax, gap=None):
    """Percentage points of row-level spread each field adds to the CMS policy factors."""
    pts = gains["gain"].to_numpy() * 100
    y = np.arange(len(gains))
    ax.barh(y, pts, color=[ORANGE if v > 0 else GREY for v in pts], height=0.7)
    top = int(np.argmax(pts))
    ax.text(pts[top] + 0.1, top, f"+{pts[top]:.1f}", va="center", fontsize=9, color=INK)
    ax.axvline(0, color=INK_2, linewidth=0.8)
    if gap is not None:
        g = gap * 100
        ax.axvline(g, color=INK, linestyle=(0, (4, 3)), linewidth=1)
        ax.text(
            g - 0.15,
            len(gains) * 0.5,
            f"For scale: the gap the CMS factors\nleave between hospitals is {g:.1f} points",
            ha="right",
            va="center",
            fontsize=9,
            color=INK,
            bbox=_box(),
        )
        ax.set_xlim(min(pts.min(), 0) - 0.3, g * 1.04)
    _rows(ax, list(gains["label"]))
    ax.set_xlabel("Extra share of the spread in payment ratios explained (percentage points)")
    _quiet(ax)


def plot_budget(parts, ax, bracket=None, ceiling=None):
    """One bar split into parts that add up to 100 per cent of the row-level spread.

    Colours: blue = the CMS factors, orange = the patient fields, hatched grey = other
    differences between hospitals, pale grey = differences within a hospital. Every part is
    labelled directly, so there is no legend.
    """
    total = sum(parts.values())
    if not np.isclose(total, 1, atol=1e-6):
        raise ValueError(f"parts add up to {total:.4f}, not 1")
    styles = [
        {"color": BLUE},
        {"color": ORANGE},
        {"facecolor": "white", "hatch": "///", "edgecolor": GREY},
        {"color": FAINT},
    ]
    left = 0.0
    for i, (name, share) in enumerate(parts.items()):
        ax.barh(0, share, left=left, height=0.5, linewidth=0.8, **styles[i % len(styles)])
        mid = left + share / 2
        above = i % 2 == 1
        ax.annotate(
            f"{name}\n{share:.1%}",
            xy=(mid, 0.25 if above else -0.25),
            xytext=(mid, 0.6 if above else -0.6),
            ha="center",
            va="bottom" if above else "top",
            fontsize=9,
            color=INK,
            arrowprops={"arrowstyle": "-", "color": INK_2, "linewidth": 0.8},
        )
        left += share
    if bracket is not None:
        start, end, text = bracket
        ax.annotate(
            "",
            xy=(start, 1.25),
            xytext=(end, 1.25),
            arrowprops={"arrowstyle": "|-|", "color": INK, "linewidth": 1, "mutation_scale": 4},
        )
        ax.text((start + end) / 2, 1.35, text, ha="center", va="bottom", fontsize=9, color=INK)
    if ceiling is not None:
        x, text = ceiling
        ax.plot([x, x], [-0.3, 1.25], color=INK, linewidth=1, linestyle=(0, (3, 2)))
        ax.text(x + 0.005, -0.9, text, ha="left", va="top", fontsize=8.5, color=INK)
    ax.set_xlim(0, 1)
    ax.set_ylim(-1.6, 1.9)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(PercentFormatter(1, decimals=0))
    ax.set_xlabel("Share of the spread in payment ratios across all 136,750 rows")
    _quiet(ax)


def headline(fig, text):
    """The chart's title: the finding, in words, top left. Then tidy the layout."""
    fig.suptitle(text, x=0.01, ha="left", fontsize=13, fontweight="bold", color=INK)
    fig.tight_layout()


def panel(ax, text):
    """A small left-aligned title over one panel of a figure."""
    ax.set_title(text, loc="left", fontsize=11, color=INK)


def note(ax, text, xy, xytext=None):
    """A boxed note on the chart, with an arrow to xy when xytext is given (data coordinates)."""
    if xytext is None:
        ax.annotate(text, xy=xy, fontsize=9, color=INK, bbox=_box(), va="center")
    else:
        ax.annotate(
            text,
            xy=xy,
            xytext=xytext,
            fontsize=9,
            color=INK,
            bbox=_box(),
            va="center",
            arrowprops={"arrowstyle": "->", "color": INK, "linewidth": 1},
        )
