"""Helpers and charts for notebook 07: are payments different in urban and rural areas?

Area comes from the RUCA [Rural-Urban Commuting Area] code CMS [Centers for Medicare & Medicaid
Services] attaches to each hospital's zip code. Every payment gap is a natural log, so 0 means the
same and log(0.9) means 10 per cent lower. Nothing here names a hospital or shows a CCN [CMS
Certification Number]; hospitals are only ever counted or plotted as anonymous dots.
"""

import textwrap

import numpy as np
import pandas as pd
from matplotlib.colors import to_rgba
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import MaxNLocator, PercentFormatter

from hospital_analysis import cms_factors as cf
from hospital_analysis.peer_check import discharge_band, flags

AREAS = ("Metropolitan", "Micropolitan", "Small town or rural", "Unknown")
OUTSIDE = "Outside metropolitan areas"
_FIRST_DIGIT = {**dict.fromkeys(range(1, 4), 0), **dict.fromkeys(range(4, 7), 1)}
_FIRST_DIGIT |= {**dict.fromkeys(range(7, 11), 2), 99: 3}


# ---------------------------------------------------------------- area groups


def area_group(ruca):
    """Put each RUCA code in an area group: 1-3 metropolitan (a city of 50,000 or more and the
    places that commute to it), 4-6 micropolitan (a town of 10,000 to 49,999), 7-10 small town or
    rural, 99 unknown. Decimal codes (4.1 and so on) join the group of their whole number."""
    whole = pd.to_numeric(ruca.astype(str).str.split(".").str[0], errors="coerce")
    group = whole.map(_FIRST_DIGIT)
    if group.isna().any():
        bad = sorted(set(ruca[group.isna()].astype(str)))
        raise ValueError(f"Unknown RUCA codes: {bad}")
    return pd.Series(
        pd.Categorical.from_codes(group.astype(int), categories=list(AREAS)), index=ruca.index
    )


def two_way(area):
    """Metropolitan, or outside metropolitan areas (micropolitan, small town or rural). Unknown
    becomes missing, so it is kept out of two-way comparisons."""
    out = pd.Series(np.where(area == AREAS[0], AREAS[0], OUTSIDE), index=area.index, dtype=object)
    return out.where(area != AREAS[3])


# ---------------------------------------------------------------- coverage


def coverage(stages, area_of):
    """For each stage (a table of rows with `ccn` and discharges `n`) and each area: hospitals and
    discharges, and each as a share of the first stage's count for that area. Areas with no
    hospitals in the first stage are left out."""
    missing = set().union(*(set(d["ccn"]) for d in stages.values())) - set(area_of.index)
    if missing:
        raise ValueError(f"{len(missing)} hospitals have no area")
    out = []
    for stage, d in stages.items():
        area = d["ccn"].map(area_of)
        t = pd.DataFrame(
            {
                "hospitals": d.groupby(area, observed=False)["ccn"].nunique(),
                "discharges": d.groupby(area, observed=False)["n"].sum(),
            }
        )
        out.append(t.reindex(list(AREAS), fill_value=0).assign(stage=stage))
    t = pd.concat(out).rename_axis("area").reset_index()
    first = t[t["stage"] == next(iter(stages))].set_index("area")
    t = t[t["area"].map(first["hospitals"]) > 0].copy()
    t["hospital_share"] = t["hospitals"] / t["area"].map(first["hospitals"])
    t["discharge_share"] = t["discharges"] / t["area"].map(first["discharges"])
    return t[["stage", "area", "hospitals", "discharges", "hospital_share", "discharge_share"]]


# ---------------------------------------------------------------- hospital levels


def hospital_levels(rows, column="pay_gap"):
    """Each hospital's level h: the average of its log payment ratios (`column`: total payment
    by default), with its number of rows and its area."""
    if (rows.groupby("ccn")["area"].nunique() > 1).any():
        raise ValueError("A hospital is in more than one area")
    return rows.groupby("ccn").agg(
        h=(column, "mean"), rows=(column, "size"), area=("area", "first")
    )


# ---------------------------------------------------------------- same type of stay


def drg_gaps(rows, value="pay", min_hospitals=5, drgs=None):
    """For each type of stay (DRG [Diagnosis Related Group]): the log of the average payment per
    stay outside metropolitan areas divided by the average in metropolitan areas. Each average
    is weighted by discharges, so it is the average stay on that side. Rows need `ccn`, `drg`,
    `n`, `side` (from two_way) and the `value` column. Types of stay with fewer than
    `min_hospitals` hospitals on either side are left out, unless a fixed list `drgs` is given."""
    d = rows.assign(_total=rows[value] * rows["n"])
    g = d.groupby(["drg", "side"]).agg(
        total=("_total", "sum"), n=("n", "sum"), hospitals=("ccn", "nunique")
    )
    g = g.unstack("side")
    out = pd.DataFrame(
        {
            "gap": np.log(
                (g["total"][OUTSIDE] / g["n"][OUTSIDE]) / (g["total"][AREAS[0]] / g["n"][AREAS[0]])
            ),
            "n_outside": g["n"][OUTSIDE],
            "n_metro": g["n"][AREAS[0]],
            "hospitals_outside": g["hospitals"][OUTSIDE],
            "hospitals_metro": g["hospitals"][AREAS[0]],
        }
    )
    if drgs is not None:
        return out.reindex(list(drgs))
    enough = (out["hospitals_outside"] >= min_hospitals) & (out["hospitals_metro"] >= min_hospitals)
    return out[enough]


def overall_gap(gaps):
    """One log gap for all types of stay: each counts in proportion to its stays outside
    metropolitan areas, so the answer describes the stays those hospitals actually treat. Types
    of stay with a missing gap (possible in a bootstrap draw) are skipped."""
    g = gaps.dropna(subset=["gap"])
    return float(np.average(g["gap"], weights=g["n_outside"]))


# ---------------------------------------------------------------- bootstrap


def bootstrap(rows, statistic, strata, reps=200, seed=2024):
    """Re-draw whole hospitals with replacement, keeping the number of hospitals in each
    `strata` group, and work out `statistic(rows)` each time. A hospital's rows stay together,
    because rows from one hospital are not independent of each other."""
    rng = np.random.default_rng(seed)
    where = rows.groupby("ccn").indices
    by_group = rows.groupby(strata)["ccn"].unique()
    out = []
    for _ in range(reps):
        picked = [rng.choice(ccns, len(ccns)) for ccns in by_group]
        index = np.concatenate([where[c] for c in np.concatenate(picked)])
        out.append(statistic(rows.iloc[index]))
    return np.asarray(out, dtype=float)


def interval(values, level=0.95):
    """The middle `level` of the values (by default from the 2.5th to the 97.5th percentile)."""
    tail = (1 - level) / 2 * 100
    lo, hi = np.percentile(values, [tail, 100 - tail])
    return float(lo), float(hi)


# ---------------------------------------------------------------- CMS Impact File

# Columns read from the FY [federal fiscal year] 2025 IPPS [Inpatient Prospective Payment System]
# Impact File, and their short names. The Name column is never read.
IMPACT_COLUMNS = {
    "Provider Number": "ccn",
    "URGEO": "urgeo",
    "URSPA": "urspa",
    "RECLASS": "reclass",
    "FY 2025 Wage Index": "wi",
    "Cost of Living Adjustment": "cola",
    "TCHOP": "ime",
    "DSHOPP": "dsh",
} | cf.RURAL_COLUMNS
_IMPACT_TEXT = {"ccn", "urgeo", "urspa", "reclass", "ptype", "mdh"}
FACTORS = (
    "Wage index",
    "Teaching (IME)",
    "Low-income patients (DSH)",
    "Cost of living (Alaska, Hawaii)",
)
STATUSES = (
    "Sole Community Hospital",
    "Medicare-Dependent Hospital",
    "Low-volume adjustment",
    "None of these",
)


def read_impact(path):
    """Read the named columns of an Impact File (tab-separated, title on the first line)."""
    d = pd.read_csv(
        path,
        sep="\t",
        skiprows=1,
        usecols=list(IMPACT_COLUMNS),
        dtype=str,
        encoding="latin-1",
        keep_default_na=False,
    ).rename(columns=IMPACT_COLUMNS)
    d = d.apply(lambda s: s.str.strip())
    d = d[d["ccn"] != ""].reset_index(drop=True)
    for c in set(d.columns) - _IMPACT_TEXT:
        d[c] = pd.to_numeric(d[c].replace("", np.nan))
    return d


def policy_factors(impact):
    """The four CMS policy factors signed off for the project, on a log scale, one row per
    hospital (indexed by ccn): wage index, IME [Indirect Medical Education] add-on, DSH
    [Disproportionate Share Hospital] add-on and cost-of-living adjustment. A blank add-on means
    the hospital gets none."""
    d = impact.set_index("ccn")
    return pd.DataFrame(
        {
            FACTORS[0]: np.log(d["wi"]),
            FACTORS[1]: np.log1p(d["ime"].fillna(0)),
            FACTORS[2]: np.log1p(d["dsh"].fillna(0)),
            FACTORS[3]: np.log(d["cola"]),
        }
    )


def status_flags(impact):
    """One 0/1 column per CMS rural payment rule: SCH [Sole Community Hospital, provider type 16
    or 17], MDH [Medicare-Dependent Hospital, the CAA (Consolidated Appropriations Act) 2024
    flag] and a low-volume adjustment above 1."""
    d = impact.set_index("ccn")
    return pd.DataFrame(
        {
            STATUSES[0]: d["ptype"].isin(cf.SCH_TYPES).astype(int),
            STATUSES[1]: (d["mdh"] == "Y").astype(int),
            STATUSES[2]: (d["lv"].fillna(1) != 1).astype(int),
        }
    )


def cms_terms(impact):
    """The seven terms of the CMS-expected level (decided 3 December 2026): the four policy
    factors, then the three rural rules, with the low-volume adjustment as its size (a log), not
    the 0/1 flag of status_flags()."""
    d = impact.set_index("ccn")
    return policy_factors(impact).join(cf.rural_terms(d["ptype"], d["mdh"], d["lv"]))


def rural_status(impact):
    """One label per hospital: the first rule that applies, in the order SCH, MDH, low-volume."""
    f = status_flags(impact)
    first = np.select([f[s] == 1 for s in STATUSES[:3]], list(STATUSES[:3]), STATUSES[3])
    return pd.Series(first, index=f.index)


# ---------------------------------------------------------------- fitting


def fit_levels(y, x):
    """Least squares with an intercept. Returns the fitted values (same index as y), the share
    of the spread in y they explain (R-squared) and the coefficients."""
    a = np.column_stack([np.ones(len(x)), np.asarray(x, dtype=float)])
    coef, *_ = np.linalg.lstsq(a, np.asarray(y, dtype=float), rcond=None)
    fit = pd.Series(a @ coef, index=y.index)
    r2 = 1 - ((y - fit) ** 2).sum() / ((y - y.mean()) ** 2).sum()
    return fit, float(r2), pd.Series(coef, index=["intercept", *x.columns])


def row_share_explained(rows, fit_by_ccn, column="pay_gap"):
    """Share of the spread of every row's log payment ratio (`column`) that a hospital-level fit
    explains: each row is given its hospital's fitted value."""
    left = rows[column] - rows["ccn"].map(fit_by_ccn)
    return float(1 - left.var(ddof=0) / rows[column].var(ddof=0))


# ---------------------------------------------------------------- flags


def flag_rates(rows, column="pay_left"):
    """Rows, high flags (adjusted ratio 1.5 or more) and low flags (0.67 or less) for each
    discharge band and side, with the share of rows flagged. `column` holds the log adjusted
    ratio (total payment by default). Empty cells are left out."""
    d = rows.assign(
        band=discharge_band(rows["n"]),
        high=(flags(rows[column]) == "high").to_numpy(),
        low=(flags(rows[column]) == "low").to_numpy(),
    )
    t = d.groupby(["band", "side"], observed=True).agg(
        rows=("n", "size"), high=("high", "sum"), low=("low", "sum")
    )
    return t.assign(high_rate=t["high"] / t["rows"], low_rate=t["low"] / t["rows"])


def standardised_ratio(rows, flag, column="pay_left"):
    """Flags seen outside metropolitan areas against the number expected if each of their rows
    had the metropolitan flag rate for its discharge band. A ratio below 1 means fewer flags than
    the metropolitan rate would give, after allowing for the number of stays behind each row."""
    rates = flag_rates(rows, column)
    outside = rows[rows["side"] == OUTSIDE]
    band = discharge_band(outside["n"]).astype(str)
    metro = rates.xs(AREAS[0], level="side")[f"{flag}_rate"]
    metro.index = metro.index.astype(str)
    if not set(band) <= set(metro.index):
        raise ValueError("A discharge band has no metropolitan rows")
    observed = int((flags(outside[column]) == flag).sum())
    expected = float(band.map(metro).sum())
    return {"observed": observed, "expected": expected, "ratio": observed / expected}


def area_effect(levels, x=None):
    """Each hospital level h fitted on 0/1 columns for each area other than metropolitan, plus
    any other factors `x` (in the same row order as `levels`). Returns the micropolitan and small
    town or rural effects as multiples of metropolitan: 0.9 means 10 per cent lower than a
    metropolitan hospital with the same factors. Unknown gets its own column but isn't returned."""
    area = levels["area"].astype(str).to_numpy()
    others = [a for a in AREAS[1:] if (area == a).any()]
    columns = {a: (area == a).astype(float) for a in others}
    design = pd.DataFrame(columns, index=levels.index)
    if x is not None:
        design = pd.concat([pd.DataFrame(np.asarray(x), index=levels.index), design], axis=1)
        design.columns = [*map(str, x.columns), *others]
    _, _, coef = fit_levels(levels["h"], design)
    return np.exp(coef[[a for a in others if a != AREAS[3]]])


# ---------------------------------------------------------------- charts

# One meaning per colour across every chart: blue = metropolitan, orange = micropolitan (or
# all outside metropolitan areas when the two are combined), green = small town or rural, grey
# for unknown. Anything else (signals, before and after) is drawn in ink or grey. The three area
# colours pass the dataviz palette validator, including 3:1 contrast on white.
COLOURS = {
    AREAS[0]: "#257de0",
    AREAS[1]: "#d9601c",
    AREAS[2]: "#00866b",
    AREAS[3]: "#8c8c8c",
    OUTSIDE: "#d9601c",
}
OUTSIDE_LEGEND = "Outside metropolitan areas (micropolitan and small town together)"
STAGE_BLUES = ("#84b9f3", "#1b64be")  # ordinal: lighter = earlier stage
UNKNOWN_GREYS = ("#d6d6d6", "#8c8c8c")  # the same two stages for the unknown group
INK, INK_2, AXIS, BEFORE_GREY, GRID = "#191919", "#5c5c5c", "#c2c2c2", "#c8c8c8", "#e7e7e7"
NEUTRAL = "#6b6b6b"
RATIO_TICKS = (0.25, 0.33, 0.5, 0.6, 0.7, 0.8, 0.9, 1, 1.1, 1.25, 1.5, 2, 3, 4, 6, 10)
_KEEP_UPPER = {"CC", "MCC", "CC/MCC", "MCC/CC", "O.R", "O.R.", "ECMO", "MV", "AMI", "HIV", "TIA"}
_BACKING = {"boxstyle": "square,pad=0.2", "facecolor": "white", "edgecolor": "none"}


def sentence_case(name):
    """An official type-of-stay name in sentence case, keeping abbreviations such as CC [a
    complication or comorbidity], MCC [a major one] and O.R. [operating room] in capitals."""
    words = []
    for w in str(name).split(" "):
        keep = w.strip("(),;").upper() in _KEEP_UPPER or any(c.isdigit() for c in w)
        words.append(w if keep else w.lower())
    text = " ".join(words)
    return text[:1].upper() + text[1:]


def _quiet(ax):
    """Recessive chrome: no box, hairline grey axes, grey tick labels, light grid."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)
    ax.tick_params(colors=INK_2, labelcolor=INK_2)
    ax.set_axisbelow(True)


def _ratio_axis(ax, lo, hi, label):
    """Log-scale x axis for ratios, with plain ticks (0.9, 1, 1.25 ...) inside [lo, hi]."""
    ax.set_xscale("log")
    ax.set_xlim(lo, hi)
    ticks = [t for t in RATIO_TICKS if lo <= t <= hi]
    one = getattr(ax, "_one_label", None)  # set by plot_gap_hist: words under the 1 tick
    ax.set_xticks(ticks, [f"{t:g}\n{one}" if t == 1 and one else f"{t:g}" for t in ticks])
    ax.minorticks_off()
    ax.set_xlabel(label, color=INK)
    ax.grid(axis="x", color=GRID, linewidth=0.8)


def share_ratio_axis(axes, label, where="bottom"):
    """Give every panel the same ratio range (the widest of them), so the line at 1 sits in the
    same place in each, and one x-axis label: under the bottom panel, or for the whole figure."""
    axes = list(np.ravel(axes))
    lo = min(ax.get_xlim()[0] for ax in axes)
    hi = max(ax.get_xlim()[1] for ax in axes)
    for ax in axes:
        _ratio_axis(ax, lo, hi, "")
    if where == "figure":
        axes[0].figure.supxlabel(label, color=INK, fontsize=10)
    else:
        axes[-1].set_xlabel(label, color=INK)
    return axes


def _hospitals(k):
    return f"{k:,} hospital{'' if k == 1 else 's'}"


def headline(fig, text):
    """The figure's title: the finding, in words, in the text colour."""
    fig.suptitle(text, color=INK)
    return fig


def plot_coverage(table, axes, title):
    """Two panels (hospitals, discharges): for each area, the share of the first stage's count
    still there at each later stage, as bars with the percentage written at the end. Each area
    is labelled with its number of hospitals at the first stage; unknown is drawn in grey."""
    first, *later = list(dict.fromkeys(table["stage"]))
    areas = [a for a in AREAS if a in set(table["area"])]
    start = table[table["stage"] == first].set_index("area")["hospitals"]
    height = 0.8 / len(later)
    for ax, col, what in zip(
        axes, ("hospital_share", "discharge_share"), ("hospitals", "discharges"), strict=True
    ):
        for j, stage in enumerate(later):
            t = table[table["stage"] == stage].set_index("area").loc[areas, col]
            y = np.arange(len(areas)) - 0.4 + height * (j + 0.5)
            colours = [UNKNOWN_GREYS[j] if a == AREAS[3] else STAGE_BLUES[j] for a in areas]
            ax.barh(y, t, height=height * 0.9, color=colours, label=stage)
            for yy, v in zip(y, t, strict=True):
                ax.text(v + 0.01, yy, f"{v:.0%}", va="center", fontsize=9, color=INK)
        ax.set_yticks(range(len(areas)), [f"{a}\n({_hospitals(int(start[a]))})" for a in areas])
        ax.invert_yaxis()
        ax.set_xlim(0, 1.15)
        ax.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0%", "25%", "50%", "75%", "100%"])
        ax.set_xlabel(
            f"Share of the area's {what} that remain (100% = all in the {first})", color=INK
        )
        ax.grid(axis="x", color=GRID, linewidth=0.8)
        _quiet(ax)
    fig = axes[0].figure
    fig.suptitle(title, color=INK)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="outside lower center", ncols=len(later), frameon=False)
    return axes


def plot_levels(
    values,
    groups,
    ax,
    title,
    xlabel,
    order=None,
    colours=None,
    clip=None,
    min_box=10,
    one_label=None,
):
    """One row per group: a dot per hospital (ratios, log scale), a box from the lower to the
    upper quarter, and a line and label at the middle (median). With `clip`, dots beyond it are
    not drawn and the row says how many there are and the highest; the box and middle still use
    every hospital. Groups with fewer than `min_box` hospitals get dots only. `one_label` names
    the dotted line at 1."""
    order = list(order if order is not None else dict.fromkeys(groups))
    colours = colours or COLOURS
    rng = np.random.default_rng(7)
    lo = values.min()
    hi = values.max() if clip is None else min(values.max(), clip)
    labels = []
    for i, g in enumerate(order):
        v = values[(groups == g).to_numpy()]
        if v.empty:
            raise ValueError(f"No values for {g}")
        seen = v if clip is None else v[v <= clip]
        jitter = rng.uniform(-0.28, 0.28, len(seen))
        alpha = 0.35 if len(v) > 300 else 0.6
        colour = colours.get(g, INK_2)
        ax.scatter(seen, i + jitter, s=8, alpha=alpha, color=colour, linewidths=0)
        if len(v) >= min_box:
            q1, mid, q3 = np.exp(np.quantile(np.log(v), [0.25, 0.5, 0.75]))
            ax.add_patch(
                Rectangle((q1, i - 0.32), q3 - q1, 0.64, fill=False, edgecolor=INK, linewidth=1)
            )
            ax.plot([mid, mid], [i - 0.32, i + 0.32], color=INK, linewidth=2.2)
            ax.text(mid, i - 0.36, f"middle {mid:.2f}", ha="center", va="bottom", fontsize=9)
        else:
            ax.text(seen.max() * 1.03, i, "too few for a box", va="center", fontsize=8, color=INK_2)
        if clip is not None and (v > clip).any():
            beyond = v[v > clip]
            ax.text(
                clip * 1.06,
                i - 0.36,
                f"{len(beyond)} beyond {clip:g} (highest {beyond.max():.1f}) →",
                ha="right",
                va="bottom",
                fontsize=8.5,
                color=INK_2,
            )
        labels.append(f"{g}\n{_hospitals(len(v))}")
    ax.axvline(1, color=INK_2, linewidth=1, linestyle=":")
    if one_label:
        ax.text(
            1, -0.62, one_label, ha="center", va="center", fontsize=8, color=INK_2, bbox=_BACKING
        )
    ax.set_yticks(range(len(order)), labels)
    ax.set_ylim(len(order) - 0.4, -0.8)
    _ratio_axis(ax, lo / 1.05, hi * (1.08 if clip is not None else 1.05), xlabel)
    ax.set_title(title, color=INK)
    _quiet(ax)
    return ax


_GAP_X = "Outside ÷ metropolitan, average payment for the same type of stay (log scale; 1 = equal)"


def _interval_words(ci):
    lo, hi = np.exp(ci[0]), np.exp(ci[1])
    side = "includes" if lo <= 1 <= hi else "excludes"
    return f"(95% interval {lo:.2f} to {hi:.2f}, {side} 1)"


def plot_gap_hist(
    gaps,
    ax,
    title,
    overall,
    ci=None,
    after=None,
    overall_after=None,
    labels=("Before", "After"),
    ci_after=None,
    legend=True,
    xlabel=_GAP_X,
    one_label="paid the same",
):
    """Histogram of the log gaps per type of stay, drawn as ratios on a log scale, with a
    labelled dotted line at 1 and a line and label at the overall gap (its 95% interval shaded
    and written). With `after`, a second set is drawn as an ink outline over the first (light
    grey), with its own overall line and, given `ci_after`, its interval and whether it
    includes 1. `legend` and `xlabel` can be switched off for a second panel."""
    if after is not None and overall_after is None:
        raise ValueError("Give overall_after with after")
    sets = [np.exp(gaps)] + ([np.exp(after)] if after is not None else [])
    lo, hi = min(s.min() for s in sets) / 1.03, max(s.max() for s in sets) * 1.03
    bins = np.geomspace(lo, hi, 36)
    if ci is not None:
        ax.axvspan(np.exp(ci[0]), np.exp(ci[1]), color="#ececec", zorder=0, gid="interval")
    if after is None:
        ax.hist(sets[0], bins=bins, color=NEUTRAL, edgecolor="white", linewidth=0.6)
        line_before = INK
    else:
        ax.hist(sets[0], bins=bins, color=BEFORE_GREY, edgecolor="white")
        ax.hist(sets[1], bins=bins, histtype="step", color=INK, linewidth=2)
        line_before = INK_2
        if legend:
            handles = [Patch(color=BEFORE_GREY), Line2D([], [], color=INK, linewidth=2)]
            ax.legend(
                handles,
                list(labels),
                loc="upper left",
                bbox_to_anchor=(0, -0.2),
                ncols=2,
                frameon=False,
                fontsize=9,
            )
    ax.axvline(1, color=INK_2, linewidth=1, linestyle=":")
    ax._one_label = one_label
    ax.axvline(np.exp(overall), color=line_before, linewidth=1.5)
    if after is None:
        text = f"All types of stay together: {np.exp(overall):.2f}"
    else:
        text = f"Overall before: {np.exp(overall):.2f}"
    if ci is not None:
        text += f"\n(95% interval {np.exp(ci[0]):.2f} to {np.exp(ci[1]):.2f})"
    x = ax.get_xaxis_transform()
    ax.text(
        np.exp(overall) / 1.006,
        0.97,
        text,
        transform=x,
        ha="right",
        va="top",
        fontsize=9,
        color=INK,
        bbox=_BACKING,
    )
    if after is not None:
        ax.axvline(np.exp(overall_after), color=INK, linewidth=1.5)
        text = f"Overall after: {np.exp(overall_after):.2f}"
        if ci_after is not None:
            text += "\n" + _interval_words(ci_after)
        ax.text(
            np.exp(overall_after) * 1.006,
            0.97,
            text,
            transform=x,
            ha="left",
            va="top",
            fontsize=9,
            color=INK,
            bbox=_BACKING,
        )
    _ratio_axis(ax, lo, hi, xlabel or "")
    ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Types of stay", color=INK)
    ax.set_title(title, color=INK)
    _quiet(ax)
    return ax


def plot_drg_extremes(
    gaps, names, ax, title, k=8, other=None, labels=("", ""), overall=None, few=10
):
    """The k types of stay where outside hospitals are paid least compared with metropolitan
    ones, and the k where the two are closest or reversed: an ink dot per type of stay (value
    written). With `other` (log gaps for a second signal, indexed by type of stay), each row also
    gets a hollow grey diamond (value written in grey) joined to the dot, and a legend names the
    two using `labels`. `overall` (one log gap per signal) adds faint lines at the overall
    ratios. Rows resting on fewer than `few` hospitals outside metropolitan areas are lighter."""
    if len(gaps) < 2 * k:
        raise ValueError(f"Need at least {2 * k} types of stay")
    s = gaps.sort_values("gap")
    pick = pd.concat([s.head(k), s.tail(k)])
    y = np.r_[np.arange(k), np.arange(k) + k + 0.8]
    r = np.exp(pick["gap"].to_numpy())
    light = (pick["hospitals_outside"] < few).to_numpy()
    alpha = np.where(light, 0.4, 1.0)  # markers
    text_alpha = np.where(light, 0.6, 1.0)  # values stay readable on lighter rows
    low, high = min(r.min(), 1), max(r.max(), 1)
    r2 = r if other is None else np.exp(other.reindex(pick.index).to_numpy())
    # The line joins the two signals (or the one dot to 1); then the dot, then the diamond.
    end = np.ones_like(r) if other is None else r2
    ax.hlines(y, np.minimum(r, end), np.maximum(r, end), color=AXIS, linewidth=1.2)
    ax.scatter(
        r,
        y,
        s=60,
        color=[to_rgba(INK, a) for a in alpha],
        zorder=5,
        edgecolors="white",
        linewidths=1.5,
        label=labels[0],
    )
    if other is None:
        sides = np.where(r < 1, -1, 1)
    else:
        edge = [to_rgba(INK_2, a) for a in alpha]
        ax.scatter(
            r2,
            y,
            s=46,
            marker="D",
            facecolors="white",
            edgecolors=edge,
            linewidths=1.5,
            zorder=4,
            label=labels[1],
        )
        sides = np.where(r2 >= r, -1, 1)  # each value is written on the side away from the other
        for yy, v, side, a in zip(y, r2, -sides, text_alpha, strict=True):
            ax.text(
                v * 1.015**side,
                yy,
                f"{v:.2f}",
                ha="left" if side > 0 else "right",
                va="center",
                fontsize=8.5,
                color=INK_2,
                alpha=a,
            )
        low, high = min(low, np.nanmin(r2)), max(high, np.nanmax(r2))
    for yy, v, side, a in zip(y, r, sides, text_alpha, strict=True):
        ax.text(
            v * 1.015**side,
            yy,
            f"{v:.2f}",
            ha="left" if side > 0 else "right",
            va="center",
            fontsize=9,
            color=INK,
            alpha=a,
        )
    if other is not None:
        handles = [
            Line2D([], [], marker="o", linestyle="", color=INK, markersize=7),
            Line2D(
                [],
                [],
                marker="D",
                linestyle="",
                markerfacecolor="white",
                markeredgecolor=INK_2,
                markersize=6.5,
            ),
        ]
        ax.legend(
            handles,
            list(labels),
            loc="upper center",
            bbox_to_anchor=(0.5, -0.07),
            ncols=2,
            frameon=False,
            fontsize=9,
        )
    if overall is not None:
        # Total payment: a thin solid black line; Medicare payment: a wider pale grey band,
        # matching the dot and the hollow diamond; the line at 1 stays dotted.
        styles = (
            {"color": INK, "linewidth": 0.9, "alpha": 0.55},
            {"color": "#a8a8a8", "linewidth": 2.6, "alpha": 0.6},
        )
        for v, ha, who, style in zip(overall, ("right", "left"), labels, styles, strict=False):
            ax.axvline(np.exp(v), **style)
            ax.text(
                np.exp(v),
                -1.0,
                f" {who or 'overall'} overall {np.exp(v):.2f} ",
                ha=ha,
                va="center",
                fontsize=7.5,
                color=INK_2,
            )
            low, high = min(low, np.exp(v)), max(high, np.exp(v))
    tick_labels = [
        textwrap.fill(f"DRG {c} {sentence_case(names.get(c, ''))}", 52)
        + f"\n({_hospitals(int(h))} outside metropolitan areas)"
        for c, h in zip(pick.index, pick["hospitals_outside"], strict=True)
    ]
    heading = {"fontsize": 9.5, "fontweight": "bold", "color": INK, "va": "bottom"}
    ax.text(0.01, -0.55, "Biggest gaps", transform=ax.get_yaxis_transform(), **heading)
    ax.text(
        0.01, k + 0.25, "Smallest gaps, or reversed", transform=ax.get_yaxis_transform(), **heading
    )
    if light.any():
        ax.text(
            0.01,
            y.max() + 0.55,
            f"Lighter rows: fewer than {few} hospitals outside "
            "metropolitan areas, so one hospital can move the result",
            transform=ax.get_yaxis_transform(),
            fontsize=8,
            color=INK_2,
            va="bottom",
        )
    ax.set_yticks(y, tick_labels, fontsize=9)
    for t, is_light in zip(ax.get_yticklabels(), light, strict=True):
        t.set_color(INK_2 if is_light else INK)
        t.set_style("italic" if is_light else "normal")
    ax.set_ylim(y.max() + 0.75, -1.25)
    ax.axvline(1, color=INK_2, linewidth=1, linestyle=":")
    ax.axhline(k - 0.1, color=AXIS, linewidth=0.8)
    _ratio_axis(ax, low / 1.1, high * 1.07, _GAP_X)
    ax.set_title(title, color=INK)
    _quiet(ax)
    return ax


def plot_area_effects(effects, ax, title):
    """For each step (a row) and area (a colour): the area's effect as a multiple of a
    metropolitan hospital with the same factors, with its 95% interval as a thick line, and the
    value written beside it."""
    steps = list(dict.fromkeys(effects["step"]))
    areas = list(dict.fromkeys(effects["area"]))
    offsets = np.linspace(-0.15, 0.15, len(areas))
    for a, off in zip(areas, offsets, strict=True):
        e = effects[effects["area"] == a].set_index("step").loc[steps]
        y = np.arange(len(steps)) + off
        ax.errorbar(
            e["ratio"],
            y,
            xerr=[e["ratio"] - e["lo"], e["hi"] - e["ratio"]],
            fmt="o",
            color=COLOURS[a],
            markersize=7,
            elinewidth=3,
            capsize=0,
            label=a,
        )
        for yy, v, h in zip(y, e["ratio"], e["hi"], strict=True):
            ax.text(h * 1.006, yy, f"{v:.2f}", va="center", fontsize=9, color=INK)
    ax.axvline(1, color=INK_2, linewidth=1, linestyle=":")
    ax.text(1, -0.55, "same as metropolitan ", ha="right", va="center", fontsize=8, color=INK_2)
    ax.set_yticks(range(len(steps)), [textwrap.fill(s, 30) for s in steps])
    ax.set_ylim(len(steps) - 0.5, -0.75)
    lo = min(effects["lo"].min(), 1) / 1.03
    hi = max(effects["hi"].max(), 1) * 1.05
    _ratio_axis(
        ax,
        lo,
        hi,
        "Hospital level as a multiple of a metropolitan hospital with the same factors (log scale)",
    )
    ax.legend(loc="lower right", frameon=False, fontsize=9)
    ax.set_title(title, color=INK)
    _quiet(ax)
    return ax


_FLAG_NAMES = {
    "high": "high flags (adjusted ratio 1.5 or more)",
    "low": "low flags (adjusted ratio 0.67 or less)",
}


def plot_flag_rates(table, axes, title, signal=None, top=None, extra=None, legend=True):
    """Two panels (high flags, low flags): for each discharge band, the share of rows flagged
    in metropolitan areas and outside them, as side-by-side bars with the share written above
    (two decimals; "none" for no flags at all). `signal` names the payment the flags are on;
    `extra` adds a line to each panel title ({flag: text}); `top` fixes the vertical scale so
    several calls can share it. With `title` None the figure title is left alone."""
    bands = list(dict.fromkeys(table.index.get_level_values("band")))
    sides = [s for s in (AREAS[0], OUTSIDE) if s in set(table.index.get_level_values("side"))]
    if top is None:
        top = table[["high_rate", "low_rate"]].to_numpy().max()
    top = max(top, 0.001)
    for ax, flag in zip(axes, ("high", "low"), strict=True):
        for j, side in enumerate(sides):
            x, v = [], []
            for i, b in enumerate(bands):
                if (b, side) in table.index:
                    x.append(i - 0.2 + 0.4 * j)
                    v.append(table.loc[(b, side), f"{flag}_rate"])
            name = OUTSIDE_LEGEND if side == OUTSIDE else side
            ax.bar(x, v, width=0.38, color=COLOURS[side], label=name)
            for xx, vv in zip(x, v, strict=True):
                ax.text(
                    xx,
                    vv + top * 0.015,
                    "none" if vv == 0 else f"{vv:.2%}",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color=INK,
                )
        ax.set_xticks(range(len(bands)), [f"{b} stays" for b in bands])
        ax.set_xlabel("Discharges behind the row", color=INK)
        ax.set_ylim(0, top * 1.15)
        ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=1))
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        name = _FLAG_NAMES[flag]
        text = f"{signal}: {name}" if signal else name[0].upper() + name[1:]
        if extra:
            text += "\n" + extra[flag]
        ax.set_title(text, color=INK, fontsize=9.5)
        _quiet(ax)
    axes[0].set_ylabel("Rows flagged (per cent of the rows in that band)", color=INK)
    if legend:
        axes[0].legend(loc="upper right", frameon=False, fontsize=8.5)
    if title is not None:
        axes[0].figure.suptitle(title, color=INK)
    return axes


def plot_flag_grid(tables, ratios, axes, title):
    """A row of two flag panels per signal ({signal: flag_rates table}), all on one vertical
    scale, each panel title saying how many flags were seen outside metropolitan areas against
    the number expected at metropolitan rates (`ratios[(signal, flag)]`, from
    standardised_ratio plus a 95% interval lo, hi)."""
    top = max(t[["high_rate", "low_rate"]].to_numpy().max() for t in tables.values())
    for row, (signal, table) in enumerate(tables.items()):
        extra = {}
        for flag in ("high", "low"):
            q = ratios[(signal, flag)]
            extra[flag] = (
                f"outside: {q['observed']} seen, {q['expected']:.1f} expected → {q['ratio']:.2f} "
                f"(95% interval {q['lo']:.2f} to {q['hi']:.2f})"
            )
        plot_flag_rates(
            table,
            axes[row],
            title if row == 0 else None,
            signal=signal,
            top=top,
            extra=extra,
            legend=row == 0,
        )
    return axes
