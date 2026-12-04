"""Charts and small summaries for the five slides (drawn by the local slide-building scripts).

Each chart function draws on an axis you pass in and only draws: the numbers come in from the
caller, which works them out from the data or quotes a notebook. Colours: high = dark orange and
low = blue (a colour-blind-safe pair, each at least 3:1 on white); everything else is grey, so a
colour always means high or low. Labels are written on the chart, so colour is never the only clue.
No hospital, CCN [CMS Certification Number] or DRG [Diagnosis Related Group] code is ever drawn."""

from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib.patches import FancyBboxPatch, Rectangle
from matplotlib.ticker import FuncFormatter

HIGH_C, LOW_C = "#a8440f", "#257de0"
RULES_C, RULES_LIGHT = "#1f4e79", "#7aa6d6"  # Medicare's published rules: dark and light blue
INK, INK_2, OTHER, GRID, PALE = "#191919", "#555555", "#b8b8b8", "#e7e7e7", "#f2f2f2"
MID = "#8a8a8a"  # grey for marks that carry data (3.4:1 on white)
BASE = 14  # smallest font size (points) on a v2 chart at its placed slide size
HIGH, LOW = 1.5, 1 / 1.5
BANDS = ("11–20", "21–50", "51+")
SIDE_COLOURS = {"high": HIGH_C, "low": LOW_C}


def _quiet(ax, grid_axis="y"):
    """Recessive chrome: no box, hairline axes, a light grid behind the marks."""
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(OTHER)
    ax.tick_params(colors=INK_2, labelcolor=INK_2, labelsize=BASE)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)


def _ratio_ticks(axis, ticks):
    axis.set_ticks(list(ticks), [f"{t:g}" for t in ticks])
    axis.set_minor_formatter(FuncFormatter(lambda *_: ""))


# ---------------------------------------------------------------- summaries


def stays_band(n):
    """Put each row's discharges (stays) in a band: 11–20, 21–50 or 51+."""
    if (pd.Series(n) < 11).any():
        raise ValueError("Rows in the public file have at least 11 stays")
    return pd.cut(pd.Series(n), [10, 20, 50, np.inf], labels=list(BANDS))


def band_rates(n_all, n_fired):
    """For each stays band: analysed rows, rows that fire, flags per 1,000 rows and the band's
    share of all flags. `n_all` is the discharges of every analysed row, `n_fired` of the rows
    that fire (a subset)."""
    rows = stays_band(n_all).value_counts().reindex(list(BANDS), fill_value=0)
    fired = stays_band(n_fired).value_counts().reindex(list(BANDS), fill_value=0)
    if (fired > rows).any():
        raise ValueError("More rows fire in a band than it has")
    out = pd.DataFrame({"rows": rows, "fired": fired})
    out["per 1,000"] = 1000 * out["fired"] / out["rows"].where(out["rows"] > 0)
    out["share of flags"] = out["fired"] / out["fired"].sum()
    return out


def rate_ratio(table):
    """How many times as often a row with 11–20 stays fires as a row with 51 or more."""
    return float(table.loc["11–20", "per 1,000"] / table.loc["51+", "per 1,000"])


def hospitals_by_flag_count(ccn):
    """Hospitals with 1, 2 and 3 or more rows firing, from the fired rows' hospital column."""
    per = pd.Series(ccn).value_counts()
    return {"1": int((per == 1).sum()), "2": int((per == 2).sum()), "3+": int((per >= 3).sum())}


# ---------------------------------------------------------------- charts


def spread_budget(
    ax,
    steps,
    between_left,
    within_left,
    explained_within,
    add_ons,
    rules_label,
    add_on_note,
    *,
    ceiling=None,
):
    """The spread budget: one bar for all the spread in payment ratios (100%), split into the
    part Medicare's published rules account for, the part not accounted for between hospitals,
    and the part not accounted for within hospitals. `steps` {label: cumulative per cent} builds
    the rules part up in order (for example four policy factors, then the rural rules, then
    uncompensated care), each step a lighter blue. `explained_within` is the part of the rules'
    share that lies within hospitals (named in the rules label, not drawn). `ceiling`, if given, is the share
    between hospitals before the rules, written above the bar. The add-ons (for example patients,
    state) are measured in separate fits and may be on another measure, so they are written on
    their own below the bar after `add_on_note`, never drawn as bars. All values are per cent of
    all the spread."""
    values = list(steps.values())
    parts_ok = values and 0 < values[0] and values == sorted(values)
    parts_ok = parts_ok and min(between_left, within_left) >= 0
    if not parts_ok or abs(values[-1] + between_left + within_left - 100) > 0.2:
        raise ValueError("Expected rising steps above 0, parts of at least 0, adding to 100%")
    rules = values[-1]
    if not 0 <= explained_within <= rules:
        raise ValueError("The explained part within hospitals must lie inside the rules' share")
    _quiet(ax, grid_axis=None)
    y, h = 0, 0.5
    shades = (RULES_C, "#3f78b5", RULES_LIGHT, "#b9d0ea")
    parts, left = [], 0.0
    for i, (label, cum) in enumerate(steps.items()):
        text = f"{label}\n{cum:.1f}%" if i == 0 else f"+ {label}\n(to {cum:.1f}%)"
        ink = "white" if i < 2 else INK
        parts.append((left, cum - left, shades[i % len(shades)], ink, text))
        left = cum
    parts += [
        (
            rules,
            between_left,
            PALE,
            INK,
            f"Not accounted for, between hospitals\n{between_left:.1f}%",
        ),
        (
            rules + between_left,
            within_left,
            "white",
            INK_2,
            f"Not accounted for,\nwithin hospitals\n{within_left:.1f}%",
        ),
    ]
    below = 0
    for left, width, colour, ink, label in parts:
        if width <= 0:
            continue
        ax.barh(y, width, left=left, height=h, color=colour, edgecolor=OTHER, linewidth=0.8)
        if width >= 12:
            ax.text(left + width / 2, y, label, ha="center", va="center", fontsize=11, color=ink)
        else:  # too narrow: label below the bar, staggered and ending at its leader line, so
            # no leader line further right crosses an earlier label
            depth = y - h / 2 - 0.12 - 0.17 * below
            ax.plot([left + width / 2] * 2, [y - h / 2, depth], color=OTHER, lw=0.8)
            ax.text(
                left + width / 2 + 0.3,
                depth,
                label.replace("\n", " "),
                ha="right",
                va="top",
                fontsize=10,
                color=INK,
            )
            below += 1
    ax.annotate(
        "",
        xy=(0, y + 0.42),
        xytext=(rules, y + 0.42),
        arrowprops={"arrowstyle": "<->", "color": RULES_C, "lw": 1.4},
    )
    if explained_within > 0:
        rules_label += f"\n(about {explained_within:.1f} points of it within hospitals)"
    ax.text(rules / 2, y + 0.5, rules_label, ha="center", va="bottom", fontsize=12, color=INK)
    if ceiling is not None:
        ax.text(
            100,
            y + 0.5,
            f"Before the rules, {ceiling:.1f}% of the spread\nlies between hospitals",
            ha="right",
            va="bottom",
            fontsize=10.5,
            color=INK_2,
        )
    lines = [add_on_note] if add_ons else []
    lines += [f"{label}: +{points:.1f} points" for label, points in add_ons.items()]
    top = y - 0.45 - 0.17 * below
    for i, line in enumerate(lines):
        ax.text(0, top - 0.22 * i, line, va="center", fontsize=10.5, color=INK if i else INK_2)
    ax.set_xlim(0, 100)
    ax.set_ylim(top - 0.22 * (len(lines) + 0.5), 1.15 if explained_within > 0 else 1.05)
    ax.set_yticks([])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:.0f}%"))
    ax.set_xlabel("Share of all the spread in payment ratios (hospital × type-of-stay rows)")
    ax.spines["left"].set_visible(False)


def one_stay_histogram(ax, ratio_to_median, lines):
    """For one type of stay: hospitals by payment as a multiple of the median hospital (log
    scale), with a vertical line for each candidate benchmark in `lines` {label: multiple}. No
    dollars and no type-of-stay code."""
    r = pd.Series(ratio_to_median, dtype=float)
    if (r <= 0).any():
        raise ValueError("Ratios must be positive")
    _quiet(ax)
    lo, hi = min(r.min(), 0.5), max(r.max(), 2)
    bins = np.geomspace(lo * 0.95, hi * 1.05, 28)
    ax.hist(r, bins=bins, color=OTHER, edgecolor="white", linewidth=1)
    ax.set_xscale("log")
    styles = ["-", "--", ":"]
    for i, (label, m) in enumerate(lines.items()):
        colour = HIGH_C if i == 0 else LOW_C if i == len(lines) - 1 else INK_2
        ax.axvline(m, color=colour, lw=2, ls=styles[i % 3], label=label)
    ax.legend(frameon=False, fontsize=11, loc="upper right", handlelength=2.6)
    ticks = [t for t in (0.5, 0.67, 1, 1.5, 2, 4, 8, 16, 32) if bins[0] <= t <= bins[-1]]
    _ratio_ticks(ax.xaxis, ticks)
    ax.set_xlabel("Payment as a multiple of the median hospital (log scale)")
    ax.set_ylabel("Hospitals")


def funnel(ax, n, ratio, side):
    """Each analysed row: its adjusted ratio (log scale) against its number of stays (log scale).
    Rows that fire are coloured by `side` ("high", "low" or missing for rows that don't fire);
    the dashed lines are the flag lines, 1.5 and 0.67."""
    d = pd.DataFrame({"n": np.asarray(n), "r": np.asarray(ratio), "side": np.asarray(side)})
    if (d["r"] <= 0).any() or (d["n"] <= 0).any():
        raise ValueError("Stays and ratios must be positive")
    _quiet(ax, grid_axis=None)
    quiet = d[~d["side"].isin(["high", "low"])]
    ax.scatter(quiet["n"], quiet["r"], s=3, color=OTHER, alpha=0.25, linewidths=0, rasterized=True)
    for s in ("high", "low"):
        part = d[d["side"] == s]
        ax.scatter(
            part["n"],
            part["r"],
            s=9,
            color=SIDE_COLOURS[s],
            linewidths=0,
            label=f"Fires {s}: {len(part):,} rows",
        )
    for line in (HIGH, LOW):
        ax.axhline(line, color=INK, lw=1, ls="--")
    ax.set_xscale("log")
    ax.set_yscale("log")
    _ratio_ticks(ax.yaxis, (0.25, 0.5, 0.67, 1, 1.5, 2, 4))
    _ratio_ticks(ax.xaxis, (11, 20, 50, 100, 200, 500, 1000))
    ax.set_ylim(0.2, 5)
    ax.set_xlabel("Stays behind the row (log scale)")
    ax.set_ylabel("Adjusted ratio (log scale; 1 = its hospital's own normal)")
    ax.legend(loc="upper right", frameon=False, fontsize=11, markerscale=2)


def flags_by_band(ax, tables):
    """Flags per 1,000 rows in each stays band, one group of bars per band and one bar per signal
    in `tables` {signal name: band_rates() table}. Bars are grey shades (signals aren't high or
    low), with the value written on each bar."""
    _quiet(ax)
    shades = ["#4d4d4d", "#a6a6a6"]
    width = 0.8 / len(tables)
    x = np.arange(len(BANDS))
    for i, (name, t) in enumerate(tables.items()):
        vals = t.reindex(list(BANDS))["per 1,000"].to_numpy()
        pos = x - 0.4 + width * (i + 0.5)
        ax.bar(pos, vals, width=width * 0.92, color=shades[i % 2], label=name)
        for xx, v in zip(pos, vals, strict=True):
            ax.text(xx, v, f"{v:.1f}", ha="center", va="bottom", fontsize=10.5, color=INK)
    ax.set_xticks(x, [f"{b} stays" for b in BANDS])
    ax.set_ylabel("Rows that fire, per 1,000 rows")
    ax.legend(frameon=False, fontsize=11, loc="upper right")


def rules_cost_grid(ax):
    """The 2×2 lens: were the payment rules followed (down) against is the cost reasonable
    (across). Text only; the screen this project builds sits in the top row's "not sure" zone."""
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 2)
    ax.axis("off")
    cells = {
        (0, 1): ("Rules followed,\ncost reasonable", "Normal: no action", PALE, INK_2),
        (1, 1): (
            "Rules followed,\ncost high",
            "Affordability question:\nis the price itself right?",
            "#e8f0f9",
            INK,
        ),
        (0, 0): (
            "Rules not followed,\ncost reasonable",
            "Payment integrity:\nfix the claim",
            "#fbeee6",
            INK,
        ),
        (1, 0): (
            "Rules not followed,\ncost high",
            "Payment integrity,\nhighest priority",
            "#f6d9c8",
            INK,
        ),
    }
    for (cx, cy), (head, body, fill, ink) in cells.items():
        ax.add_patch(
            FancyBboxPatch(
                (cx + 0.04, cy + 0.04),
                0.92,
                0.92,
                boxstyle="round,pad=0,rounding_size=0.05",
                facecolor=fill,
                edgecolor=OTHER,
            )
        )
        ax.text(
            cx + 0.5,
            cy + 0.68,
            head,
            ha="center",
            va="center",
            fontsize=12,
            color=INK,
            weight="bold",
        )
        ax.text(cx + 0.5, cy + 0.3, body, ha="center", va="center", fontsize=11.5, color=ink)
    ax.add_patch(Rectangle((0, 0), 2, 2, fill=False, edgecolor="none"))
    ax.text(0.5, 2.06, "Cost reasonable", ha="center", fontsize=11, color=INK_2)
    ax.text(1.5, 2.06, "Cost high", ha="center", fontsize=11, color=INK_2)
    ax.text(-0.06, 1.5, "Rules\nfollowed", ha="right", va="center", fontsize=11, color=INK_2)
    ax.text(-0.06, 0.5, "Rules not\nfollowed", ha="right", va="center", fontsize=11, color=INK_2)


def provisional(fig, text):
    """A small grey note in the figure's bottom right corner, for figures that rest on numbers
    still to be confirmed. An empty text adds nothing."""
    if text:
        fig.text(0.995, 0.995, text, ha="right", va="top", fontsize=8.5, color=INK_2)


# ---------------------------------------------------------------- slides v2: summaries

THIRDS = ("Most common", "Middle", "Least common")


def spread_by_third(rows, column, parts=3):
    """How far apart hospitals are paid for the same type of stay, as notebook 04 cell 20 works
    it out. Types of stay (drg) are put in order of how many hospitals treat them (most first,
    ties by code) and split into `parts` near-equal groups (thirds by default). For each type of
    stay, the 90th and 10th percentiles of hospitals' payments in `column` (each hospital once);
    for each group, the median across its types of stay of p90 ÷ p10, p10 ÷ median and
    p90 ÷ median."""
    g = rows.groupby("drg")[column]
    q = g.quantile([0.1, 0.5, 0.9]).unstack()
    q.columns = ["p10", "p50", "p90"]
    hospitals = rows.groupby("drg")["ccn"].nunique()
    order = sorted(hospitals.index, key=lambda d: (-hospitals[d], d))
    q = q.loc[order]
    ratios = pd.DataFrame(
        {
            "p90 ÷ p10": q["p90"] / q["p10"],
            "p10 ÷ median": q["p10"] / q["p50"],
            "p90 ÷ median": q["p90"] / q["p50"],
        }
    )
    labels = list(THIRDS) if parts == 3 else ["Most common", "Least common"][:parts]
    out = {}
    for label, idx in zip(labels, np.array_split(np.arange(len(q)), parts), strict=True):
        part = ratios.iloc[idx]
        out[label] = {"types of stay": len(part), **part.median().to_dict()}
    return pd.DataFrame(out).T.astype({"types of stay": int})


def spread_90_10(log_levels):
    """The 90th percentile ÷ the 10th of levels given as logs (a ratio, for example 1.5)."""
    x = np.asarray(log_levels, dtype=float)
    return float(np.exp(np.quantile(x, 0.9) - np.quantile(x, 0.1)))


def pick_example(medicare, total, types_per_hospital, min_stays=21, min_types=100, min_ratio=2.0):
    """The worked example for the slides, by a fixed rule. Candidates are rows that fire HIGH on
    Medicare payment AND high on total payment, with an adjusted ratio (median benchmark) of at
    least `min_ratio` on both, at least `min_stays` stays, at a hospital with at least
    `min_types` types of stay. Of those, the row with the most stays is picked; ties go to the
    larger Medicare adjusted ratio, then to the lower (ccn, drg). `medicare` and `total` are
    payment_signal.run_signal() outputs; returns (ccn, drg)."""
    ratio = "adjusted ratio, median"
    m = medicare[(medicare["side"] == "high") & (medicare[ratio] >= min_ratio)]
    t = total[(total["side"] == "high") & (total[ratio] >= min_ratio)]
    m = m[m.index.isin(t.index) & (m["discharges"] >= min_stays)]
    ccn = m.index.get_level_values("ccn")
    m = m[ccn.map(types_per_hospital).fillna(0).to_numpy() >= min_types]
    if m.empty:
        raise ValueError("No row fits the example rule")
    m = m.reset_index().sort_values(
        ["discharges", ratio, "ccn", "drg"], ascending=[False, False, True, True]
    )
    return str(m["ccn"].iloc[0]), str(m["drg"].iloc[0])


def notebook_table(path, marker):
    """The table a notebook printed: the HTML output of the first code cell whose source contains
    `marker`, as a DataFrame of numbers (row labels as the index). Reads the saved notebook, so
    the figures are the ones the notebook printed, never retyped."""
    import json
    import re
    from html import unescape

    for cell in json.loads(Path(path).read_text())["cells"]:
        if cell["cell_type"] != "code" or marker not in "".join(cell["source"]):
            continue
        for out in cell.get("outputs", []):
            html = "".join(out.get("data", {}).get("text/html", []))
            if "<table" not in html:
                continue
            cells = lambda row: [
                unescape(re.sub(r"<[^>]+>", "", c)).strip()
                for c in re.findall(r"<t[hd][^>]*>(.*?)</t[hd]>", row, re.DOTALL)
            ]
            head = cells(re.search(r"<thead>(.*?)</thead>", html, re.DOTALL).group(1))
            body = [
                cells(r)
                for r in re.findall(
                    r"<tr[^>]*>(.*?)</tr>",
                    re.search(r"<tbody>(.*?)</tbody>", html, re.DOTALL).group(1),
                    re.DOTALL,
                )
            ]
            frame = pd.DataFrame(
                [r[1:] for r in body], index=[r[0] for r in body], columns=head[1:]
            )
            return frame.apply(pd.to_numeric, errors="coerce")
    raise ValueError(f"No code cell with a table and {marker!r}")


def hunch_table(markdown, merged=(1, 2), reasons=None):
    """The hunches from notebook 02 section 2a's table, numbered, with the verdict from its
    column "Can we check the data problem?" (the bold word: Partly, No, ...). Hunches whose
    numbers are in `merged` are marked as merged into the question. Square brackets in a hunch
    become plain parentheses. If `reasons` {number: short reason} is given, each row also gets
    "why not taken forward" (the merged ones: "Merged into the question")."""
    import re

    lines = [line for line in markdown.splitlines() if line.startswith("|")]
    head = [c.strip() for c in lines[0].strip("|").split("|")]
    col = head.index("Can we check the data problem?")
    out = []
    for i, line in enumerate(lines[2:], start=1):
        cells = [c.strip() for c in line.strip("|").split("|")]
        verdict = re.match(r"\*\*(\w+)", cells[col])
        row = {
            "number": i,
            "hunch": cells[0].replace("[", "(").replace("]", ")"),
            "can the data support it?": verdict.group(1) if verdict else cells[col],
            "merged": i in merged,
        }
        if reasons is not None:
            row["why not taken forward"] = (
                "Merged into the question" if i in merged else reasons.get(i, "")
            )
        out.append(row)
    return out


# ---------------------------------------------------------------- slides v2: charts

THIRD_LABELS = {
    "Most common": "Most common\ntypes of stay",
    "Middle": "Mid-common\ntypes of stay",
    "Least common": "Least common\ntypes of stay",
}


def first_look(ax, tables):
    """For the same type of stay, how far apart hospitals are paid. Types of stay are split into
    three equal groups by how many hospitals treat them; one bar per group and per payment in
    `tables` {payment name: spread_by_third() table}, from the typical 10th-percentile hospital to
    the typical 90th (as a multiple of the median hospital, which is marked). The 90th ÷ 10th is
    written in its own column right of the plot, so it never reads as an axis position."""
    _quiet(ax, grid_axis="x")
    shades = ["#4d4d4d", MID]
    labels, y = [], 0
    for third in THIRDS:
        for i, (name, t) in enumerate(tables.items()):
            if third not in t.index:
                continue
            lo, hi = t.loc[third, "p10 ÷ median"], t.loc[third, "p90 ÷ median"]
            ax.plot([lo, hi], [y, y], color=shades[i % 2], lw=12, solid_capstyle="butt")
            ax.plot([1], [y], marker="|", ms=26, mew=3, color=INK)
            ax.text(
                1.04,
                y,
                f"{t.loc[third, 'p90 ÷ p10']:.2f}×",
                transform=ax.get_yaxis_transform(),
                va="center",
                fontsize=BASE + 2,
                color=INK,
                weight="bold",
            )
            if y == 0:
                for x, word, ha in (
                    (lo, "10th", "left"),
                    (1, "median", "center"),
                    (hi, "90th", "right"),
                ):
                    ax.text(x, y + 0.42, word, ha=ha, va="bottom", fontsize=BASE, color=INK_2)
            label = THIRD_LABELS[third] + (f"\n{name}" if len(tables) > 1 else "")
            labels.append((y, label))
            y -= 1
        y -= 0.3 if len(tables) == 1 else 0.6
    ax.text(
        1.04,
        0.9,
        "90th ÷ 10th",
        transform=ax.get_yaxis_transform(),
        va="bottom",
        fontsize=BASE,
        color=INK_2,
    )
    ax.set_yticks([p for p, _ in labels], [label for _, label in labels], fontsize=BASE)
    ax.set_ylim(y + 0.5, 1.2)
    ax.set_xscale("log")
    _ratio_ticks(ax.xaxis, (0.8, 1, 1.25, 1.5))
    ax.set_xlim(0.75, 1.6)
    ax.set_xlabel("Payment as a multiple of the median hospital\n(log scale)", fontsize=BASE)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)


def split_bar(ax, between):
    """One bar for all the spread in payment ratios (100%): the share between hospitals and the
    share within them (between types of stay at the same hospital). Dark grey, never the navy of
    the published rules."""
    if not 0 <= between <= 100:
        raise ValueError("The share between hospitals must lie between 0 and 100")
    _quiet(ax, grid_axis=None)
    parts = (
        (0, between, INK_2, "white", f"Between hospitals: {between:.1f}%"),
        (between, 100 - between, PALE, INK, f"Within\n{100 - between:.1f}%"),
    )
    for left, width, colour, ink, label in parts:
        ax.barh(0, width, left=left, height=0.6, color=colour, edgecolor=OTHER)
        ax.text(left + width / 2, 0, label, ha="center", va="center", fontsize=BASE, color=ink)
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.4, 0.4)
    ax.set_yticks([])
    ax.set_xticks([])
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)


def hospital_strips(ax, rows, hospitals, cap=4.0):
    """A compact strip chart: one line per hospital (bottom to top in the order given), a dot per
    type of stay at its payment ratio (log scale) and a black mark at the hospital's usual level
    (the mean of its log payment ratios). `rows` has columns ccn and ratio. Dots and marks
    beyond 1/cap or cap are drawn at that limit and ringed as capped, with a note."""
    lo = 1 / cap
    dots, marks, capped = [], [], []
    for y, h in enumerate(hospitals):
        r = rows.loc[rows["ccn"] == h, "ratio"].to_numpy(dtype=float)
        dots += [(v, y) for v in r]
        marks.append((float(np.exp(np.mean(np.log(r)))), y))
    dots, marks = np.array(dots), np.array(marks)
    for points in (dots, marks):
        out = (points[:, 0] > cap) | (points[:, 0] < lo)
        capped += [p for p in np.c_[np.clip(points[:, 0], lo, cap), points[:, 1]][out]]
        points[:, 0] = np.clip(points[:, 0], lo, cap)
    ax.scatter(dots[:, 0], dots[:, 1], s=16, alpha=0.5, color=MID, linewidths=0)
    ax.scatter(marks[:, 0], marks[:, 1], marker="|", s=420, linewidths=3, color=INK, zorder=3)
    if capped:
        c = np.array(capped)
        ax.scatter(c[:, 0], c[:, 1], s=90, facecolors="none", edgecolors=INK, linewidths=1.2)
        ax.text(
            1,
            -0.75,
            f"Rings: values beyond {lo:g}–{cap:g}, capped at the edge",
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="top",
            fontsize=BASE,
            color=INK_2,
        )
    ax.axvline(1, color=INK_2, ls=":", lw=1)
    ax.set_xscale("log")
    _ratio_ticks(ax.xaxis, [t for t in (0.25, 0.5, 1, 2, 4) if lo <= t <= cap])
    ax.set_xlim(lo / 1.1, cap * 1.1)
    ax.set_ylim(-0.8, len(hospitals) - 0.2)
    ax.set_yticks([])
    ax.set_xlabel("Payment ratio (log scale; 1 = paid like the other hospitals)", fontsize=BASE)
    _quiet(ax, grid_axis=None)
    ax.spines["left"].set_visible(False)


def levels_before_after(ax, before, after, bins=40, limits=(0.5, 2.0)):
    """Hospital levels (ratios, log scale) as paid, and after allowing for the level predicted from
    CMS's published payment factors, as two overlaid histograms, with each one's 90th ÷ 10th
    percentile spread written on it. Levels outside `limits` are drawn in the end bins, which
    are labelled as capped. Returns the two spreads."""
    b, a = np.asarray(before, dtype=float), np.asarray(after, dtype=float)
    if (b <= 0).any() or (a <= 0).any():
        raise ValueError("Levels must be positive ratios")
    spreads = {"before": spread_90_10(np.log(b)), "after": spread_90_10(np.log(a))}
    _quiet(ax)
    edges = np.geomspace(limits[0], limits[1], bins)
    clip = lambda x: np.clip(x, edges[0] * 1.001, edges[-1] * 0.999)
    heights, *_ = ax.hist(clip(b), bins=edges, color=OTHER, alpha=0.85, label="Before: as paid")
    ax.hist(
        clip(a),
        bins=edges,
        histtype="step",
        color=RULES_C,
        lw=2.4,
        label="After allowing for CMS's (Centers for\nMedicare & Medicaid Services)\n"
        "published payment factors",
    )
    top = ax.get_ylim()[1]
    for key, x, colour, y in (("before", b, INK_2, 0.40), ("after", a, RULES_C, 0.66)):
        q_lo, q_hi = np.quantile(x, [0.1, 0.9])
        ax.annotate(
            "",
            xy=(q_lo, top * y),
            xytext=(q_hi, top * y),
            arrowprops={"arrowstyle": "<->", "color": colour, "lw": 2},
        )
        ax.text(
            np.sqrt(q_lo * q_hi) if key == "before" else max(q_hi, 1.12) * 1.03,
            top * y * (1.04 if key == "before" else 1),
            f"{key.capitalize()}: 90th ÷ 10th = {spreads[key]:.2f}×",
            ha="center" if key == "before" else "left",
            va="bottom" if key == "before" else "center",
            fontsize=BASE,
            color=colour,
            weight="bold",
            bbox={"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1},
        )
    for count, x, word, ha in (
        ((b <= limits[0]).sum(), limits[0], f"{limits[0]:g} or less\n(capped)", "left"),
        ((b >= limits[1]).sum(), limits[1], f"{limits[1]:g} or more\n(capped)", "right"),
    ):
        if count:
            h = heights[0] if ha == "left" else heights[-1]
            ax.text(x, h + top * 0.03, word, ha=ha, va="bottom", fontsize=BASE, color=INK_2)
    ax.set_ylim(0, top * 1.45)  # room for the legend above the tallest bar
    ax.set_xscale("log")
    ax.set_xlim(limits)
    _ratio_ticks(
        ax.xaxis, [t for t in (0.5, 0.67, 0.8, 1, 1.25, 1.5, 2) if limits[0] <= t <= limits[1]]
    )
    ax.set_xlabel("Hospital's usual level (log scale; 1 = paid like the others)", fontsize=BASE)
    ax.set_ylabel("Hospitals", fontsize=BASE)
    ax.legend(frameon=False, fontsize=BASE, loc="upper left")
    return spreads


def example_hospital(ax, ratios, usual, flagged_ratio, adjusted, label, also_flagged=None):
    """One hospital's payment ratios on all its types of stay (grey dots, smallest to largest),
    its usual level (a line), the band in which a type of stay is not flagged (usual level × 0.67
    to × 1.5, each edge labelled with its value) and the example's flagged type of stay (a large
    dark-orange dot). Ratios are written to one decimal. `ratios` are the other types of stay that
    are not flagged; `also_flagged` {"high": ratios, "low": ratios} are the hospital's other
    flagged types of stay (open rings in the side's colour). A footer says a flag is a lead."""
    r = np.asarray(ratios, dtype=float)
    also_flagged = {k: np.asarray(v, dtype=float) for k, v in (also_flagged or {}).items()}
    also = np.concatenate([np.zeros(0), *also_flagged.values()])
    every = np.sort(np.concatenate([r, also, [flagged_ratio]]))
    position = {}
    for i, v in enumerate(every, start=1):
        position.setdefault(v, []).append(i)
    xs = lambda values: [position[v].pop(0) for v in values]
    _quiet(ax, grid_axis=None)
    ax.axhspan(usual * LOW, usual * HIGH, color=PALE, zorder=0)
    ax.axhline(usual, color=INK, lw=2)
    edge = {"fontsize": BASE, "color": INK_2, "transform": ax.get_yaxis_transform()}
    ax.text(0.02, usual * 1.02, f"Usual level: {usual:.1f}", va="bottom", **{**edge, "color": INK})
    ax.text(0.02, usual * HIGH * 1.02, f"1.5 × usual = {usual * HIGH:.1f}", va="bottom", **edge)
    ax.text(0.02, usual * LOW * 0.98, f"0.67 × usual = {usual * LOW:.1f}", va="top", **edge)
    ax.scatter(xs(np.sort(r)), np.sort(r), s=24, color=MID, linewidths=0)
    fx = xs([flagged_ratio])[0]
    for side, values in also_flagged.items():
        if len(values) == 0:
            continue
        ax.scatter(
            xs(np.sort(values)),
            np.sort(values),
            s=70,
            facecolors="none",
            edgecolors=SIDE_COLOURS[side],
            linewidths=1.8,
            label=f"Also flagged {side}",
        )
    if len(also):
        ax.legend(frameon=False, fontsize=BASE, loc="lower right", handletextpad=0.2)
    ax.scatter([fx], [flagged_ratio], s=170, color=HIGH_C, zorder=4)
    ax.annotate(
        f"{label}, flagged:\npaid {flagged_ratio:.1f}× the median\n= {adjusted:.1f}× its usual level",
        xy=(fx, flagged_ratio),
        xytext=(-14, 0),
        textcoords="offset points",
        ha="right",
        va="center",
        fontsize=BASE,
        color=HIGH_C,
        weight="bold",
    )
    ax.set_yscale("log")
    _ratio_ticks(ax.yaxis, (0.5, 1, 2, 3, 4))
    ax.set_ylim(min(0.45, every.min() * 0.9), max(3.2, every.max() * 1.15))
    ax.set_xlim(0, len(every) + 1)
    ax.set_xticks([])
    ax.set_xlabel("Its types of stay, lowest to highest", fontsize=BASE)
    ax.set_ylabel("Payment ratio (log scale)", fontsize=BASE)
    ax.text(
        0,
        -0.16,
        "A lead for an expert to check,\nnot proof of wrong payment",
        transform=ax.transAxes,
        va="top",
        fontsize=BASE,
        color=INK_2,
        style="italic",
    )


def observed_against_null(ax, observed, null, xlabel, reference=None, null_high=None):
    """For each item in `observed` {label: value}, a dark dot at the real value and a grey dot at
    the null's mean (`null` {label: value}), joined by a line. `null_high` {label: value}, if
    given, is the top of the shuffled range (for example the 99th percentile), drawn as a pale
    band. The shuffled label sits left of its dot and the real one right of its dot."""
    _quiet(ax, grid_axis="x")
    names = list(observed)
    if reference:
        ax.axvline(reference[0], color=INK_2, ls=":", lw=1, zorder=0)
        ax.text(
            reference[0],
            len(names) - 0.45,
            " " + reference[1],
            ha="left",
            va="bottom",
            fontsize=BASE,
            color=INK_2,
        )
    for y, name in enumerate(reversed(names)):
        o, n = observed[name], null[name]
        ax.plot([n, o], [y, y], color=OTHER, lw=3, zorder=1)
        shuffled = f"Shuffled: {n:.2f}"
        if null_high:
            ax.plot([n, null_high[name]], [y, y], color=OTHER, lw=14, alpha=0.6, zorder=1)
            shuffled += f"\n(99% of shuffles\nbelow {null_high[name]:.2f})"
        ax.scatter([n], [y], s=120, color=MID, zorder=2)
        ax.scatter([o], [y], s=140, color=INK, zorder=3)
        ax.annotate(
            f"Real flags: {o:.2f}",
            (o, y),
            xytext=(12, 0),
            textcoords="offset points",
            ha="left",
            va="center",
            fontsize=BASE,
            color=INK,
            weight="bold",
        )
        ax.annotate(
            shuffled,
            (n, y),
            xytext=(-12, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=BASE,
            color=INK_2,
        )
    ax.set_yticks(range(len(names)), list(reversed(names)), fontsize=BASE)
    ax.set_ylim(-0.7, len(names) - 0.1)
    ax.set_xlabel(xlabel, fontsize=BASE)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0, labelcolor=INK)


REASON_SHADES = ("#4d4d4d", MID, "#c4c4c4")


def reason_bars(ax, counts):
    """One 100% bar per group of flags in `counts` {bar label: {reason: flags}}, split by the
    first test each flag meets, in the order given. The last reason is drawn white with a grey
    edge (for "Not accounted for"); the others in greys, never the high, low or rules colours.
    Segments of 10% or more carry their count and share; a legend names every reason."""
    if any(v < 0 for c in counts.values() for v in c.values()):
        raise ValueError("Counts can't be negative")
    _quiet(ax, grid_axis=None)
    names = list(counts)
    reasons = list(dict.fromkeys(k for c in counts.values() for k in c))
    colour = {k: REASON_SHADES[i % 3] for i, k in enumerate(reasons[:-1])}
    colour[reasons[-1]] = "white"
    for y, name in zip(range(len(names))[::-1], names, strict=True):
        total, left = sum(counts[name].values()), 0.0
        for k, v in counts[name].items():
            share = v / total
            ax.barh(y, share, left=left, height=0.62, color=colour[k], edgecolor=OTHER, lw=0.8)
            if share >= 0.1:
                ink = "white" if colour[k] == REASON_SHADES[0] else INK
                ax.text(
                    left + share / 2,
                    y,
                    f"{v:,}\n{share:.0%}",
                    ha="center",
                    va="center",
                    fontsize=BASE,
                    color=ink,
                    weight="bold",
                )
            left += share
    ax.set_yticks(range(len(names))[::-1], names, fontsize=BASE)
    ax.set_xlim(0, 1)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["left"].set_visible(False)
    ax.spines["bottom"].set_visible(False)
    handles = [Rectangle((0, 0), 1, 1, facecolor=colour[k], edgecolor=OTHER) for k in reasons]
    ax.legend(
        handles,
        reasons,
        loc="upper left",
        bbox_to_anchor=(0, -0.02),
        ncol=1,
        frameon=False,
        fontsize=BASE,
    )


def gap_bars(ax, gaps):
    """Payment gaps behind flags, {label: signed US$ million}, as separate bars from zero, never
    netted: each bar's length is the size of the gap, coloured high (above expected payment) or
    low (below), with the amount and its direction written beside it. No minus signs."""
    _quiet(ax, grid_axis=None)
    names = list(gaps)
    top = max(abs(v) for v in gaps.values())
    for y, name in zip(range(len(names))[::-1], names, strict=True):
        v = gaps[name]
        ax.barh(y, abs(v), height=0.6, color=HIGH_C if v >= 0 else LOW_C)
        ax.text(
            abs(v) + top * 0.03,
            y,
            f"${abs(v):,.1f}m {'above' if v >= 0 else 'below'}",
            va="center",
            fontsize=BASE,
            color=INK,
            weight="bold",
        )
    ax.set_yticks(range(len(names))[::-1], names, fontsize=BASE)
    ax.set_xlim(0, top * 1.9)
    ax.set_xticks([])
    ax.tick_params(axis="y", length=0, labelcolor=INK)
    ax.spines["bottom"].set_visible(False)
