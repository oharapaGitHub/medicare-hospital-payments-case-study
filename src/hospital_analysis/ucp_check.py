"""Checks behind notebook 11: uncompensated care payments (UCP) and the payments we analyse.

Three kinds of check, all read-only:

- sources: a SHA-256 hash of each input file, and the readable text of a source document, so the
  notebook can show that each quoted passage is really in the document. Downloaded web pages and
  PDFs are untrusted data: they are only read (HTML tags stripped, PDF text streams inflated),
  nothing in them is run;
- the empirical inclusion test. UCP is a flat dollar amount per stay, the same for every type
  of stay (DRG [Diagnosis Related Group]) at a hospital. Within a hospital, the payment for a DRG
  row is close to a_h x (the DRG's national level) + u_h. Stage 1 fits that line per hospital; its
  intercept b_h holds the flat part. The national level itself contains the national average flat
  amount, so b_h = u_h - (a_h / a_bar) x (national flat part), and stage 2 regresses b_h on the
  UCP per claim AND a_h. A slope near 1 means UCP is inside the payment; near 0, outside;
- the flags before and after UCP joined the CMS [Centers for Medicare & Medicaid Services]
  expected level: which stayed, which dropped and which are new.

Nothing here reads a hospital name (the Impact File's Name column is never read) or prints a CCN
[CMS Certification Number].
"""

import hashlib
import html
import re
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

from hospital_analysis import cms_factors as cf

# ---------------------------------------------------------------- sources


def file_sha256(path):
    """The SHA-256 hash of a file, as 64 hexadecimal characters."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _pdf_text(data):
    """The literal strings inside the text operators of every compressed stream (standard library
    only; good enough to find a passage, not to lay out a page)."""
    out = []
    for m in re.finditer(rb"stream\r?\n(.*?)\r?\nendstream", data, flags=re.DOTALL):
        try:
            s = zlib.decompress(m.group(1))
        except zlib.error:
            continue
        for block in re.findall(rb"BT(.*?)ET", s, flags=re.DOTALL):
            for tok in re.finditer(rb"\((?:\\.|[^\\)])*\)|T\*|Td|TD|'", block):
                t = tok.group(0)
                if t.startswith(b"("):
                    t = re.sub(rb"\\([nrtbf()\\])", lambda x: x.group(1), t[1:-1])
                    out.append(t.decode("latin-1"))
                else:
                    out.append(" ")
            out.append(" ")
    return "".join(out)


def source_text(path):
    """Readable text of a source document: a PDF's text streams; a web page saved as HTML without
    its tags, scripts or styles; anything else (such as the Impact File descriptions) as Latin-1
    text. Notebook 11 reads PDF and text files; the HTML branch serves a downloaded web page."""
    path = Path(path)
    data = path.read_bytes()
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return _pdf_text(data)
    if suffix in (".html", ".htm"):
        text = data.decode("utf-8", errors="replace")
        text = re.sub(
            r"<script.*?</script>|<style.*?</style>", " ", text, flags=re.DOTALL | re.IGNORECASE
        )
        return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", text)))
    return data.decode("latin-1")


def _squash(text):
    text = text.replace("“", '"').replace("”", '"').replace("’", "'")
    return re.sub(r"\s+", "", text).lower()


def has_quote(text, quote):
    """True if `quote` is in `text`, ignoring spacing, case and curly quote marks (PDF text often
    splits words, such as "amou nt"). An empty quote is an error: it would match any text."""
    needle = _squash(quote)
    if not needle:
        raise ValueError("empty quote: there is nothing to look for")
    return needle in _squash(text)


# ---------------------------------------------------------------- Impact File columns

TEST_COLUMNS = {
    "Provider Number": "ccn",
    cf.UCP_COLUMN: "ucp",
    "Provider Type": "ptype",
    "FY {fy} Wage Index": "wi",
    "TCHOP": "ime",
    "DSHOPP": "dsh",
    "OUTFACT_F": "out",
    "Cost of Living Adjustment": "cola",
}
SCH_MDH_TYPES = ("14", "15", "16", "17")  # Sole Community and Medicare-Dependent Hospitals


def read_test_columns(path, fy):
    """The columns the inclusion test uses, by CCN, from one Impact File (title line first, then
    tab-separated columns). Never the Name column. A blank UCP, IME [Indirect Medical Education]
    add-on, DSH [Disproportionate Share Hospital] add-on or outlier share means none (0); rows
    with a blank Provider Number are dropped."""
    cols = {k.format(fy=fy): v for k, v in TEST_COLUMNS.items()}
    d = pd.read_csv(
        path,
        sep="\t",
        skiprows=1,
        dtype=str,
        encoding="latin-1",
        keep_default_na=False,
        usecols=list(cols),
    )
    d = d.rename(columns=cols).apply(lambda s: s.str.strip())
    d = d[d["ccn"] != ""].set_index("ccn")
    for c in ["ucp", "wi", "ime", "dsh", "out", "cola"]:
        d[c] = pd.to_numeric(d[c].replace("", np.nan))
    for c in ["ucp", "ime", "dsh", "out"]:
        d[c] = d[c].fillna(0.0)
    return d


def hospital_table(fy2024, fy2025, share=cf.FY2024_SHARE):
    """One row per hospital in BOTH years' files: the FY [fiscal year] 2024, FY 2025 and
    calendar-2024 UCP per claim (u24, u25, u), and the controls (logs of the blended wage index,
    1 + IME, 1 + DSH and cost of living; the blended outlier share; an SCH/MDH flag)."""
    both = fy2024.index.intersection(fy2025.index)
    a, b = fy2024.loc[both], fy2025.loc[both]

    def blend(c):
        return share * a[c] + (1 - share) * b[c]

    return pd.DataFrame(
        {
            "u24": a["ucp"],
            "u25": b["ucp"],
            "u": blend("ucp"),
            "ptype": a["ptype"],
            "lwi": np.log(blend("wi")),
            "lime": np.log1p(blend("ime")),
            "ldsh": np.log1p(blend("dsh")),
            "out": blend("out"),
            "lcola": np.log(blend("cola")),
            "sch_mdh": a["ptype"].isin(SCH_MDH_TYPES).astype(float),
        }
    )


# ---------------------------------------------------------------- stage 1


def hospital_lines(rows, value, national, min_rows=10):
    """Per hospital (with at least `min_rows` DRG rows): a discharge-weighted line of the row
    payment `value` on the DRG's national level (`national`, by DRG). Returns slope a, intercept
    b, the intercept's standard error se_b, the weighted R squared r2 and the number of rows k."""
    r = rows.assign(nat=rows["drg"].map(national)).dropna(subset=["nat"])
    out = {}
    for ccn, g in r.groupby("ccn", sort=False):
        if len(g) < min_rows:
            continue
        x, y = g["nat"].to_numpy(float), g[value].to_numpy(float)
        w = g["n"].to_numpy(float)
        X = np.column_stack([np.ones_like(x), x])
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)
        resid = y - X @ coef
        s2 = (w * resid**2).sum() / (len(g) - 2)
        cov = s2 * np.linalg.inv((X * w[:, None]).T @ X)
        tss = (w * (y - np.average(y, weights=w)) ** 2).sum()
        out[ccn] = {
            "b": coef[0],
            "a": coef[1],
            "se_b": np.sqrt(cov[0, 0]),
            "r2": 1 - (w * resid**2).sum() / tss,
            "k": len(g),
        }
    return pd.DataFrame.from_dict(out, orient="index")


# ---------------------------------------------------------------- stage 2


def ols_hc1(y, X, weights=None):
    """Least squares (weighted if `weights`), with HC1 (heteroskedasticity-robust) standard
    errors. Returns the coefficients and their standard errors."""
    w = np.ones(len(y)) if weights is None else weights
    sw = np.sqrt(w)
    Xw, yw = X * sw[:, None], y * sw
    coef, *_ = np.linalg.lstsq(Xw, yw, rcond=None)
    e = yw - Xw @ coef
    bread = np.linalg.inv(Xw.T @ Xw)
    meat = (Xw * e[:, None] ** 2).T @ Xw
    n, k = X.shape
    cov = bread @ meat @ bread * n / (n - k)
    return coef, np.sqrt(np.diag(cov))


def intercept_slope(
    lines, hospitals, u_col="u", controls=(), keep=None, weighted=False, boot=1000, rng=None
):
    """Stage 2: regress the hospital intercepts b on the UCP per claim (`u_col`) and the slope a
    (plus `controls`, all columns of `hospitals`). `keep` (a function of the joined table) picks a
    subset; `weighted` weights by 1 / (intercept standard error, at least $50) squared. With
    `boot` > 0, a 95% bootstrap interval over hospitals, drawn from `rng`, in the same order as
    the original script so the same seed gives the same interval."""
    d = lines.join(hospitals, how="inner")
    if keep is not None:
        d = d[keep(d)]
    cols = [u_col, "a", *controls]
    d = d.dropna(subset=[*cols, "b"])
    X = np.column_stack([np.ones(len(d)), d[cols].to_numpy(float)])
    y = d["b"].to_numpy(float)
    w = 1 / np.clip(d["se_b"].to_numpy(float), 50, None) ** 2 if weighted else None
    coef, se = ols_hc1(y, X, w)
    res = {
        "n_hospitals": len(d),
        "n_with_ucp": int((d[u_col] > 0).sum()),
        "slope_ucp": float(coef[1]),
        "se_hc1": float(se[1]),
        "ci95_normal": [float(coef[1] - 1.96 * se[1]), float(coef[1] + 1.96 * se[1])],
        "coef_a": float(coef[2]),
        "intercept": float(coef[0]),
    }
    if boot:
        rng = np.random.default_rng() if rng is None else rng
        draws = []
        for _ in range(boot):
            idx = rng.integers(0, len(d), len(d))
            draws.append(ols_hc1(y[idx], X[idx], None if w is None else w[idx])[0][1])
        res["ci95_bootstrap"] = [float(v) for v in np.percentile(draws, [2.5, 97.5])]
    return res


def placebo_slopes(lines, hospitals, reps, rng):
    """The stage-2 slope with the UCP per claim shuffled across hospitals, `reps` times. If the
    test works, these centre on 0."""
    d = lines.join(hospitals, how="inner").dropna(subset=["u", "a", "b"])
    out = []
    for _ in range(reps):
        X = np.column_stack(
            [np.ones(len(d)), rng.permutation(d["u"].to_numpy(float)), d["a"].to_numpy(float)]
        )
        out.append(ols_hc1(d["b"].to_numpy(float), X)[0][1])
    return np.array(out)


# One band convention throughout notebook 11: the left edge is in the band ("$500 to $999"), as in
# FLAG_BANDS below, which merges the top two bands.
BAND_EDGES = (-np.inf, 1e-9, 500, 1_000, 2_000, 4_000, 10_000, np.inf)
BAND_LABELS = (
    "None",
    "$1 to $499",
    "$500 to $999",
    "$1,000 to $1,999",
    "$2,000 to $3,999",
    "$4,000 to $9,999",
    "$10,000 or more",
)


def intercepts_after_slope(lines, hospitals):
    """Each hospital's UCP per claim (u) and its intercept after allowing for its slope a
    (after_a: b minus a straight-line fit of b on a), for hospitals in both tables."""
    d = lines.join(hospitals, how="inner").dropna(subset=["u", "a", "b"])
    X = np.column_stack([np.ones(len(d)), d["a"].to_numpy(float)])
    c, *_ = np.linalg.lstsq(X, d["b"].to_numpy(float), rcond=None)
    return pd.DataFrame({"u": d["u"], "after_a": d["b"] - X @ c})


def banded_intercepts(lines, hospitals):
    """Hospitals grouped by UCP per claim: the number of hospitals, their mean UCP and their mean
    intercept after allowing for the slope a (see intercepts_after_slope)."""
    d = intercepts_after_slope(lines, hospitals)
    band = pd.cut(d["u"], list(BAND_EDGES), labels=list(BAND_LABELS), right=False)
    return (
        d.groupby(band, observed=True)
        .agg(hospitals=("u", "size"), mean_ucp=("u", "mean"), mean_intercept=("after_a", "mean"))
        .rename_axis("UCP per claim")
    )


# ---------------------------------------------------------------- flags before and after

FLAG_BANDS = (
    "None",
    "$1 to $499",
    "$500 to $999",
    "$1,000 to $1,999",
    "$2,000 to $3,999",
    "$4,000 or more",
)


def ucp_band(amount):
    """Each UCP per claim put in a band (the left edge is in the band), as an ordered category."""
    edges = [-np.inf, 1e-9, 500, 1_000, 2_000, 4_000, np.inf]
    return pd.cut(pd.Series(amount), edges, labels=list(FLAG_BANDS), right=False)


def flag_changes(before, after):
    """Compare two lists of flags (side, indexed by ccn and drg). A row on the same side in both is
    "unchanged"; a row only in `before`, or on another side in `after`, is "dropped" (with its
    old side); a row only in `after`, or on a new side, is "new" (with its new side)."""
    common = before.index.intersection(after.index)
    same = common[(before[common] == after[common]).to_numpy()]
    parts = {
        "unchanged": before[same],
        "dropped": before.drop(same),
        "new": after.drop(same),
    }
    out = pd.concat(
        [s.rename("side").reset_index().assign(change=name) for name, s in parts.items()],
        ignore_index=True,
    )
    return out[["ccn", "drg", "change", "side"]]
