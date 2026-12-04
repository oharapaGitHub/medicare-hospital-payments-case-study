"""Blind test of the rule B flags (notebook 12): can features the rule never uses predict which
rows it flags?

Feature columns carry their block as a prefix: "S:" size and noise, "P:" peer mix of the type of
stay, "H:" hospital context, "M:" the non-blind diagnostic (payment fields). Block "D", the type
of stay's identity, is not a column: it is a target encoding fitted inside each training fold.
Cross-validation is grouped by hospital, so no hospital is in both training and test.
"""

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from hospital_analysis import extremes_after as ea

SEED = 2024
MODELS = ("logit", "gbm")


def ruca_group(ruca):
    """RUCA (Rural-Urban Commuting Area) codes in four groups: metropolitan 1-3, micropolitan
    4-6, small town 7-9, rural 10; a missing code is "unknown"."""
    primary = pd.to_numeric(ruca.astype("string").str.split(".").str[0], errors="coerce")
    groups = pd.cut(
        primary, [0, 3, 6, 9, 10], labels=["metropolitan", "micropolitan", "small town", "rural"]
    )
    return groups.astype("string").fillna("unknown")


def grouped_folds(groups, k=5, seed=SEED):
    """A fold number (0 to k-1) for each row; every row of a group is in the same fold."""
    unique = pd.unique(np.asarray(groups))
    order = np.random.default_rng(seed).permutation(len(unique))
    fold_of = dict(zip(unique[order], np.arange(len(unique)) % k, strict=True))
    return np.array([fold_of[g] for g in np.asarray(groups)])


def target_encode(train_keys, train_y, test_keys, prior_weight=20):
    """Smoothed training mean of the target for each key: (sum + w * mean) / (count + w).
    A key not seen in training gets the training mean."""
    prior = float(np.mean(train_y))
    stats = (
        pd.Series(np.asarray(train_y, dtype=float))
        .groupby(np.asarray(train_keys))
        .agg(["sum", "count"])
    )
    enc = (stats["sum"] + prior_weight * prior) / (stats["count"] + prior_weight)
    return pd.Series(np.asarray(test_keys)).map(enc).fillna(prior).to_numpy(dtype=float)


def block_columns(X, blocks):
    """The columns of X in the given blocks (letters among S, P, H, M; D is not a column)."""
    return [c for c in X.columns if c.split(":")[0] in set(blocks) - {"D"}]


def _model(name):
    if name == "logit":
        return make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000))
    if name == "gbm":
        return HistGradientBoostingClassifier(max_iter=200, random_state=SEED)
    raise ValueError(f"Unknown model {name}")


def cv_predict(X, y, folds, model, keys=None, prior_weight=20):
    """Out-of-fold predicted probabilities. With `keys` (the type of stay), a target encoding
    fitted on the training rows of each fold is added as one more feature."""
    _model(model)  # fail early on an unknown name
    if X.shape[1] == 0 and keys is None:
        raise ValueError("No features")
    x = X.to_numpy(dtype=float)
    y = np.asarray(y)
    out = np.empty(len(y))
    for f in np.unique(folds):
        test, train = folds == f, folds != f
        xtr, xte = x[train], x[test]
        if keys is not None:
            k = np.asarray(keys)
            xtr = np.column_stack([xtr, target_encode(k[train], y[train], k[train], prior_weight)])
            xte = np.column_stack([xte, target_encode(k[train], y[train], k[test], prior_weight)])
        fitted = _model(model).fit(xtr, y[train])
        out[test] = fitted.predict_proba(xte)[:, 1]
    return out


def scores(y, p):
    """ROC AUC, PR AUC (average precision) and the base rate."""
    return {
        "roc_auc": float(roc_auc_score(y, p)),
        "pr_auc": float(average_precision_score(y, p)),
        "base_rate": float(np.mean(y)),
    }


def top_decile(y, p):
    """Calibration in the top tenth of predicted probability: mean predicted against observed."""
    top = np.argsort(-np.asarray(p), kind="stable")[: int(np.ceil(len(p) / 10))]
    return {
        "rows": len(top),
        "predicted": float(np.mean(np.asarray(p)[top])),
        "observed": float(np.mean(np.asarray(y)[top])),
    }


def shuffle_within(labels, groups, rng):
    """The labels shuffled within each group (a hospital, or a cell), so each group keeps its
    totals."""
    labels, groups = np.asarray(labels), np.asarray(groups)
    order = np.lexsort((rng.random(len(labels)), groups))  # random order inside each group
    sorted_idx = np.argsort(groups, kind="stable")
    out = np.empty_like(labels)
    out[sorted_idx] = labels[order]
    return out


def shuffle_hospitals(X, hospital, rng):
    """Each hospital's whole feature vector given to another hospital (hospital-level columns
    only), keeping the rows in place."""
    hospital = np.asarray(hospital)
    per = X.groupby(hospital, sort=True).first()
    moved = pd.DataFrame(
        per.to_numpy()[rng.permutation(len(per))], index=per.index, columns=X.columns
    )
    return moved.loc[hospital].set_axis(X.index)


def p_value(observed, null):
    """(1 + number of null values at least as large) / (1 + number of null values)."""
    return float((1 + np.sum(np.asarray(null) >= observed)) / (1 + len(null)))


def _corr(a, b):
    a, b = a - a.mean(), b - b.mean()
    denom = np.sqrt((a**2).sum() * (b**2).sum())
    return float((a * b).sum() / denom) if denom > 0 else np.nan


def split_half(flag, hospital, splits=50, seed=SEED):
    """Split each hospital's rows at random into two halves, take each hospital's flag rate in
    each half and correlate them across hospitals (Pearson). Mean over `splits` seeded splits;
    splits where a half has no spread are skipped (NaN if all are)."""
    flag = np.asarray(flag, dtype=float)
    codes, hosp = np.unique(np.asarray(hospital), return_inverse=True)
    size = np.bincount(hosp)
    rng = np.random.default_rng(seed)
    rs = []
    for _ in range(splits):
        order = np.lexsort((rng.random(len(flag)), hosp))
        rank = np.empty(len(flag), dtype=int)
        start = np.concatenate([[0], np.cumsum(size)[:-1]])
        rank[order] = np.arange(len(flag)) - np.repeat(start, size)
        in_a = rank < size[hosp] // 2
        a = np.bincount(hosp[in_a], flag[in_a], len(codes)) / np.bincount(
            hosp[in_a], minlength=len(codes)
        )
        b = np.bincount(hosp[~in_a], flag[~in_a], len(codes)) / np.bincount(
            hosp[~in_a], minlength=len(codes)
        )
        rs.append(_corr(a, b))
    rs = np.array(rs)
    return float(np.nanmean(rs)) if np.isfinite(rs).any() else np.nan


# ---------------------------------------------------------------- peer mix check (critique F1)

FIFTHS = ("Q1 low", "Q2", "Q3", "Q4", "Q5 high")


def peer_level_fifths(index, level_by_ccn):
    """Fifths of types of stay (each counts once) by the mean CMS-expected level of the hospitals
    in the scored rows. `index` is the scored rows' (ccn, drg) index; `level_by_ccn` is the
    level on the log scale. Levels are centred on the middle hospital, and a hospital with no
    level counts as the middle one (extremes_after.centred_levels). Returns the fifth by drg."""
    hospital = index.get_level_values("ccn").to_series(index=index)
    mean = ea.centred_levels(hospital, level_by_ccn).groupby(level="drg").mean()
    return pd.qcut(mean, 5, labels=list(FIFTHS))


def flags_by_fifth(sides, fifth):
    """Scored rows, high and low flags, and flags per 1,000 rows, in each fifth. `sides` is every
    scored row's side indexed by (ccn, drg); `fifth` is peer_level_fifths()."""
    drg = sides.index.get_level_values("drg")
    side = pd.Series(sides.to_numpy())
    table = side.groupby(
        pd.Categorical(drg.map(fifth), categories=list(FIFTHS)), observed=False
    ).agg(
        rows="size", high=lambda x: int((x == "high").sum()), low=lambda x: int((x == "low").sum())
    )
    for s in ("high", "low"):
        table[f"{s} per 1,000"] = 1000 * table[s] / table["rows"].where(table["rows"] > 0)
    return table.rename_axis("Peer-level fifth")


def level_adjusted(data, level_by_ccn):
    """`data` with each row's payment divided by its hospital's CMS-expected level (exp of the
    log level), so every peer enters the benchmark at its own expected level. A hospital with no
    level gets the middle level of the hospitals in `data`."""
    present = level_by_ccn.reindex(data["ccn"].unique())
    out = data.copy()
    out["pay"] = out["pay"] / np.exp(out["ccn"].map(level_by_ccn).fillna(present.median()))
    return out
