"""Phase 1 - data acquisition, audit, stateless cleaning, anti-leakage split."""
import warnings
import numpy as np
import pandas as pd
warnings.filterwarnings("ignore")
from scipy import stats
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.tree import DecisionTreeClassifier

from . import config as C

SENTINEL = 365243
DAY_COLS = {  # negative day counts -> positive years
    "DAYS_BIRTH": "AGE_YEARS",
    "DAYS_EMPLOYED": "YEARS_EMPLOYED",
    "DAYS_ID_PUBLISH": "YEARS_ID_PUBLISH",
    "DAYS_REGISTRATION": "YEARS_REGISTRATION",
    "DAYS_LAST_PHONE_CHANGE": "YEARS_LAST_PHONE_CHANGE",
}


# ----------------------------------------------------------------- acquisition
def load_raw():
    tr = pd.read_csv(C.DATA_RAW / "application_train.csv")
    te = pd.read_csv(C.DATA_RAW / "application_test.csv")
    desc = pd.read_csv(C.DATA_RAW / "HomeCredit_columns_description.csv", encoding="latin-1")
    expected = {"application_train.csv": (307511, 122), "application_test.csv": (48744, 121)}
    got = {"application_train.csv": tr.shape, "application_test.csv": te.shape}
    rows = [{"file": f, "expected_shape": expected[f], "received_shape": got[f],
             "match": expected[f] == got[f]} for f in expected]
    shapes = pd.DataFrame(rows)
    shapes.to_csv(C.TAB / "p1_data_shapes.csv", index=False)
    assert shapes["match"].all(), "Shapes do not match the project brief!"
    return tr, te, desc, shapes


# ----------------------------------------------------------------------- split
def stratified_split(df, seed=C.SEED):
    """70/15/15 stratified split. Done BEFORE any statistic is learned from data."""
    tv, test = train_test_split(df, test_size=C.SPLIT[2], stratify=df[C.TARGET], random_state=seed)
    val_frac = C.SPLIT[1] / (C.SPLIT[0] + C.SPLIT[1])
    train, val = train_test_split(tv, test_size=val_frac, stratify=tv[C.TARGET], random_state=seed)
    return train.reset_index(drop=True), val.reset_index(drop=True), test.reset_index(drop=True)


# ---------------------------------------------------- stateless row-level fixes
def clean_stateless(df):
    """Deterministic fixes that learn nothing from the data (safe to apply per split)."""
    df = df.copy()
    anom = df["DAYS_EMPLOYED"] == SENTINEL
    df["DAYS_EMPLOYED_ANOM"] = anom.astype(int)
    df.loc[anom, "DAYS_EMPLOYED"] = np.nan                    # sentinel -> NaN
    for old, new in DAY_COLS.items():                         # negative days -> positive years
        df[new] = (-df[old]) / 365.25
    df = df.drop(columns=list(DAY_COLS))
    df.loc[df["CODE_GENDER"] == "XNA", "CODE_GENDER"] = np.nan       # 4 rows in the raw file
    df.loc[df["NAME_FAMILY_STATUS"] == "Unknown", "NAME_FAMILY_STATUS"] = np.nan
    return df


# ------------------------------------------------------------- missing audit
def _structural_parent(df, col, min_n=100):
    """Return (parent_col, level, rate) if one observed level explains >=70% of the nulls."""
    miss = df[col].isna()
    tot = miss.sum()
    best = None
    for p in df.columns:
        if p in (col, C.TARGET, C.ID) or df[p].isna().any() or df[p].nunique() > 25:
            continue
        g = pd.DataFrame({"p": df[p], "m": miss}).groupby("p")["m"].agg(["sum", "count"])
        g = g[g["count"] >= min_n]
        for lvl, r in g.iterrows():
            rate, share = r["sum"] / r["count"], r["sum"] / tot
            if rate >= 0.99 and share >= 0.70 and (best is None or share > best[3]):
                best = (p, lvl, rate, share)
    return best


def missing_audit(train, sample=40000, seed=C.SEED):
    """Classify the missingness mechanism of every column with nulls (TRAIN split only)."""
    n = len(train)
    pct = train.isna().mean()
    cols = pct[pct > 0].sort_values(ascending=False).index.tolist()
    obs = [c for c in train.columns if c not in (C.TARGET, C.ID) and train[c].isna().mean() < 0.01]
    X = train[obs].copy()
    for c in X.select_dtypes(exclude="number"):
        X[c] = X[c].astype("category").cat.codes
    X = X.fillna(X.median(numeric_only=True))
    idx = train.sample(min(sample, n), random_state=seed).index
    auc_cache, rows = {}, []
    for c in cols:
        m = train[c].isna()
        key = hash(m.values.tobytes())
        if m.sum() < 200:            # too few nulls to model a mechanism (<0.1% of rows)
            auc_cache[key] = np.nan
        if key not in auc_cache:     # columns with identical null masks share one test
            clf = DecisionTreeClassifier(max_depth=5, min_samples_leaf=100, random_state=seed)
            auc_cache[key] = cross_val_score(clf, X.loc[idx], m.loc[idx], cv=3, scoring="roc_auc").mean()
        auc = auc_cache[key]
        sp = _structural_parent(train.drop(columns=[c]).assign(**{c: train[c]}), c)
        dr_m = train.loc[m, C.TARGET].mean()
        dr_o = train.loc[~m, C.TARGET].mean()
        ct = pd.crosstab(m, train[C.TARGET])
        p_val = stats.chi2_contingency(ct)[1] if ct.shape == (2, 2) else np.nan
        if np.isnan(auc):
            mech, ev = "MCAR-like", f"only {int(m.sum())} nulls (<0.1%): negligible, assumed MCAR"
        elif sp is not None:
            mech, ev = "Structural null", f"{sp[3]:.0%} of nulls fall in {sp[0]}={sp[1]} (null rate {sp[2]:.0%})"
        elif auc >= 0.65:
            mech, ev = "MAR", f"null mask predictable from observed columns (tree CV-AUC={auc:.2f})"
        elif auc < 0.60 and p_val > 0.01:
            mech, ev = "MCAR-like", f"mask unpredictable (AUC={auc:.2f}) and unrelated to TARGET (p={p_val:.2f})"
        else:
            mech, ev = "MAR/MNAR-suspect", f"weak predictability (AUC={auc:.2f}); default rate differs (p={p_val:.3g})"
        rows.append({"column": c, "dtype": str(train[c].dtype), "missing_pct": 100 * pct[c],
                     "mechanism": mech, "mask_AUC": auc, "default_rate_if_missing": dr_m,
                     "default_rate_if_observed": dr_o, "chi2_p_vs_target": p_val, "evidence": ev})
    return pd.DataFrame(rows)


def fit_drop_list(train, audit):
    """Columns to drop - learned from TRAIN only."""
    drop = []
    for _, r in audit.iterrows():
        c = r["column"]
        if (r["missing_pct"] / 100 > C.DROP_MISSING_THRESHOLD and r["mechanism"] != "Structural null"
                and c not in C.PROTECTED_COLS):
            drop.append(c)
    # near-constant columns (one value >= 99.9% of rows) carry no usable signal
    for c in train.columns:
        if c in (C.TARGET, C.ID) or c in drop:
            continue
        if train[c].value_counts(normalize=True, dropna=False).iloc[0] >= 0.999:
            drop.append(c)
    return sorted(set(drop))


# ------------------------------------------------------------- outlier report
def outlier_report(train, cols=("AMT_INCOME_TOTAL", "AMT_CREDIT")):
    rows = []
    for c in cols:
        s = train[c].dropna()
        q1, q3 = s.quantile([.25, .75])
        fence = q3 + 1.5 * (q3 - q1)
        rows.append({"column": c, "Q1": q1, "Q3": q3, "IQR_upper_fence": fence,
                     "pct_above_fence": 100 * (s > fence).mean(), "p99": s.quantile(.99),
                     "p99.9": s.quantile(.999), "max": s.max(),
                     "skew_raw": stats.skew(s), "skew_log1p": stats.skew(np.log1p(s))})
    return pd.DataFrame(rows)


def rare_categories(train, thresh=0.001):
    rows = []
    for c in train.select_dtypes(include=["object", "string"]):
        vc = train[c].value_counts()
        for lvl, k in vc.items():
            if k / len(train) < thresh:
                rows.append({"column": c, "level": lvl, "count": k,
                             "default_rate": train.loc[train[c] == lvl, C.TARGET].mean()})
    return pd.DataFrame(rows)
