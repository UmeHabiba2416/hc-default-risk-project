"""Phase 3 - leak-free encoding / scaling pipeline (every statistic is learned inside .fit on TRAIN only)."""
import json
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler, StandardScaler, TargetEncoder

from . import config as C
from .features import add_features

LOW_CARD_MAX = 12
CAT_MISSING_CONSTANT_THRESHOLD = 0.05   # >5% nulls -> 'MISSING' category, else mode


class QuantileClipper(BaseEstimator, TransformerMixin):
    """Winsorisation: clip to [lo, hi] percentiles learned on the training data."""
    def __init__(self, lo=0.5, hi=99.5):
        self.lo, self.hi = lo, hi

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanpercentile(X, self.lo, axis=0)
        self.hi_ = np.nanpercentile(X, self.hi, axis=0)
        self.n_features_in_ = X.shape[1]
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)

    def get_feature_names_out(self, names=None):
        return np.asarray(names, dtype=object)


class DedupMissingIndicator(BaseEstimator, TransformerMixin):
    """Binary 'was missing' flags; columns sharing an identical null mask get ONE flag."""
    def __init__(self, exclude=()):
        self.exclude = exclude

    def fit(self, X, y=None):
        X = pd.DataFrame(X)
        seen, self.cols_, self.groups_ = {}, [], {}
        for c in X.columns:
            if c in self.exclude:
                continue
            m = X[c].isna().values
            if not m.any():
                continue
            key = m.tobytes()
            if key in seen:
                self.groups_[seen[key]].append(c)
            else:
                seen[key] = c
                self.groups_[c] = [c]
                self.cols_.append(c)
        return self

    def transform(self, X):
        X = pd.DataFrame(X)
        return X[self.cols_].isna().astype(np.float32).values

    def get_feature_names_out(self, names=None):
        return np.array([f"MISSING_FLAG__{c}" for c in self.cols_], dtype=object)


# ------------------------------------------------------------------ helpers
def build_xy(df):
    fe = add_features(df)
    y = fe.pop(C.TARGET) if C.TARGET in fe else None
    return fe.drop(columns=[C.ID]), y


def fit_collinear_drop(X_train, thr=0.95):
    """Greedy: drop the later column of any numeric pair with |r| > thr (TRAIN only)."""
    num = X_train.select_dtypes("number")
    num = num.loc[:, num.nunique() > 2]
    corr = num.corr().abs().values
    cols, drop = list(num.columns), []
    for j in range(len(cols)):
        if any(corr[i, j] > thr for i in range(j) if cols[i] not in drop):
            drop.append(cols[j])
    return drop


def build_preprocessor(X_train, structural_null_cols=()):
    cat = [c for c in X_train.columns if X_train[c].dtype.kind in "OTUS" or str(X_train[c].dtype) in ("object", "string", "category")]
    num_all = [c for c in X_train.columns if c not in cat]
    binary = [c for c in num_all if X_train[c].nunique() <= 2]
    num = [c for c in num_all if c not in binary]
    high = [c for c in C.HIGH_CARD_COLS if c in cat]
    low = [c for c in cat if c not in high]
    low_const = [c for c in low if X_train[c].isna().mean() > CAT_MISSING_CONSTANT_THRESHOLD]
    low_mode = [c for c in low if c not in low_const]

    ohe = lambda: OneHotEncoder(handle_unknown="infrequent_if_exist", min_frequency=0.01,
                                sparse_output=False, dtype=np.float32, drop="first")
    ct = ColumnTransformer([
        ("num", Pipeline([("clip", QuantileClipper(0.5, 99.5)),
                          ("impute", SimpleImputer(strategy="median")),
                          ("scale", RobustScaler())]), num),
        ("miss", DedupMissingIndicator(exclude=tuple(structural_null_cols)), num),
        ("bin", SimpleImputer(strategy="most_frequent"), binary),
        ("ohe_mode", Pipeline([("i", SimpleImputer(strategy="most_frequent")), ("o", ohe())]), low_mode),
        ("ohe_miss", Pipeline([("i", SimpleImputer(strategy="constant", fill_value="MISSING")), ("o", ohe())]), low_const),
        ("te", Pipeline([("i", SimpleImputer(strategy="constant", fill_value="MISSING")),
                         ("t", TargetEncoder(target_type="binary", smooth="auto", cv=5, random_state=C.SEED)),
                         ("s", StandardScaler())]), high),
    ], verbose_feature_names_out=False, remainder="drop")
    ct.set_output(transform="default")
    return ct


def feature_names(ct):
    names = []
    for name, trans, cols in ct.transformers_:
        if name == "remainder":
            continue
        if name == "num":
            names += [f"{c}" for c in cols]
        elif name == "miss":
            names += list(trans.get_feature_names_out())
        elif name == "bin":
            names += list(cols)
        elif name.startswith("ohe"):
            names += list(trans.named_steps["o"].get_feature_names_out(cols))
        elif name == "te":
            names += [f"{c}__TARGET_ENC" for c in cols]
    return names
