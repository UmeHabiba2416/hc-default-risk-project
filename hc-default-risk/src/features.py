"""Phase 3 - domain feature engineering (stateless row-wise, so no leakage)."""
import numpy as np
import pandas as pd
from . import config as C

DOC_COLS_PREFIX = "FLAG_DOCUMENT_"
BUREAU_COLS = [f"AMT_REQ_CREDIT_BUREAU_{s}" for s in ("HOUR", "DAY", "WEEK", "MON", "QRT", "YEAR")]
EXT = ["EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]


def _safe_div(a, b):
    return (a / b.replace(0, np.nan)).replace([np.inf, -np.inf], np.nan)


FEATURE_RATIONALE = {
    "CREDIT_INCOME_RATIO": "Loan size relative to yearly income: classic leverage / debt-burden measure.",
    "ANNUITY_INCOME_RATIO": "Instalment as a share of income (payment-to-income, PTI): affordability stress.",
    "CREDIT_TERM": "Annuity / credit = inverse loan length; short terms mean heavier instalments.",
    "CREDIT_GOODS_RATIO": "Credit / goods price: >1 means fees or insurance are financed, ~ no down payment.",
    "EMPLOYED_AGE_RATIO": "Share of life spent in current job: employment stability normalised by age.",
    "INCOME_PER_PERSON": "Income per family member: true disposable income after dependants.",
    "EXT_SOURCE_MEAN": "Aggregation of three external credit scores: reduces noise of single scores.",
    "EXT_SOURCE_MIN": "Worst external score: a single bad bureau signal is a strong red flag.",
    "EXT_SOURCE_GEOMEAN": "Geometric mean of external scores: penalises any single very low score (interaction-like).",
    "DOC_COUNT": "Number of documents supplied: aggregation of 20 sparse FLAG_DOCUMENT_* columns.",
    "BUREAU_ENQ_TOTAL": "Total credit-bureau enquiries in the last year: credit-seeking behaviour.",
    "ID_AGE_GAP_YEARS": "Age at which ID was last published: recent re-issue can signal identity problems.",
}


def add_features(df):
    df = df.copy()
    inc, cred, ann, gp = (df[c] for c in ("AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY", "AMT_GOODS_PRICE"))
    df["CREDIT_INCOME_RATIO"] = _safe_div(cred, inc)
    df["ANNUITY_INCOME_RATIO"] = _safe_div(ann, inc)
    df["CREDIT_TERM"] = _safe_div(ann, cred)
    df["CREDIT_GOODS_RATIO"] = _safe_div(cred, gp)
    df["EMPLOYED_AGE_RATIO"] = _safe_div(df["YEARS_EMPLOYED"], df["AGE_YEARS"])
    df["INCOME_PER_PERSON"] = _safe_div(inc, df["CNT_FAM_MEMBERS"])
    ext = df[EXT]
    df["EXT_SOURCE_MEAN"] = ext.mean(axis=1)
    df["EXT_SOURCE_MIN"] = ext.min(axis=1)
    df["EXT_SOURCE_GEOMEAN"] = np.exp(np.log(ext.clip(lower=1e-3)).mean(axis=1))  # over available scores
    docs = [c for c in df.columns if c.startswith(DOC_COLS_PREFIX)]
    if docs:
        df["DOC_COUNT"] = df[docs].sum(axis=1)
    bc = [c for c in BUREAU_COLS if c in df.columns]
    if bc:
        df["BUREAU_ENQ_TOTAL"] = df[bc].sum(axis=1, min_count=1)
    df["ID_AGE_GAP_YEARS"] = df["AGE_YEARS"] - df["YEARS_ID_PUBLISH"]
    # heavy right tails -> log1p (stateless); originals replaced to avoid duplicate collinear columns
    for c in C.LOG_COLS:
        df[c + "_LOG"] = np.log1p(df[c])
    return df.drop(columns=C.LOG_COLS)
