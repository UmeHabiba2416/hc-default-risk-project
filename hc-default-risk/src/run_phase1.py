"""Phase 1 runner:  python -m src.run_phase1"""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from . import data_cleaning as dc


def main():
    tr, te, desc, shapes = dc.load_raw()
    print(shapes.to_string(index=False))
    print("Default rate (raw):", tr[C.TARGET].mean())

    # 1) SPLIT FIRST (anti-leakage): nothing is fitted before this line
    train, val, test = dc.stratified_split(tr)
    split_tbl = pd.DataFrame({"split": ["train", "validation", "test"],
                              "rows": [len(train), len(val), len(test)],
                              "default_rate": [d[C.TARGET].mean() for d in (train, val, test)]})
    split_tbl.to_csv(C.TAB / "p1_split_summary.csv", index=False)
    print(split_tbl)

    # 2) Anomaly / encoding fixes (stateless)
    raw_anom = (train["DAYS_EMPLOYED"] == dc.SENTINEL)
    anom_tbl = pd.DataFrame({"n_sentinel_rows": [int(raw_anom.sum())], "pct_rows": [100 * raw_anom.mean()],
                             "default_rate_sentinel": [train.loc[raw_anom, C.TARGET].mean()],
                             "default_rate_other": [train.loc[~raw_anom, C.TARGET].mean()],
                             "income_type_of_sentinel_rows": [train.loc[raw_anom, "NAME_INCOME_TYPE"].value_counts().to_dict()]})
    anom_tbl.to_csv(C.TAB / "p1_days_employed_anomaly.csv", index=False)
    print(anom_tbl.T)
    rare = dc.rare_categories(train)
    rare.to_csv(C.TAB / "p1_rare_categories.csv", index=False)
    print("XNA gender raw counts:", train["CODE_GENDER"].value_counts().to_dict())
    clean_tr, clean_va, clean_te = (dc.clean_stateless(d) for d in (train, val, test))

    # 3) Missing-value taxonomy (TRAIN only)
    audit = dc.missing_audit(clean_tr)
    audit.to_csv(C.TAB / "p1_missing_audit.csv", index=False)
    print(audit["mechanism"].value_counts())
    drop = dc.fit_drop_list(clean_tr, audit)
    json.dump(drop, open(C.RES / "drop_columns.json", "w"), indent=1)
    print(f"Dropping {len(drop)} columns:", drop)

    # missing plot
    top = audit.head(45).iloc[::-1]
    colors = top["mechanism"].map({"Structural null": "#d95f02", "MAR": "#1b9e77", "MCAR-like": "#7570b3",
                                   "MAR/MNAR-suspect": "#e7298a"})
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.barh(top["column"], top["missing_pct"], color=colors)
    ax.axvline(100 * C.DROP_MISSING_THRESHOLD, color="k", ls="--", lw=1)
    ax.text(100 * C.DROP_MISSING_THRESHOLD + .5, 1, "drop threshold (60%)", fontsize=8)
    ax.set_xlabel("% missing (train split)"); ax.set_title("Missingness by column, coloured by mechanism")
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=v, label=k) for k, v in
                       {"Structural null": "#d95f02", "MAR": "#1b9e77", "MCAR-like": "#7570b3",
                        "MAR/MNAR-suspect": "#e7298a"}.items()], loc="lower right", fontsize=8)
    plt.tight_layout(); plt.savefig(C.FIG / "p1_missing_overview.png", dpi=130); plt.close()

    # 4) Outliers
    out = dc.outlier_report(clean_tr)
    out.to_csv(C.TAB / "p1_outlier_report.csv", index=False)
    print(out.T)
    fig, axs = plt.subplots(2, 2, figsize=(10, 6))
    for j, c in enumerate(["AMT_INCOME_TOTAL", "AMT_CREDIT"]):
        s = clean_tr[c]
        axs[0, j].hist(s.clip(upper=s.quantile(.9999)), bins=80, color="#4c72b0"); axs[0, j].set_title(f"{c} (raw, clipped at p99.99)")
        axs[1, j].hist(np.log1p(s), bins=80, color="#55a868"); axs[1, j].set_title(f"log1p({c})")
    plt.tight_layout(); plt.savefig(C.FIG / "p1_outliers_log1p.png", dpi=130); plt.close()

    # 5) Save cleaned splits (drop columns applied) for the next phases
    for name, d in (("train", clean_tr), ("val", clean_va), ("test", clean_te)):
        d = d.drop(columns=drop)
        d.to_pickle(C.DATA_PROC / f"{name}_clean.pkl")
        d.to_csv(C.DATA_PROC / f"{name}_clean.csv.gz", index=False, compression="gzip")
        print(name, d.shape)
    # test file (unlabelled) goes through the same stateless cleaning for the optional inference check
    te_clean = dc.clean_stateless(te.assign(**{C.TARGET: np.nan})).drop(columns=[C.TARGET] + [c for c in drop if c in te.columns])
    te_clean.to_pickle(C.DATA_PROC / "application_test_clean.pkl")


if __name__ == "__main__":
    main()
