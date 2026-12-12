"""Phase 3 runner: feature engineering + leak-free preprocessing + cached CV folds.
   python -m src.run_phase3"""
import json, time
import numpy as np
import pandas as pd
import joblib
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from . import config as C
from .features import FEATURE_RATIONALE
from . import preprocessing as pp


def main():
    t0 = time.time()
    tr, va, te = (pd.read_pickle(C.DATA_PROC / f"{n}_clean.pkl") for n in ("train", "val", "test"))
    app = pd.read_pickle(C.DATA_PROC / "application_test_clean.pkl")
    Xtr, ytr = pp.build_xy(tr); Xva, yva = pp.build_xy(va); Xte, yte = pp.build_xy(te)
    Xapp, _ = pp.build_xy(app.assign(**{C.TARGET: np.nan}).drop(columns=[C.TARGET]))
    print("Raw feature matrix:", Xtr.shape)

    # --- engineered features: univariate evidence (TRAIN) ---
    rows = []
    for f, why in FEATURE_RATIONALE.items():
        s = Xtr[f]; ok = s.notna()
        auc = roc_auc_score(ytr[ok], s[ok])
        rows.append({"feature": f, "corr_with_target": s[ok].corr(ytr[ok]), "univariate_AUC": auc,
                     "|AUC-0.5|": abs(auc - .5), "missing_pct": 100 * (~ok).mean(), "rationale": why})
    ft = pd.DataFrame(rows).sort_values("|AUC-0.5|", ascending=False)
    ft.to_csv(C.TAB / "p3_engineered_features.csv", index=False)
    print(ft[["feature", "corr_with_target", "univariate_AUC", "missing_pct"]].round(3).to_string())
    fig, ax = plt.subplots(figsize=(8, 5))
    ft2 = ft.sort_values("corr_with_target")
    ax.barh(ft2["feature"], ft2["corr_with_target"], color=np.where(ft2["corr_with_target"] > 0, "#c44e52", "#4c72b0"))
    ax.set_title("Engineered features: Pearson r with TARGET (train)"); plt.tight_layout()
    plt.savefig(C.FIG / "p3_engineered_corr.png", dpi=130); plt.close()

    # --- collinearity drop (learned on train) ---
    cdrop = pp.fit_collinear_drop(Xtr)
    json.dump(cdrop, open(C.RES / "collinear_drop.json", "w"), indent=1)
    print(f"Collinear drop (|r|>0.95): {len(cdrop)} cols ->", cdrop)
    Xtr, Xva, Xte, Xapp = (d.drop(columns=[c for c in cdrop if c in d.columns]) for d in (Xtr, Xva, Xte, Xapp))
    audit = pd.read_csv(C.TAB / "p1_missing_audit.csv")
    struct = audit.loc[audit["mechanism"] == "Structural null", "column"].tolist()

    # --- final preprocessor fitted on FULL TRAIN, applied to val/test/application_test ---
    ct = pp.build_preprocessor(Xtr, struct)
    A = ct.fit_transform(Xtr, ytr).astype(np.float32)
    names = pp.feature_names(ct)
    assert A.shape[1] == len(names) and not np.isnan(A).any()
    B, T, Ap = (ct.transform(d).astype(np.float32) for d in (Xva, Xte, Xapp))
    print("Processed shapes:", A.shape, B.shape, T.shape, Ap.shape)
    np.save(C.CACHE / "Xtr.npy", A); np.save(C.CACHE / "Xva.npy", B); np.save(C.CACHE / "Xte.npy", T); np.save(C.CACHE / "Xapp.npy", Ap)
    np.save(C.CACHE / "ytr.npy", ytr.values); np.save(C.CACHE / "yva.npy", yva.values); np.save(C.CACHE / "yte.npy", yte.values)
    json.dump(names, open(C.RES / "feature_names.json", "w"))
    joblib.dump(ct, C.CACHE / "preprocessor.joblib")
    Xtr.to_pickle(C.CACHE / "Xtr_raw.pkl"); Xte.to_pickle(C.CACHE / "Xte_raw.pkl"); Xva.to_pickle(C.CACHE / "Xva_raw.pkl")
    json.dump({"structural_null_cols": struct}, open(C.RES / "structural_null_cols.json", "w"))

    summary = {"n_features_raw": Xtr.shape[1], "n_features_processed": A.shape[1],
               "n_missing_flags": sum(n.startswith("MISSING_FLAG") for n in names),
               "n_ohe": sum("_" in n and not n.startswith(("MISSING", "AMT", "YEARS")) for n in names)}
    # per-block counts for the report
    blocks = {}
    for name, trans, cols in ct.transformers_:
        if name != "remainder":
            blocks[name] = len(cols)
    summary["input_columns_per_block"] = blocks
    json.dump(summary, open(C.RES / "phase3_summary.json", "w"), indent=1)
    print(summary)

    # --- 5-fold stratified CV caches: preprocessor is re-fit INSIDE each training fold ---
    skf = StratifiedKFold(5, shuffle=True, random_state=C.SEED)
    for k, (i_tr, i_va) in enumerate(skf.split(Xtr, ytr)):
        c = pp.build_preprocessor(Xtr.iloc[i_tr], struct)
        a = c.fit_transform(Xtr.iloc[i_tr], ytr.iloc[i_tr]).astype(np.float32)
        b = c.transform(Xtr.iloc[i_va]).astype(np.float32)
        np.save(C.CACHE / f"fold{k}_tr.npy", a); np.save(C.CACHE / f"fold{k}_va.npy", b)
        np.save(C.CACHE / f"fold{k}_itr.npy", i_tr); np.save(C.CACHE / f"fold{k}_iva.npy", i_va)
        print(f"fold {k}: {a.shape} {b.shape}  ({time.time() - t0:.0f}s)")
    print("done", time.time() - t0)


if __name__ == "__main__":
    main()
