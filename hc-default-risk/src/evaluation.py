"""Phases 4-5: diagnostics, leaderboard, curves, odds ratios, error analysis."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import statsmodels.api as sm
from statsmodels.stats.diagnostic import het_breuschpagan
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import roc_curve, precision_recall_curve, confusion_matrix
from sklearn.calibration import calibration_curve

from . import config as C
from . import models as M

sns.set_theme(style="whitegrid")
LR_FAMILY = ["LR_vanilla", "LR_L2", "LR_L2_bal", "LR_L1"]
TREES = ["DT", "RF", "RF_bal", "HGB"]
SHORT = {"OLS": "OLS (clipped)", "LR_vanilla": "LR vanilla", "LR_L2": "LR L2", "LR_L2_bal": "LR L2 balanced",
         "LR_L1": "LR L1", "DT": "Decision Tree", "RF": "Random Forest", "RF_bal": "RF balanced", "HGB": "HistGB (bonus)"}


def ols_diagnostics(D):
    X, y = D["Xtr"], D["ytr"]
    m = LinearRegression().fit(X, y)
    ptr, pte = m.predict(X), m.predict(D["Xte"])
    out = {"train_pct_below_0": float((ptr < 0).mean() * 100), "train_pct_above_1": float((ptr > 1).mean() * 100),
           "test_pct_below_0": float((pte < 0).mean() * 100), "test_pct_above_1": float((pte > 1).mean() * 100),
           "min_pred": float(pte.min()), "max_pred": float(pte.max())}
    res = y - ptr
    bp = het_breuschpagan(res, sm.add_constant(X[:, :60]))
    out["breusch_pagan_LM"], out["breusch_pagan_p"] = float(bp[0]), float(bp[1])
    # residual variance by fitted-value decile vs Bernoulli variance p(1-p)
    q = pd.qcut(ptr, 20, duplicates="drop")
    g = pd.DataFrame({"fit": ptr, "res": res, "q": q}).groupby("q", observed=True).agg(fit=("fit", "mean"), var=("res", "var"))
    # outlier sensitivity on RAW monetary features
    tr = pd.read_pickle(C.DATA_PROC / "train_clean.pkl")
    cols = ["AMT_INCOME_TOTAL", "AMT_CREDIT", "AGE_YEARS", "EXT_SOURCE_2"]
    d = tr[cols + [C.TARGET]].copy(); d["EXT_SOURCE_2"] = d["EXT_SOURCE_2"].fillna(d["EXT_SOURCE_2"].median())
    d["AMT_INCOME_TOTAL"] = d["AMT_INCOME_TOTAL"] / 1e5; d["AMT_CREDIT"] = d["AMT_CREDIT"] / 1e5
    def fit(dd): return sm.OLS(dd[C.TARGET], sm.add_constant(dd[cols])).fit()
    full = fit(d)
    no1 = fit(d.drop(d["AMT_INCOME_TOTAL"].idxmax()))
    no10 = fit(d.drop(d["AMT_INCOME_TOTAL"].nlargest(10).index))
    dl = d.copy(); dl["AMT_INCOME_TOTAL"] = np.log1p(dl["AMT_INCOME_TOTAL"]); dl["AMT_CREDIT"] = np.log1p(dl["AMT_CREDIT"])
    lf, l10 = fit(dl), fit(dl.drop(d["AMT_INCOME_TOTAL"].nlargest(10).index))
    infl = full.get_influence().cooks_distance[0]
    out["income_coef_full"], out["income_coef_drop_max"], out["income_coef_drop_top10"] = [float(x.params["AMT_INCOME_TOTAL"]) for x in (full, no1, no10)]
    out["income_coef_log_full"], out["income_coef_log_drop_top10"] = float(lf.params["AMT_INCOME_TOTAL"]), float(l10.params["AMT_INCOME_TOTAL"])
    out["income_coef_pct_change_top10_raw"] = 100 * (out["income_coef_drop_top10"] / out["income_coef_full"] - 1)
    out["income_coef_pct_change_top10_log"] = 100 * (out["income_coef_log_drop_top10"] / out["income_coef_log_full"] - 1)
    out["max_cooks_distance"] = float(infl.max()); out["max_income_raw"] = float(tr["AMT_INCOME_TOTAL"].max())
    json.dump(out, open(C.RES / "ols_diagnostics.json", "w"), indent=1)
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.5))
    ax[0].hist(pte, bins=80, color="#4c72b0"); ax[0].axvline(0, color="r"); ax[0].axvline(1, color="r")
    ax[0].set_title(f"OLS predictions (test): {out['test_pct_below_0']:.1f}% < 0"); ax[0].set_xlabel("predicted 'probability'")
    ax[1].scatter(g["fit"], g["var"], color="#c44e52", label="residual variance (bins)")
    xs = np.linspace(max(g["fit"].min(), 1e-3), min(g["fit"].max(), .5), 100)
    ax[1].plot(xs, xs * (1 - xs), "k--", label="Bernoulli p(1-p)"); ax[1].legend()
    ax[1].set_title("Heteroscedastic residuals"); ax[1].set_xlabel("fitted value")
    ax[2].bar(["raw: full", "raw: -top10", "log1p: full", "log1p: -top10"],
              [out["income_coef_full"], out["income_coef_drop_top10"], out["income_coef_log_full"], out["income_coef_log_drop_top10"]],
              color=["#c44e52", "#c44e52", "#55a868", "#55a868"]); ax[2].set_title("Income coefficient after dropping 10 largest incomes")
    plt.tight_layout(); plt.savefig(C.FIG / "p4_ols_diagnostics.png", dpi=120); plt.close()
    return out


def leaderboard():
    rows = []
    for n in M.REGISTRY:
        r = M.load_result(n); t = r["test"]
        rows.append({"Model": r["display"], "key": n,
                     "CV ROC-AUC (5-fold, mean ± std)": f"{r['cv_auc_mean']:.4f} ± {r['cv_auc_std']:.4f}",
                     "Test ROC-AUC": round(t["roc_auc"], 4), "Test PR-AUC": round(t["pr_auc"], 4),
                     "P@0.50": round(t["precision_t050"], 3), "R@0.50": round(t["recall_t050"], 3), "F1@0.50": round(t["f1_t050"], 3),
                     "Tuned thr": round(r["threshold_tuned"], 3),
                     "P@tuned": round(t["precision_tuned"], 3), "R@tuned": round(t["recall_tuned"], 3), "F1@tuned": round(t["f1_tuned"], 3),
                     "Log-loss": round(t["log_loss"], 4), "Brier": round(t["brier"], 4),
                     "_cv": r["cv_auc_mean"]})
    lb = pd.DataFrame(rows).sort_values("_cv", ascending=False)
    lb.drop(columns="_cv").to_csv(C.TAB / "p5_leaderboard.csv", index=False)
    return lb.drop(columns="_cv")


def curves(D):
    yte = D["yte"]
    preds = {n: np.load(C.RES / "preds" / f"{n}.npz")["pte"] for n in M.REGISTRY if n != "OLS"}
    sty = {n: ("-" if n in LR_FAMILY else "--") for n in preds}
    fig, ax = plt.subplots(1, 2, figsize=(15, 6))
    for n, p in preds.items():
        fpr, tpr, _ = roc_curve(yte, p); ax[0].plot(fpr, tpr, sty[n], label=f"{SHORT[n]}")
        pr, rc, _ = precision_recall_curve(yte, p); ax[1].plot(rc, pr, sty[n], label=f"{SHORT[n]}")
    ax[0].plot([0, 1], [0, 1], "k:"); ax[0].set_title("Combined ROC curves (test) - solid: logistic, dashed: trees"); ax[0].set_xlabel("FPR"); ax[0].set_ylabel("TPR"); ax[0].legend()
    ax[1].axhline(yte.mean(), color="k", ls=":"); ax[1].set_title("Combined Precision-Recall curves (test)"); ax[1].set_xlabel("Recall"); ax[1].set_ylabel("Precision"); ax[1].legend()
    plt.tight_layout(); plt.savefig(C.FIG / "p5_roc_pr_combined.png", dpi=120); plt.close()
    fig, ax = plt.subplots(figsize=(6, 6))
    for n in ["LR_L2", "LR_L2_bal", "RF", "RF_bal", "HGB", "DT"]:
        f, m = calibration_curve(yte, preds[n], n_bins=10, strategy="quantile"); ax.plot(m, f, "o-", label=SHORT[n])
    ax.plot([0, .4], [0, .4], "k:"); ax.set_xlabel("mean predicted"); ax.set_ylabel("observed default rate"); ax.legend(); ax.set_title("Calibration (test)")
    plt.tight_layout(); plt.savefig(C.FIG / "p5_calibration.png", dpi=120); plt.close()
    # DT depth curve + RF/LR tuning curves
    r = M.load_result("DT")["tuning"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    ax[0].plot([x["max_depth"] for x in r], [x["train_auc"] for x in r], "o-", label="train"); ax[0].plot([x["max_depth"] for x in r], [x["val_auc"] for x in r], "o-", label="validation")
    ax[0].set_xlabel("max_depth"); ax[0].set_ylabel("ROC-AUC"); ax[0].legend(); ax[0].set_title("Decision tree: depth vs AUC")
    for n in ("LR_L2", "LR_L1"):
        t = M.load_result(n)["tuning"]; ax[1].semilogx([x["C"] for x in t], [x["val_auc"] for x in t], "o-", label=SHORT[n])
    ax[1].set_xlabel("C"); ax[1].set_ylabel("validation AUC"); ax[1].legend(); ax[1].set_title("Regularisation strength tuning")
    plt.tight_layout(); plt.savefig(C.FIG / "p4_tuning_curves.png", dpi=120); plt.close()


def regularization(D, names):
    van = np.array(M.load_result("LR_vanilla")["coef"]); l2 = np.array(M.load_result("LR_L2")["coef"])
    rows = {"vanilla": van}
    for c in (1e-3, 1e-2):
        rows[f"L2 C={c}"] = LogisticRegression(C=c, max_iter=500).fit(D["Xtr"], D["ytr"]).coef_.ravel()
    rows["L2 C=1 (tuned)"] = l2
    df = pd.DataFrame(rows, index=names)
    df.to_csv(C.TAB / "p4_l2_coefficients.csv")
    norms = {k: float(np.linalg.norm(v)) for k, v in rows.items()}
    top = df["vanilla"].abs().sort_values(ascending=False).head(15).index
    fig, ax = plt.subplots(figsize=(9, 6)); df.loc[top[::-1]].plot.barh(ax=ax, width=.8)
    ax.set_title("Coefficient shrinkage: vanilla vs Ridge (top 15 |coef|)"); plt.tight_layout(); plt.savefig(C.FIG / "p4_l2_shrinkage.png", dpi=120); plt.close()
    # L1 sparsity path (subsample for speed) + zeroed list at tuned C and at sparse C
    rng = np.random.RandomState(C.SEED); idx = rng.choice(len(D["ytr"]), 60000, replace=False)
    path = []
    for c in (0.001, 0.003, 0.01, 0.03, 0.1):
        mm = LogisticRegression(penalty="l1", solver="liblinear", C=c, max_iter=300).fit(D["Xtr"][idx], D["ytr"][idx])
        path.append({"C": c, "nonzero": int((mm.coef_ != 0).sum()), "zeroed": int((mm.coef_ == 0).sum())})
    pd.DataFrame(path).to_csv(C.TAB / "p4_l1_path.csv", index=False)
    l1 = np.array(M.load_result("LR_L1")["coef"])
    zeroed_tuned = [n for n, c in zip(names, l1) if c == 0]
    sparse = LogisticRegression(penalty="l1", solver="liblinear", C=0.01, max_iter=300).fit(D["Xtr"], D["ytr"])
    zeroed_sparse = [n for n, c in zip(names, sparse.coef_.ravel()) if c == 0]
    json.dump({"coef_l2_norms": norms, "l1_path_subsample": path, "l1_tuned_C": 0.1, "l1_zeroed_at_tuned_C": zeroed_tuned,
               "l1_zeroed_at_C0.01": zeroed_sparse, "n_features": len(names)}, open(C.RES / "regularization_summary.json", "w"), indent=1)
    fig, ax = plt.subplots(figsize=(6, 4)); pp = pd.DataFrame(path)
    ax.semilogx(pp["C"], pp["nonzero"], "o-"); ax.set_xlabel("C (smaller = stronger L1)"); ax.set_ylabel("# non-zero coefficients"); ax.set_title("Lasso sparsity path (60k subsample)")
    plt.tight_layout(); plt.savefig(C.FIG / "p4_l1_sparsity.png", dpi=120); plt.close()
    return norms, zeroed_tuned, zeroed_sparse


def odds_and_errors(D, names, winner):
    r = M.load_result(winner); coef = np.array(r["coef"])
    orr = pd.DataFrame({"feature": names, "coef": coef, "odds_ratio_per_scaled_unit": np.exp(coef)})
    orr["pct_change_in_odds"] = 100 * (orr["odds_ratio_per_scaled_unit"] - 1)
    orr = orr.reindex(orr["coef"].abs().sort_values(ascending=False).index)
    orr.to_csv(C.TAB / "p5_odds_ratios.csv", index=False)
    top = pd.concat([orr[orr.coef > 0].head(10), orr[orr.coef < 0].head(10)]).sort_values("odds_ratio_per_scaled_unit")
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.barh(top["feature"], top["odds_ratio_per_scaled_unit"] - 1, left=1, color=np.where(top["coef"] > 0, "#c44e52", "#4c72b0"))
    ax.axvline(1, color="k"); ax.set_xlabel("odds ratio"); ax.set_title(f"Odds ratios - {SHORT[winner]} (top 10 risk / protective)")
    plt.tight_layout(); plt.savefig(C.FIG / "p5_odds_ratios.png", dpi=120); plt.close()
    # error analysis at tuned threshold on TEST
    p = np.load(C.RES / "preds" / f"{winner}.npz")["pte"]; y = D["yte"]; t = r["threshold_tuned"]
    pred = (p >= t).astype(int); tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    json.dump({"threshold": t, "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}, open(C.RES / "confusion_winner.json", "w"))
    fig, ax = plt.subplots(figsize=(4.5, 4)); sns.heatmap([[tn, fp], [fn, tp]], annot=True, fmt=",", cmap="Blues", cbar=False, ax=ax,
                xticklabels=["pred repay", "pred default"], yticklabels=["actual repay", "actual default"])
    ax.set_title(f"Confusion matrix @ {t:.2f}"); plt.tight_layout(); plt.savefig(C.FIG / "p5_confusion.png", dpi=120); plt.close()
    raw = pd.read_pickle(C.CACHE / "Xte_raw.pkl").reset_index(drop=True)
    e = raw.assign(y=y, pred=pred)
    e["EXT_BIN"] = pd.qcut(e["EXT_SOURCE_MEAN"], 5, duplicates="drop").astype(str)
    rows = []
    for col in ("NAME_INCOME_TYPE", "CODE_GENDER", "NAME_EDUCATION_TYPE", "EXT_BIN"):
        g = e.groupby(e[col].fillna("MISSING")).apply(lambda d: pd.Series({
            "n": len(d), "default_rate": d.y.mean(), "recall": d.pred[d.y == 1].mean() if (d.y == 1).any() else np.nan,
            "flag_rate": d.pred.mean(), "false_neg_rate": 1 - d.pred[d.y == 1].mean() if (d.y == 1).any() else np.nan}), include_groups=False)
        g = g[g.n >= 300].reset_index().rename(columns={col: "level"}); g.insert(0, "segment", col); rows.append(g)
    pd.concat(rows).to_csv(C.TAB / "p5_error_analysis.csv", index=False)
    return orr
