"""Phase 2 - EDA & statistical testing (TRAIN split only)."""
import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from statsmodels.stats.outliers_influence import variance_inflation_factor

from . import config as C

sns.set_theme(style="whitegrid", context="notebook")
KEY_CONT = ["AGE_YEARS", "YEARS_EMPLOYED", "AMT_INCOME_TOTAL", "AMT_CREDIT", "AMT_ANNUITY",
            "EXT_SOURCE_1", "EXT_SOURCE_2", "EXT_SOURCE_3"]
KEY_CAT = ["NAME_CONTRACT_TYPE", "CODE_GENDER", "NAME_EDUCATION_TYPE", "NAME_INCOME_TYPE",
           "NAME_FAMILY_STATUS", "OCCUPATION_TYPE", "ORGANIZATION_TYPE", "NAME_HOUSING_TYPE", "FLAG_OWN_CAR"]


def target_imbalance(train):
    vc = train[C.TARGET].value_counts().sort_index()
    pi = vc[1] / vc.sum()
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].bar(["Repaid (0)", "Default (1)"], vc.values, color=["#4c72b0", "#c44e52"])
    for i, v in enumerate(vc.values):
        ax[0].text(i, v, f"{v:,}\n({v / vc.sum():.2%})", ha="center", va="bottom")
    ax[0].set_ylim(0, vc.max() * 1.2); ax[0].set_title("TARGET class split (train)")
    # accuracy vs a useful-but-imperfect model
    N = 1000; P = pi * N
    scen = []
    scen.append(("Always predict 0", 0.0, np.nan))
    for rec, prec in [(0.60, 0.20), (0.70, 0.17), (0.50, 0.25)]:
        tp = rec * P; fp = tp * (1 - prec) / prec; acc = (N - P - fp + tp) / N
        scen.append((f"Recall {rec:.0%}, precision {prec:.0%}", rec, acc))
    acc_base = 1 - pi
    labels = [s[0] for s in scen]; accs = [acc_base] + [s[2] for s in scen[1:]]
    ax[1].barh(labels[::-1], accs[::-1], color=["#55a868"] * 3 + ["#c44e52"])
    ax[1].set_xlim(0.7, 1); ax[1].set_xlabel("Accuracy")
    for i, a in enumerate(accs[::-1]):
        ax[1].text(a, i, f" {a:.3f}", va="center")
    ax[1].set_title("Accuracy rewards ignoring defaulters")
    plt.tight_layout(); plt.savefig(C.FIG / "p2_target_imbalance.png", dpi=130); plt.close()
    tab = pd.DataFrame({"quantity": ["Prevalence pi = P(TARGET=1)", "Imbalance ratio (0:1)",
                                     "Accuracy of 'always predict 0' = 1 - pi", "Recall of that rule", "ROC-AUC of that rule"],
                        "value": [pi, vc[0] / vc[1], 1 - pi, 0.0, 0.5]})
    tab.to_csv(C.TAB / "p2_accuracy_argument.csv", index=False)
    return tab


def kde_panels(train):
    fig, axs = plt.subplots(2, 4, figsize=(18, 7))
    for ax, c in zip(axs.ravel(), KEY_CONT):
        d = train[[c, C.TARGET]].dropna()
        x = np.log1p(d[c]) if c.startswith("AMT_") else d[c]
        for t, col, lab in ((0, "#4c72b0", "Repaid"), (1, "#c44e52", "Default")):
            sns.kdeplot(x[d[C.TARGET] == t], ax=ax, color=col, fill=True, alpha=.25, label=lab, common_norm=False)
        ax.set_title(("log1p " if c.startswith("AMT_") else "") + c); ax.set_xlabel("")
    axs[0, 0].legend()
    plt.suptitle("Distributions of key continuous features by TARGET", y=1.01)
    plt.tight_layout(); plt.savefig(C.FIG / "p2_kde_key_features.png", dpi=120, bbox_inches="tight"); plt.close()


def default_rate_bars(train, min_n=500):
    base = train[C.TARGET].mean()
    fig, axs = plt.subplots(3, 3, figsize=(19, 14))
    rows = []
    for ax, c in zip(axs.ravel(), KEY_CAT):
        g = train.assign(**{c: train[c].fillna("MISSING")}).groupby(c)[C.TARGET].agg(["mean", "count"])
        g = g[g["count"] >= min_n].sort_values("mean", ascending=False)
        if len(g) > 12:
            g = g.head(12)
        ax.bar(range(len(g)), g["mean"], color="#c44e52", alpha=.8)
        ax.axhline(base, color="k", ls="--", lw=1)
        for i, (m, n) in enumerate(zip(g["mean"], g["count"])):
            ax.text(i, m, f"n={n:,}", ha="center", va="bottom", fontsize=7, rotation=90)
        ax.set_xticks(range(len(g))); ax.set_xticklabels([str(i)[:18] for i in g.index], rotation=60, ha="right", fontsize=8)
        ax.set_ylim(0, g["mean"].max() * 1.35); ax.set_title(f"Default rate by {c}")
        for lvl, r in g.iterrows():
            rows.append({"feature": c, "level": lvl, "n": int(r["count"]), "default_rate": r["mean"]})
    axs[0, 0].text(0.98, 0.02, "dashed = overall rate", transform=axs[0, 0].transAxes, ha="right", fontsize=8)
    plt.tight_layout(); plt.savefig(C.FIG / "p2_default_rate_categorical.png", dpi=110); plt.close()
    pd.DataFrame(rows).to_csv(C.TAB / "p2_default_rates_by_level.csv", index=False)


def stat_tests(train):
    """Chi-square + Cramer's V for categoricals; Mann-Whitney U + effect size for numerics."""
    rows = []
    cats = [c for c in train.select_dtypes(include=["object", "string"]).columns]
    for c in cats:
        ct = pd.crosstab(train[c].fillna("MISSING"), train[C.TARGET])
        chi2, p, dof, _ = stats.chi2_contingency(ct)
        v = np.sqrt(chi2 / (ct.values.sum() * (min(ct.shape) - 1)))
        rows.append({"feature": c, "type": "categorical", "test": "chi-square", "statistic": chi2,
                     "p_value": p, "effect_size": v, "effect_name": "Cramer's V"})
    nums = [c for c in train.select_dtypes("number").columns if c not in (C.TARGET, C.ID)]
    y = train[C.TARGET]
    for c in nums:
        a, b = train.loc[y == 0, c].dropna(), train.loc[y == 1, c].dropna()
        if len(a) < 50 or len(b) < 50 or train[c].nunique() < 2:
            continue
        u, p = stats.mannwhitneyu(a, b, alternative="two-sided")
        auc = u / (len(a) * len(b))            # P(X_repaid > X_default)
        rows.append({"feature": c, "type": "numeric", "test": "Mann-Whitney U", "statistic": u,
                     "p_value": p, "effect_size": abs(auc - 0.5) * 2, "effect_name": "|2*AUC-1|"})
    t = pd.DataFrame(rows).sort_values("effect_size", ascending=False)
    t["significant_0.001"] = t["p_value"] < 1e-3
    t.to_csv(C.TAB / "p2_stat_tests.csv", index=False)
    return t


def correlations(train, k=10):
    num = train.select_dtypes("number").drop(columns=[C.ID])
    corr_t = num.corr()[C.TARGET].drop(C.TARGET).dropna().sort_values()
    top = pd.concat([corr_t.head(k), corr_t.tail(k)])
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.barh(top.index, top.values, color=np.where(top.values > 0, "#c44e52", "#4c72b0"))
    ax.set_title(f"Top {k} negative / positive Pearson correlations with TARGET"); ax.set_xlabel("r")
    plt.tight_layout(); plt.savefig(C.FIG / "p2_target_correlations.png", dpi=130); plt.close()
    corr_t.rename("pearson_r").sort_values(key=abs, ascending=False).to_csv(C.TAB / "p2_target_correlations.csv")
    feats = corr_t.abs().sort_values(ascending=False).head(18).index.tolist()
    fig, ax = plt.subplots(figsize=(11, 9))
    sns.heatmap(num[feats + [C.TARGET]].corr(), annot=True, fmt=".2f", cmap="RdBu_r", center=0, ax=ax,
                annot_kws={"size": 7}, cbar_kws={"shrink": .7})
    ax.set_title("Correlation heatmap: TARGET and its 18 most correlated numeric features")
    plt.tight_layout(); plt.savefig(C.FIG / "p2_corr_heatmap.png", dpi=120); plt.close()
    return corr_t


def multicollinearity(train, thresh=0.85, n=20000):
    num = train.select_dtypes("number").drop(columns=[C.ID, C.TARGET])
    cont = [c for c in num if num[c].nunique() > 2]
    cm = num[cont].corr().abs()
    pairs = [(a, b, num[a].corr(num[b])) for i, a in enumerate(cont) for b in cont[i + 1:] if cm.loc[a, b] > thresh]
    pairs = pd.DataFrame(pairs, columns=["feature_a", "feature_b", "pearson_r"]).sort_values("pearson_r", key=abs, ascending=False)
    pairs.to_csv(C.TAB / "p2_high_corr_pairs.csv", index=False)
    X = num[cont].sample(n, random_state=C.SEED)
    X = X.fillna(X.median())
    X = X.loc[:, X.std() > 0]
    X = (X - X.mean()) / X.std()
    vif = pd.Series([variance_inflation_factor(X.values, i) for i in range(X.shape[1])], index=X.columns, name="VIF")
    vif = vif.sort_values(ascending=False)
    vif.to_csv(C.TAB / "p2_vif.csv")
    return pairs, vif
