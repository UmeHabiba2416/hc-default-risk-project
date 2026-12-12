"""Phase 4 - model registry, tuning (on VALIDATION), 5-fold CV (on TRAIN), final fit."""
import json, time
import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.metrics import (roc_auc_score, average_precision_score, log_loss, brier_score_loss,
                             precision_recall_fscore_support, precision_recall_curve)
from . import config as C

S = C.SEED
# name -> (display name, factory(**params), default params, tuning grid)
REGISTRY = {
    "OLS": ("OLS Linear Regression (diagnostic only; clipped to [0,1])",
            lambda **p: LinearRegression(), {}, {}),
    "LR_vanilla": ("Logistic Regression, no penalty (MLE), no class weights",
                   lambda **p: LogisticRegression(penalty=None, max_iter=500), {}, {}),
    "LR_L2": ("Logistic Regression, L2 (Ridge), tuned C, no class weights",
              lambda C=0.1, **p: LogisticRegression(C=C, max_iter=500), {"C": 0.1},
              {"C": [1e-4, 1e-3, 1e-2, 1e-1, 1]}),
    "LR_L2_bal": ("Logistic Regression, L2 (Ridge), tuned C, class_weight='balanced'",
                  lambda C=0.1, **p: LogisticRegression(C=C, class_weight="balanced", max_iter=500), {"C": 0.1},
                  {"C": [1e-4, 1e-3, 1e-2, 1e-1, 1]}),
    "LR_L1": ("Logistic Regression, L1 (Lasso), tuned C, no class weights",
              lambda C=0.01, **p: LogisticRegression(penalty="l1", solver="liblinear", C=C, tol=1e-4, max_iter=500),
              {"C": 0.01}, {"C": [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]}),
    "DT": ("Decision Tree, depth-constrained, min_samples_leaf=200",
           lambda max_depth=5, **p: DecisionTreeClassifier(max_depth=max_depth, min_samples_leaf=200, random_state=S),
           {"max_depth": 5}, {"max_depth": [2, 3, 4, 5, 6, 8, 10, 14]}),
    "RF": ("Random Forest, 150 trees, tuned depth/leaf, no class weights",
           lambda max_depth=12, min_samples_leaf=100, **p: RandomForestClassifier(
               n_estimators=150, max_depth=max_depth, min_samples_leaf=min_samples_leaf, max_features="sqrt",
               max_samples=0.5, n_jobs=1, random_state=S),
           {"max_depth": 12, "min_samples_leaf": 100},
           {"max_depth": [8, 12, 16], "min_samples_leaf": [50, 200]}),
    "RF_bal": ("Random Forest, 150 trees, class_weight='balanced_subsample'",
               lambda max_depth=12, min_samples_leaf=100, **p: RandomForestClassifier(
                   n_estimators=150, max_depth=max_depth, min_samples_leaf=min_samples_leaf, max_features="sqrt",
                   max_samples=0.5, class_weight="balanced_subsample", n_jobs=1, random_state=S),
               {"max_depth": 12, "min_samples_leaf": 100}, {}),
    "HGB": ("Hist. Gradient Boosting (bonus), 200 iters, lr=0.06, leaf=31, L2=1",
            lambda **p: HistGradientBoostingClassifier(max_iter=200, learning_rate=0.06, max_leaf_nodes=31,
                                                       min_samples_leaf=100, l2_regularization=1.0, random_state=S),
            {}, {}),
}


def _load(name):
    return np.load(C.CACHE / name, mmap_mode=None)


def data():
    return {k: _load(f"{k}.npy") for k in ("Xtr", "Xva", "Xte", "ytr", "yva", "yte")}


def predict(model, X):
    if hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    return np.clip(model.predict(X), 0.0, 1.0)        # OLS: forced into [0,1] only for scoring


def path(name):
    return C.RES / "models" / f"{name}.json"


def load_result(name):
    p = path(name)
    return json.load(open(p)) if p.exists() else {"model": name, "display": REGISTRY[name][0]}


def save_result(name, d):
    json.dump(d, open(path(name), "w"), indent=1, default=float)


# ----------------------------------------------------------------- tuning
def tune(name, D=None):
    D = D or data()
    disp, fac, default, grid = REGISTRY[name]
    r = load_result(name)
    if not grid:
        r["params"] = default; save_result(name, r); return r
    from itertools import product
    keys = list(grid)
    rows = r.get("tuning", [])
    done = {tuple(x[k] for k in keys) for x in rows}
    for vals in product(*grid.values()):
        if vals in done:
            continue
        p = dict(zip(keys, vals)); t = time.time()
        m = fac(**p).fit(D["Xtr"], D["ytr"])
        row = {**p, "val_auc": roc_auc_score(D["yva"], predict(m, D["Xva"])),
               "train_auc": roc_auc_score(D["ytr"], predict(m, D["Xtr"])), "sec": time.time() - t}
        rows.append(row); print(name, row, flush=True)
        r["tuning"] = rows; save_result(name, r)          # resumable
    best = max(rows, key=lambda r_: r_["val_auc"])
    r["params"] = {k: best[k] for k in keys}
    save_result(name, r)
    return r


# --------------------------------------------------------------------- CV
def cv(name):
    disp, fac, _, _ = REGISTRY[name]
    r = load_result(name)
    params = r.get("params", REGISTRY[name][2])
    ytr = np.load(C.CACHE / "ytr.npy")
    aucs = r.get("cv_auc", [])
    for k in range(len(aucs), 5):
        a = np.load(C.CACHE / f"fold{k}_tr.npy"); b = np.load(C.CACHE / f"fold{k}_va.npy")
        itr, iva = np.load(C.CACHE / f"fold{k}_itr.npy"), np.load(C.CACHE / f"fold{k}_iva.npy")
        m = fac(**params).fit(a, ytr[itr])
        aucs.append(float(roc_auc_score(ytr[iva], predict(m, b))))
        print(name, "fold", k, round(aucs[-1], 4), flush=True)
        r["cv_auc"] = aucs; save_result(name, r)
    r["cv_auc_mean"], r["cv_auc_std"] = float(np.mean(aucs)), float(np.std(aucs, ddof=1))
    save_result(name, r)
    return r


# -------------------------------------------------------------- final fit
def threshold_max_f1(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr[:-1] * rc[:-1] / np.clip(pr[:-1] + rc[:-1], 1e-12, None)
    i = int(np.argmax(f1))
    return float(th[i]), float(f1[i])


def prf(y, p, t):
    pred = (p >= t).astype(int)
    pr, rc, f1, _ = precision_recall_fscore_support(y, pred, labels=[1], zero_division=0)
    return float(pr[0]), float(rc[0]), float(f1[0]), int(pred.sum())


def metrics_block(y, p, t_tuned):
    pc = np.clip(p, 1e-6, 1 - 1e-6)
    out = {"roc_auc": float(roc_auc_score(y, p)), "pr_auc": float(average_precision_score(y, p)),
           "log_loss": float(log_loss(y, pc)), "brier": float(brier_score_loss(y, pc))}
    for tag, t in (("t050", 0.5), ("tuned", t_tuned)):
        P, R, F, npos = prf(y, p, t)
        out.update({f"precision_{tag}": P, f"recall_{tag}": R, f"f1_{tag}": F, f"n_pred_pos_{tag}": npos})
    return out


def final(name, D=None):
    D = D or data()
    disp, fac, _, _ = REGISTRY[name]
    r = load_result(name)
    params = r.get("params", REGISTRY[name][2])
    t0 = time.time()
    m = fac(**params).fit(D["Xtr"], D["ytr"])
    pva, pte = predict(m, D["Xva"]), predict(m, D["Xte"])
    th, f1v = threshold_max_f1(D["yva"], pva)                # tuned on VALIDATION only
    r["threshold_tuned"], r["val_f1_at_tuned"] = th, f1v
    r["val"] = metrics_block(D["yva"], pva, th)
    r["test"] = metrics_block(D["yte"], pte, th)
    r["fit_seconds"] = time.time() - t0
    if hasattr(m, "coef_"):
        r["coef"] = [float(x) for x in m.coef_.ravel()]; r["intercept"] = float(np.ravel(m.intercept_)[0])
    elif name == "OLS":
        r["coef"] = [float(x) for x in m.coef_.ravel()]; r["intercept"] = float(m.intercept_)
    if hasattr(m, "feature_importances_"):
        r["feature_importance"] = [float(x) for x in m.feature_importances_]
    np.savez_compressed(C.RES / "preds" / f"{name}.npz", pva=pva, pte=pte)
    save_result(name, r)
    print(name, "test AUC", round(r["test"]["roc_auc"], 4), "thr", round(th, 3), flush=True)
    return r
