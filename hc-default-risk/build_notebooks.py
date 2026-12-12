"""Generates the notebooks in notebooks/ (run once: python build_notebooks.py)."""
import nbformat as nbf
from pathlib import Path

HDR = "import sys; sys.path.insert(0, '..')\nimport warnings; warnings.filterwarnings('ignore')\nimport pandas as pd, numpy as np, json\nfrom IPython.display import Image, display\nfrom src import config as C\npd.set_option('display.width', 200, 'display.max_columns', 30)\n"
def nb(name, cells):
    n = nbf.v4.new_notebook(); n.cells = [nbf.v4.new_markdown_cell(c[1]) if c[0] == "m" else nbf.v4.new_code_cell(c[1]) for c in cells]
    n.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    nbf.write(n, Path("notebooks") / name)

nb("01_data_cleaning.ipynb", [
 ("m", "# Phase 1 - Data cleaning (leak-free)\nOrder of operations: **load -> verify shapes -> stratified split -> stateless fixes -> audits learned on TRAIN only**.\nFull run: `python -m src.run_phase1` (about 70 s; the missing-value audit is the slow part)."),
 ("c", HDR + "from src import data_cleaning as dc\ntr, te, desc, shapes = dc.load_raw()\nshapes"),
 ("c", "train, val, test = dc.stratified_split(tr)\npd.DataFrame({'rows':[len(train),len(val),len(test)], 'default_rate':[d.TARGET.mean() for d in (train,val,test)]}, index=['train','val','test'])"),
 ("m", "## DAYS_EMPLOYED sentinel, negative days, XNA"),
 ("c", "clean = dc.clean_stateless(train)\nprint('sentinel rows (raw):', (train.DAYS_EMPLOYED==dc.SENTINEL).sum(), '| flagged:', clean.DAYS_EMPLOYED_ANOM.sum())\nprint('XNA gender raw:', (train.CODE_GENDER=='XNA').sum(), '-> NaN now:', clean.CODE_GENDER.isna().sum())\nclean[['AGE_YEARS','YEARS_EMPLOYED','YEARS_ID_PUBLISH']].describe().round(2)"),
 ("m", "## Missing-value taxonomy (computed on TRAIN; saved by `run_phase1`)"),
 ("c", "audit = pd.read_csv(C.TAB/'p1_missing_audit.csv')\nprint(audit.mechanism.value_counts())\naudit[['column','missing_pct','mechanism','mask_AUC','evidence']].head(20).round(2)"),
 ("c", "print('Dropped columns:', json.load(open(C.RES/'drop_columns.json')))\ndisplay(Image(str(C.FIG/'p1_missing_overview.png')))"),
 ("m", "## Outliers"),
 ("c", "display(pd.read_csv(C.TAB/'p1_outlier_report.csv').round(2).T)\ndisplay(Image(str(C.FIG/'p1_outliers_log1p.png')))"),
])
nb("02_eda.ipynb", [
 ("m", "# Phase 2 - EDA & statistical testing (TRAIN only)\nFull run: `python -m src.run_phase2`."),
 ("c", HDR + "from src import eda\ntrain = pd.read_pickle(C.DATA_PROC/'train_clean.pkl')\neda.target_imbalance(train).round(4)"),
 ("c", "display(Image(str(C.FIG/'p2_target_imbalance.png')))"),
 ("m", "**Why accuracy is invalid.** With prevalence pi = 8.07%, the rule 'predict 0 for everyone' has accuracy 1 - pi = 91.9%, recall 0 and ROC-AUC 0.5. A genuinely useful model (e.g. recall 60%, precision 20%) scores *lower* accuracy (~85%) because every flagged non-defaulter counts as an error. Accuracy rewards ignoring the minority class."),
 ("c", "display(Image(str(C.FIG/'p2_kde_key_features.png')))\ndisplay(Image(str(C.FIG/'p2_default_rate_categorical.png')))"),
 ("c", "pd.read_csv(C.TAB/'p2_stat_tests.csv').head(15).round(4)"),
 ("c", "display(Image(str(C.FIG/'p2_target_correlations.png')))\ndisplay(Image(str(C.FIG/'p2_corr_heatmap.png')))\ndisplay(pd.read_csv(C.TAB/'p2_high_corr_pairs.csv').head(12).round(3))\npd.read_csv(C.TAB/'p2_vif.csv', index_col=0).head(10).round(1)"),
])
nb("03_feature_engineering.ipynb", [
 ("m", "# Phase 3 - Feature engineering, encoding, scaling\nFull run: `python -m src.run_phase3` (also caches the 5 CV folds; the preprocessor is **re-fit inside each training fold**)."),
 ("c", HDR + "pd.read_csv(C.TAB/'p3_engineered_features.csv').drop(columns='rationale').round(3)"),
 ("c", "for _, r in pd.read_csv(C.TAB/'p3_engineered_features.csv').iterrows(): print(f\"{r.feature:22s} {r.rationale}\")\ndisplay(Image(str(C.FIG/'p3_engineered_corr.png')))"),
 ("c", "from src import preprocessing as pp\nX = pd.read_pickle(C.CACHE/'Xtr_raw.pkl')\nstruct = json.load(open(C.RES/'structural_null_cols.json'))['structural_null_cols']\nct = pp.build_preprocessor(X, struct)\nct   # ColumnTransformer: num(clip->median->Robust) | miss flags | bin | OHE | in-fold TargetEncoder"),
 ("c", "print('Collinear columns dropped (|r|>0.95, train):', json.load(open(C.RES/'collinear_drop.json')))\nprint(json.load(open(C.RES/'phase3_summary.json')))"),
])
nb("04_modeling.ipynb", [
 ("m", "# Phase 4 - Modeling\nHyper-parameters tuned on the **validation split**; 5-fold stratified CV on **train**; test set touched once at the end.\nRun: `python -m src.run_models --stage tune|cv|final --models ...`"),
 ("c", HDR + "from src import models as M\nfrom src import evaluation as E"),
 ("m", "## 4.1 Why OLS fails on a binary target"),
 ("c", "d = json.load(open(C.RES/'ols_diagnostics.json'))\n{k: round(v,4) for k,v in d.items()}"),
 ("c", "display(Image(str(C.FIG/'p4_ols_diagnostics.png')))"),
 ("m", "## 4.2 Logistic suite: vanilla vs Ridge vs Lasso"),
 ("c", "display(Image(str(C.FIG/'p4_tuning_curves.png')))\nreg = json.load(open(C.RES/'regularization_summary.json'))\nprint('coef L2-norms:', reg['coef_l2_norms'])\nprint(len(reg['l1_zeroed_at_tuned_C']), 'of', reg['n_features'], 'coefficients zeroed by Lasso at tuned C=0.1;', len(reg['l1_zeroed_at_C0.01']), 'at C=0.01')\ndisplay(Image(str(C.FIG/'p4_l2_shrinkage.png')))\ndisplay(Image(str(C.FIG/'p4_l1_sparsity.png')))"),
 ("m", "## 4.3 Trees"),
 ("c", "for n in ['DT','RF']: print(n, M.load_result(n)['params'])\npd.DataFrame(M.load_result('RF')['tuning']).round(4)"),
])
nb("05_evaluation.ipynb", [
 ("m", "# Phase 5 - Evaluation, thresholds, explainability\nRun: `python -m src.run_phase5`. Thresholds are tuned for max class-1 F1 on the **validation** split and then applied to the test set."),
 ("c", HDR + "pd.read_csv(C.TAB/'p5_leaderboard.csv')"),
 ("c", "display(Image(str(C.FIG/'p5_roc_pr_combined.png')))\ndisplay(Image(str(C.FIG/'p5_calibration.png')))"),
 ("c", "w = json.load(open(C.RES/'winner.json')); print(w)\ndisplay(Image(str(C.FIG/'p5_odds_ratios.png')))\npd.read_csv(C.TAB/'p5_odds_ratios.csv').head(15).round(3)"),
 ("c", "print(json.load(open(C.RES/'confusion_winner.json')))\ndisplay(Image(str(C.FIG/'p5_confusion.png')))\npd.read_csv(C.TAB/'p5_error_analysis.csv').round(3)"),
])
print("notebooks written")
