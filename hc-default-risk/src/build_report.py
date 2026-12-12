"""python -m src.build_report  ->  reports/Final_Report.pdf  and README leaderboard"""
import json
import pandas as pd
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.lib.units import cm
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, PageBreak, KeepTogether
from PIL import Image as PILImage
from . import config as C

ss = getSampleStyleSheet()
B = ParagraphStyle("B", parent=ss["BodyText"], fontSize=9.5, leading=13)
SM = ParagraphStyle("SM", parent=B, fontSize=7.5, leading=9)
H1 = ParagraphStyle("H1", parent=ss["Heading1"], fontSize=16, spaceAfter=6)
H2 = ParagraphStyle("H2", parent=ss["Heading2"], fontSize=12, spaceBefore=8, spaceAfter=4)
CAP = ParagraphStyle("CAP", parent=B, fontSize=8, textColor=colors.grey)
W = A4[0] - 3.6 * cm


def P(t, s=B): return Paragraph(t, s)
def fig(name, cap, w=W):
    im = PILImage.open(C.FIG / name); r = im.height / im.width
    return KeepTogether([Image(str(C.FIG / name), width=w, height=w * r), P(cap, CAP), Spacer(1, 6)])


def tbl(df, colw=None, fs=7.5, header_bg="#2c3e50"):
    data = [[Paragraph(f"<b>{c}</b>", ParagraphStyle("h", fontSize=fs, textColor=colors.white, leading=fs + 2)) for c in df.columns]]
    for _, r in df.iterrows():
        data.append([Paragraph(str(v), ParagraphStyle("c", fontSize=fs, leading=fs + 2)) for v in r.values])
    t = Table(data, colWidths=colw, repeatRows=1)
    t.setStyle(TableStyle([("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(header_bg)), ("GRID", (0, 0), (-1, -1), .3, colors.lightgrey),
                           ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f4f6f7")]), ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    return t


def main():
    wd = json.load(open(C.ROOT / "reports" / "work_distribution.json"))
    lb = pd.read_csv(C.TAB / "p5_leaderboard.csv")
    shapes = pd.read_csv(C.TAB / "p1_data_shapes.csv"); split = pd.read_csv(C.TAB / "p1_split_summary.csv")
    anom = pd.read_csv(C.TAB / "p1_days_employed_anomaly.csv").iloc[0]
    audit = pd.read_csv(C.TAB / "p1_missing_audit.csv"); out = pd.read_csv(C.TAB / "p1_outlier_report.csv")
    tests = pd.read_csv(C.TAB / "p2_stat_tests.csv"); corr = pd.read_csv(C.TAB / "p2_target_correlations.csv", index_col=0)
    pairs = pd.read_csv(C.TAB / "p2_high_corr_pairs.csv"); vif = pd.read_csv(C.TAB / "p2_vif.csv", index_col=0)
    feats = pd.read_csv(C.TAB / "p3_engineered_features.csv")
    ols = json.load(open(C.RES / "ols_diagnostics.json")); reg = json.load(open(C.RES / "regularization_summary.json"))
    win = json.load(open(C.RES / "winner.json")); conf = json.load(open(C.RES / "confusion_winner.json"))
    orr = pd.read_csv(C.TAB / "p5_odds_ratios.csv"); err = pd.read_csv(C.TAB / "p5_error_analysis.csv")
    drop = json.load(open(C.RES / "drop_columns.json")); cdrop = json.load(open(C.RES / "collinear_drop.json"))
    p3 = json.load(open(C.RES / "phase3_summary.json"))
    best = lb.iloc[0]
    L = {r["key"] if "key" in r else None: r for _, r in lb.iterrows()}

    S = []
    # ---------------- title + work distribution
    S += [P("Home Credit Default Risk - Leak-Free Binary Classification Pipeline", ParagraphStyle("T", parent=H1, fontSize=20, leading=24)),
          P("Data Science (Fall 2026) - Course Project - FAST-NUCES", B), Spacer(1, 10),
          P("Work Distribution", H1), P(f"Group members: {' and '.join(wd['members'])}", B), Spacer(1, 4),
          tbl(pd.DataFrame(wd["rows"], columns=wd["columns"]), colw=[9 * cm, 4 * cm, 4 * cm], fs=9),
          Spacer(1, 6), P("All members understand and can explain the entire pipeline (cleaning, EDA, modeling, code and presentation).", B), PageBreak()]
    # ---------------- exec summary
    S += [P("Executive summary", H1),
          P(f"We built a leak-free pipeline that predicts payment difficulty (TARGET = 1, {split.default_rate[0]:.2%} of loans) from "
            f"<b>application_train.csv</b> (307,511 x 122). The data were split 70/15/15 (stratified) <i>before</i> any imputer, scaler, encoder or "
            f"threshold was fitted. All preprocessing statistics are learned on training rows only, and re-fitted inside every CV fold.", B), Spacer(1, 4),
          P(f"<b>Result:</b> on the held-out test set the best required model reaches ROC-AUC about 0.754-0.755 (regularised logistic regression and "
            f"random forest are statistically indistinguishable: CV std is about 0.007 while their means differ by less than 0.003). A bonus gradient-boosting "
            f"model reaches {best['Test ROC-AUC']:.3f} (CV {best['CV ROC-AUC (5-fold, mean ± std)']}), a gain of roughly 0.015 AUC over logistic regression. "
            f"The decision tree baseline is weakest (0.730). Accuracy is not reported as a headline metric because the majority-class rule already scores 91.9%.", B),
          Spacer(1, 4),
          P("<b>Main risk drivers:</b> the three external credit scores (EXT_SOURCE_1/2/3), loan size and instalment relative to income, employment/age "
            "(younger and shorter-employed applicants default more), education level and occupation/organisation type.", B)]
    # ---------------- phase 1
    S += [P("Phase 1 - Data cleaning", H1), P("1.1 Data acquisition", H2),
          tbl(shapes.astype(str), colw=[5 * cm, 4 * cm, 4 * cm, 2 * cm], fs=8),
          Spacer(1, 4), P("Both files match the shapes in the brief. HomeCredit_columns_description.csv was used as the data dictionary.", B),
          P("1.2 Anti-leakage split", H2), tbl(split.round(4).astype(str), colw=[4 * cm, 3 * cm, 3 * cm], fs=8),
          P("Stratified on TARGET with a fixed seed. Validation is used for hyper-parameter and threshold selection; test is used once at the end. "
            "Only deterministic, parameter-free fixes (sentinel replacement, sign flips, ratios, log1p) are applied outside the pipeline; every learned "
            "quantity (drop list, medians, winsorisation bounds, encoders, scalers, collinearity filter) comes from the training split.", B),
          P("1.3 Anomalies, encodings and rare categories", H2),
          P(f"<b>DAYS_EMPLOYED = 365243</b> affects {int(anom.n_sentinel_rows):,} training rows ({anom.pct_rows:.1f}%), almost all pensioners "
            f"({anom.income_type_of_sentinel_rows}). It was replaced by NaN and flagged in <b>DAYS_EMPLOYED_ANOM</b>. The flag is informative: default rate "
            f"{anom.default_rate_sentinel:.2%} for flagged rows vs {anom.default_rate_other:.2%} otherwise. DAYS_BIRTH, DAYS_EMPLOYED, DAYS_ID_PUBLISH "
            "(plus DAYS_REGISTRATION and DAYS_LAST_PHONE_CHANGE) were converted to positive years (AGE_YEARS, YEARS_EMPLOYED, ...). CODE_GENDER = 'XNA' (2 training rows) "
            "and NAME_FAMILY_STATUS = 'Unknown' were set to NaN and mode-imputed in-pipeline; very rare levels (e.g. Student, Businessman, Maternity leave income types) "
            "are pooled into an 'infrequent' bucket by the encoder (min frequency 1%).", B),
          P("1.4 Missing-value taxonomy and drop thresholds", H2)]
    mc = audit.mechanism.value_counts().to_dict()
    S += [P(f"Of {len(audit)} columns with nulls: " + ", ".join(f"{v} {k}" for k, v in mc.items()) + ". Method: (i) <b>structural</b> if a single observed level explains "
            f">=70% of the nulls and the null rate in that level is >=99% (OWN_CAR_AGE is null whenever FLAG_OWN_CAR = N; YEARS_EMPLOYED is null for the sentinel/no-employment-phone group); "
            "(ii) <b>MAR</b> if a depth-5 decision tree predicts the null mask from fully-observed columns with CV-AUC >= 0.65 (e.g. the housing-block columns); "
            "(iii) <b>MCAR-like</b> if the mask is unpredictable (AUC < 0.60) and independent of TARGET, or if only a handful of values are null (<0.1%); remaining cases are flagged MAR/MNAR-suspect "
            "(for example EXT_SOURCE_3 and the credit-bureau enquiry columns, whose missingness is weakly predictable but related to default). A caveat: MAR versus MNAR cannot be proven from the observed data; "
            "the tests above are evidence, not proof.", B), Spacer(1, 3),
          tbl(audit.head(14)[["column", "missing_pct", "mechanism", "mask_AUC", "default_rate_if_missing", "default_rate_if_observed"]].round(3).astype(str), fs=7.5),
          Spacer(1, 3),
          P(f"<b>Rules:</b> drop non-structural columns with &gt;60% nulls (imputing the majority of a column would fabricate information) unless they are EXT_SOURCE_* (strong predictors, kept with flags); "
            f"also drop near-constant columns (one value &gt;= 99.9%). This removed {len(drop)} columns (all building-block COMMONAREA/FLOORSMIN/LIVINGAPARTMENTS/NONLIVINGAPARTMENTS/YEARS_BUILD variants, FONDKAPREMONT_MODE, FLAG_MOBIL and 9 sparse FLAG_DOCUMENT columns). "
            "The remaining numeric nulls are median-imputed with binary missingness flags (identical null masks share one flag); categoricals with &gt;5% nulls get an explicit 'MISSING' level, others the mode. "
            "Structural-null columns are imputed but not flagged separately, because DAYS_EMPLOYED_ANOM and FLAG_OWN_CAR already carry that information.", B),
          fig("p1_missing_overview.png", "Figure 1. Missingness by column and mechanism (train).", W * 0.75),
          P("1.5 Outliers", H2),
          tbl(out.round(1).astype(str), fs=7), Spacer(1, 3),
          P("AMT_INCOME_TOTAL has a maximum of 117 million against a 99.9th percentile of 0.9 million (skew 360); AMT_CREDIT is far milder. "
            "Winsorisation at the 0.5th/99.5th training percentiles (a fitted pipeline step) plus log1p on the four monetary amounts brings the skew near zero.", B),
          fig("p1_outliers_log1p.png", "Figure 2. Raw vs log1p distributions.", W * 0.8), PageBreak()]
    # ---------------- phase 2
    ta = pd.read_csv(C.TAB / "p2_accuracy_argument.csv")
    S += [P("Phase 2 - EDA and statistical testing", H1), P("2.1 Target imbalance", H2),
          P(f"Prevalence pi = {ta.value[0]:.4f}; imbalance ratio {ta.value[1]:.1f}:1. For any classifier, accuracy = pi*TPR + (1-pi)*TNR. The trivial rule 'never flag' has TPR = 0, TNR = 1 so accuracy = 1 - pi = {ta.value[2]:.4f}. "
            "A useful model that flags 60% of defaulters at 20% precision has a lower accuracy (about 0.85) because every false alarm costs accuracy, whereas the trivial rule's ROC-AUC is 0.5. "
            "Accuracy therefore rewards ignoring the minority class; we use ROC-AUC (primary), PR-AUC, class-1 precision/recall/F1, log-loss and Brier score.", B),
          fig("p2_target_imbalance.png", "Figure 3. Class split and accuracy of useful models vs the trivial rule.", W * 0.85),
          P("2.2 Univariate and bivariate risk profiling", H2),
          fig("p2_kde_key_features.png", "Figure 4. KDEs by TARGET. EXT_SOURCE scores, age and employment tenure shift clearly towards lower values for defaulters; log income and credit overlap heavily."),
          fig("p2_default_rate_categorical.png", "Figure 5. Default rate with sample counts (dashed = overall rate). Risk is highest for low-skill occupations, lower-secondary education, renters / people living with parents, working-class income types and men; lowest for higher education, pensioners, state servants and revolving loans."),
          P("2.3 Statistical tests", H2),
          P("Chi-square (with Cramer's V) for categoricals and Mann-Whitney U (effect size |2*AUC-1|) for numerics. With 215k rows nearly everything is 'significant', so effect size is what matters.", B),
          tbl(tests.head(12)[["feature", "type", "test", "p_value", "effect_size", "effect_name"]].round(4).astype(str), fs=7.5), Spacer(1, 4),
          P("2.4 Correlation and multicollinearity audit", H2),
          fig("p2_target_correlations.png", "Figure 6. Strongest linear correlations with TARGET: all weak (|r| <= 0.18), led by the three EXT_SOURCE scores.", W * 0.7),
          fig("p2_corr_heatmap.png", "Figure 7. Heatmap of TARGET and its 18 most correlated numeric features.", W * 0.85),
          P(f"{len(pairs)} numeric pairs have |r| > 0.85: the housing AVG/MODE/MEDI triplets (r > 0.98), OBS_30 vs OBS_60 social-circle counts (0.998), and AMT_CREDIT vs AMT_GOODS_PRICE (0.987). "
            f"VIFs reach {vif.VIF.iloc[0]:.0f} (APARTMENTS_AVG). This drives the Phase 3 collinearity filter and motivates Ridge regularisation.", B), PageBreak()]
    # ---------------- phase 3
    S += [P("Phase 3 - Feature engineering, encoding and imbalance handling", H1), P("3.1 Engineered features", H2),
          tbl(feats[["feature", "univariate_AUC", "corr_with_target", "rationale"]].round(3).astype(str), colw=[3.4 * cm, 1.8 * cm, 1.8 * cm, 10 * cm], fs=7.5), Spacer(1, 3),
          P(f"12 features were engineered (financial ratios and aggregations; all stateless, so no leakage). Among them the external-score aggregates are by far the strongest (EXT_SOURCE_MEAN r = -0.22, stronger than any single score), "
            "followed by CREDIT_GOODS_RATIO and ID_AGE_GAP_YEARS. The pure income ratios (CREDIT_INCOME_RATIO, ANNUITY_INCOME_RATIO) are almost uncorrelated with TARGET on their own; "
            "they matter mostly through interactions, which is where tree models gain. EMPLOYED_AGE_RATIO and EXT_SOURCE_GEOMEAN were later removed by the |r| > 0.95 collinearity filter "
            "(they nearly duplicate YEARS_EMPLOYED and EXT_SOURCE_MEAN), leaving 10 engineered features in the model.", B),
          fig("p3_engineered_corr.png", "Figure 8. Engineered features vs TARGET.", W * 0.6),
          P("3.2 Encoding and scaling pipeline (scikit-learn ColumnTransformer)", H2),
          P("<b>Numeric (continuous):</b> winsorise at 0.5/99.5 percentiles -> median imputation -> RobustScaler. <b>Missing flags:</b> de-duplicated binary indicators. <b>Binary columns:</b> mode-imputed, passed through. "
            "<b>Low-cardinality categoricals (13):</b> One-Hot (drop first, levels below 1% pooled). <b>High-cardinality (ORGANIZATION_TYPE, OCCUPATION_TYPE):</b> sklearn TargetEncoder with internal 5-fold cross-fitting "
            "(in-fold target encoding, with smoothing) followed by StandardScaler. "
            f"Raw model input: {p3['n_features_raw']} columns -> {p3['n_features_processed']} processed features. Columns removed by the train-only collinearity filter ({len(cdrop)}): " + ", ".join(cdrop[:8]) + ", ...", B),
          P("3.3 Class-imbalance handling", H2),
          P("Two strategies are compared: no re-weighting (well-calibrated probabilities, thresholds tuned afterwards) and <b>class_weight='balanced'</b> (balanced_subsample for the forest). "
            "Re-weighting leaves ranking quality (ROC-AUC) essentially unchanged but shifts predicted probabilities upward, which inflates log-loss and Brier score (see leaderboard). "
            "We did not use SMOTE or other resampling: it would have to be applied inside each training fold, adds variance, and the threshold tuning on a validation set already addresses the decision problem. "
            "Any resampler would have to be fitted on training folds only.", B), PageBreak()]
    # ---------------- phase 4
    S += [P("Phase 4 - Modeling", H1), P("4.1 Diagnostic experiment: why OLS fails for a binary target", H2),
          P(f"OLS on the 0/1 TARGET gives <b>{ols['test_pct_below_0']:.1f}% of test predictions below 0</b> (minimum {ols['min_pred']:.2f}). No prediction exceeded 1 (maximum {ols['max_pred']:.2f}) because the positive class is rare, "
            f"so the out-of-range problem here is one-sided; it would appear at both ends for a balanced target. Residuals are strongly heteroscedastic: the Breusch-Pagan test gives LM = {ols['breusch_pagan_LM']:,.0f}, p &lt; 1e-300, "
            "and the binned residual variance follows the Bernoulli variance p(1-p), which depends on the mean, violating the constant-variance assumption. "
            f"Outlier sensitivity: in a simple OLS on raw AMT_INCOME_TOTAL, dropping only the 10 largest incomes changes the income coefficient by {ols['income_coef_pct_change_top10_raw']:.0f}% (sign flips); "
            f"with log1p income the change is {ols['income_coef_pct_change_top10_log']:.1f}%. The maximum Cook's distance is {ols['max_cooks_distance']:.1f}. "
            "OLS still ranks reasonably (CV AUC 0.747) but its outputs are not probabilities, so it is excluded from the model selection.", B),
          fig("p4_ols_diagnostics.png", "Figure 9. OLS diagnostics: out-of-range predictions, heteroscedastic residuals, outlier sensitivity."),
          P("4.2 Logistic regression suite", H2),
          P(f"<b>Vanilla</b> (penalty = none, MLE), <b>Ridge</b> (C tuned on validation: plateau for C between 0.1 and 1, AUC 0.7547), and <b>Lasso</b> (liblinear, C = 0.1). "
            f"Shrinkage under multicollinearity: the coefficient vector L2-norm falls from {reg['coef_l2_norms']['vanilla']:.2f} (vanilla) to {reg['coef_l2_norms']['L2 C=0.01']:.2f} (C = 0.01) and {reg['coef_l2_norms']['L2 C=0.001']:.2f} (C = 0.001). "
            f"At the validation-optimal C the penalties barely bind (norm {reg['coef_l2_norms']['L2 C=1 (tuned)']:.2f}), because 215k rows dominate the penalty. "
            f"<b>Lasso sparsity:</b> at tuned C = 0.1, {len(reg['l1_zeroed_at_tuned_C'])} of {reg['n_features']} coefficients are exactly zero (e.g. the housing AVG block, AGE_YEARS, INCOME_PER_PERSON, DAYS_EMPLOYED_ANOM, several missing flags); "
            f"at C = 0.01 it zeroes {len(reg['l1_zeroed_at_C0.01'])} features with only a small AUC loss (0.751 vs 0.754). Zeroing AGE_YEARS does not mean age is irrelevant: it is absorbed by correlated features (YEARS_EMPLOYED, ID_AGE_GAP_YEARS). "
            "Full zeroed list: results/regularization_summary.json.", B),
          fig("p4_tuning_curves.png", "Figure 10. Left: decision tree depth vs AUC (over-fitting beyond depth 6). Right: logistic C vs validation AUC.", W * 0.85),
          fig("p4_l2_shrinkage.png", "Figure 11. Ridge shrinks the largest vanilla coefficients.", W * 0.7),
          fig("p4_l1_sparsity.png", "Figure 12. Lasso path: number of non-zero coefficients vs C (60k-row subsample).", W * 0.5),
          P("4.3 Tree-based models", H2),
          P("<b>Decision tree</b>: depth tuned on validation (best depth 6, min_samples_leaf = 200); deeper trees over-fit (train AUC keeps rising while validation falls). "
            "<b>Random forest</b>: 150 trees, depth 16, min_samples_leaf = 50, sqrt features, 50% bootstrap samples (to fit the compute budget), plus a class-balanced variant. "
            "<b>Bonus:</b> HistGradientBoosting (200 iterations) as a stronger tabular benchmark. Hyper-parameters were tuned on the validation split with small grids, not by nested CV; the CV numbers are therefore slightly optimistic for tuned models.", B), PageBreak()]
    # ---------------- phase 5
    A = lb[["Model", "CV ROC-AUC (5-fold, mean ± std)", "Test ROC-AUC", "Test PR-AUC", "Log-loss", "Brier"]]
    Bt = lb[["Model", "P@0.50", "R@0.50", "F1@0.50", "Tuned thr", "P@tuned", "R@tuned", "F1@tuned"]]
    S += [P("Phase 5 - Evaluation, thresholds and explainability", H1), P("5.1 Mandatory model comparison", H2),
          tbl(A.astype(str), colw=[7.2 * cm, 3.3 * cm, 1.6 * cm, 1.6 * cm, 1.5 * cm, 1.4 * cm], fs=7), Spacer(1, 6),
          tbl(Bt.astype(str), colw=[7.2 * cm, 1.3 * cm, 1.3 * cm, 1.3 * cm, 1.4 * cm, 1.3 * cm, 1.3 * cm, 1.4 * cm], fs=7), Spacer(1, 4),
          P("Precision/recall/F1 are for class 1 (default). Tuned thresholds maximise class-1 F1 on the <b>validation</b> split and are then applied unchanged to the test set. "
            "At the default 0.5 cut-off un-weighted models flag almost nobody (recall about 1%) because predicted default probabilities rarely exceed 0.5; the tuned threshold (about 0.14) lifts recall to 40-48% at 21-25% precision. "
            "Balanced models look better at 0.5 (recall about 0.56-0.69) but have much worse log-loss/Brier because their probabilities are inflated; at their tuned thresholds all models reach a similar F1 (0.28-0.32). "
            f"The CV scores of the logistic variants differ only in the fourth decimal (std about 0.007 across folds), so {win['winner_lr']} being nominally first among them is a tie rather than a real win.", B),
          fig("p5_roc_pr_combined.png", "Figure 13. Combined ROC and PR curves on the test set, logistic regression (solid) vs tree ensembles (dashed)."),
          fig("p5_calibration.png", "Figure 14. Calibration: un-weighted models are well calibrated; balanced variants over-predict risk.", W * 0.5),
          P("5.2 Odds ratios from the winning logistic regression", H2)]
    top = orr.head(12)[["feature", "coef", "odds_ratio_per_scaled_unit", "pct_change_in_odds"]].round(3)
    top.columns = ["feature", "coef", "odds ratio", "% change in odds"]
    S += [P(f"Winner by CV ROC-AUC: <b>{win['winner_lr']}</b>. Numeric features are RobustScaler-ed, so each odds ratio is the multiplicative change in default odds for a one-IQR increase, other features held fixed (flags: 0 to 1).", B),
          tbl(top.astype(str), colw=[7 * cm, 2 * cm, 3 * cm, 3.5 * cm], fs=8), Spacer(1, 3),
          P("<b>Interpretation.</b> Higher external scores are strongly protective (EXT_SOURCE_1: OR 0.38, EXT_SOURCE_3: 0.61, EXT_SOURCE_2: 0.71 per IQR). Lower-secondary education raises the odds by about 32%. "
            "<b>Caution on collinear terms:</b> AMT_CREDIT_LOG has OR 0.32 while AMT_ANNUITY_LOG has OR 2.5. These two are strongly correlated, so their coefficients should be read together as a contrast (a larger loan at a given instalment means a longer term, which is lower-risk per CREDIT_TERM), not as 'bigger loans are safer'. "
            "Similarly FLAG_EMP_PHONE and NAME_INCOME_TYPE_Pensioner overlap. Odds ratios describe association, not causation, and no confidence intervals are reported.", B),
          fig("p5_odds_ratios.png", "Figure 15. Largest risk-increasing and protective odds ratios.", W * 0.7),
          P("5.3 Error analysis", H2),
          P(f"At the tuned threshold ({conf['threshold']:.2f}) the winning model on the test set yields TP = {conf['TP']:,}, FN = {conf['FN']:,}, FP = {conf['FP']:,}, TN = {conf['TN']:,}: "
            f"it catches {conf['TP'] / (conf['TP'] + conf['FN']):.0%} of defaulters but only {conf['TP'] / (conf['TP'] + conf['FP']):.0%} of flagged loans actually default. "
            "The table shows segment behaviour (flag rate and false-negative rate).", B)]
    e2 = err[err.segment.isin(["EXT_BIN", "NAME_INCOME_TYPE", "CODE_GENDER"])][["segment", "level", "n", "default_rate", "flag_rate", "false_neg_rate"]].round(3)
    S += [tbl(e2.astype(str), fs=7), Spacer(1, 3),
          P("Missed defaulters concentrate where the external scores look healthy, which is expected because those scores drive the model. Business trade-off: the threshold encodes the cost ratio of a missed default to a rejected good borrower; "
            "F1 weights both errors equally, so a lender with a higher loss-given-default should choose a lower threshold.", B),
          fig("p5_confusion.png", "Figure 16. Confusion matrix on the test set.", W * 0.4), PageBreak(),
          P("Limitations and reproducibility", H1),
          P("<b>Limitations.</b> Only application_train.csv is used (no bureau / previous-application tables, which are known to lift AUC substantially). Hyper-parameters were tuned on a single validation split, not nested CV. "
            "The random forest uses 50% bootstrap samples and 150 trees to fit the compute budget. Missingness mechanisms are inferred, not proven. Fairness was not evaluated; gender and age are used as features and a deployed credit model would need an adverse-impact review. "
            "The optional application_test.csv has no labels, so it was only passed through the pipeline as a shape check.", B), Spacer(1, 4),
          P("<b>Reproduce.</b> Place the three CSVs in data/raw/ (download from Google Classroom; they are git-ignored), pip install -r requirements.txt, then run: "
            "python -m src.run_phase1; python -m src.run_phase2; python -m src.run_phase3; python -m src.run_models --stage tune|cv|final; python -m src.run_phase5; python -m src.build_report. "
            "Total runtime is about 25 minutes on one CPU core.", B)]
    SimpleDocTemplate(str(C.ROOT / "reports" / "Final_Report.pdf"), pagesize=A4, leftMargin=1.8 * cm, rightMargin=1.8 * cm,
                      topMargin=1.6 * cm, bottomMargin=1.6 * cm, title="Home Credit Default Risk - Final Report").build(S)

    # README
    md = lb[["Model", "CV ROC-AUC (5-fold, mean ± std)", "Test ROC-AUC", "F1@tuned", "Log-loss", "Brier"]].to_markdown(index=False) if hasattr(lb, "to_markdown") else lb.to_string()
    readme = f"""# Home Credit Default Risk - Leak-Free Classification Pipeline

Data Science course project (Fall 2026, FAST-NUCES) by Ume Habiba and Nouman Hadier - https://github.com/UmeHabiba2416 Predicts `TARGET` (payment difficulty) from `application_train.csv`.

## Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```
## Dataset download (raw CSVs are NOT committed)
Download `home-credit-default-risk.zip` from Google Classroom and place `application_train.csv`, `application_test.csv`
and `HomeCredit_columns_description.csv` in `data/raw/` (the `data/` folder is in `.gitignore`).
Expected shapes: train 307,511 x 122; test 48,744 x 121.

## Run order
```bash
python -m src.run_phase1                      # clean + stratified split + audits
python -m src.run_phase2                      # EDA + statistical tests
python -m src.run_phase3                      # features + preprocessing + CV fold caches
python -m src.run_models --stage tune         # hyper-parameters (validation split)
python -m src.run_models --stage cv           # 5-fold stratified CV (train)
python -m src.run_models --stage final        # fit on train, evaluate val/test
python -m src.run_phase5                      # diagnostics, leaderboard, plots
python -m src.build_report                    # reports/Final_Report.pdf
```
Notebooks in `notebooks/` walk through each phase and read the saved results.

## Layout
`src/` modular code | `notebooks/` | `reports/` (PDF, figures, tables) | `slides/` | `results/` (metrics, predictions) | `data/` (git-ignored)

## Leaderboard (held-out test set)
{md}

Thresholds: class-1 F1 maximised on the validation split. Accuracy is deliberately not reported (majority-class rule = 91.9%).
"""
    open(C.ROOT / "README.md", "w").write(readme)
    print("report + README built")


if __name__ == "__main__":
    main()
