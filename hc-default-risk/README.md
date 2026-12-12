# Home Credit Default Risk - Leak-Free Classification Pipeline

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
| Model                                                              | CV ROC-AUC (5-fold, mean ± std)   |   Test ROC-AUC |   F1@tuned |   Log-loss |   Brier |
|:-------------------------------------------------------------------|:----------------------------------|---------------:|-----------:|-----------:|--------:|
| Hist. Gradient Boosting (bonus), 200 iters, lr=0.06, leaf=31, L2=1 | 0.7618 ± 0.0065                   |         0.7696 |      0.318 |     0.2429 |  0.0672 |
| Logistic Regression, L1 (Lasso), tuned C, no class weights         | 0.7499 ± 0.0070                   |         0.7542 |      0.304 |     0.2473 |  0.068  |
| Logistic Regression, no penalty (MLE), no class weights            | 0.7499 ± 0.0070                   |         0.7544 |      0.308 |     0.2473 |  0.068  |
| Logistic Regression, L2 (Ridge), tuned C, no class weights         | 0.7499 ± 0.0070                   |         0.7544 |      0.303 |     0.2472 |  0.068  |
| Logistic Regression, L2 (Ridge), tuned C, class_weight='balanced'  | 0.7498 ± 0.0069                   |         0.7547 |      0.306 |     0.5894 |  0.2018 |
| Random Forest, 150 trees, class_weight='balanced_subsample'        | 0.7482 ± 0.0067                   |         0.7549 |      0.305 |     0.4987 |  0.1617 |
| OLS Linear Regression (diagnostic only; clipped to [0,1])          | 0.7474 ± 0.0070                   |         0.7519 |      0.299 |     0.2662 |  0.069  |
| Random Forest, 150 trees, tuned depth/leaf, no class weights       | 0.7470 ± 0.0062                   |         0.7543 |      0.305 |     0.2486 |  0.0684 |
| Decision Tree, depth-constrained, min_samples_leaf=200             | 0.7234 ± 0.0076                   |         0.7296 |      0.282 |     0.2537 |  0.0694 |

Thresholds: class-1 F1 maximised on the validation split. Accuracy is deliberately not reported (majority-class rule = 91.9%).
