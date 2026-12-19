# Project report

## Submission details

- Project title: Predicting employee attrition for early HR intervention (IBM HR Analytics)
- Target level (A, B, or D): **A**
- Kaggle competition or dataset URL: https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset
- Repository URL: https://github.com/yerikken1/itb-3004-kaggle-final-project

Follow the submission steps in [README.md](README.md). Main notebook: [notebooks/01_project.ipynb](notebooks/01_project.ipynb).

## Prediction task and data

- **Question:** which employees are at risk of leaving the company?
- **Intended use:** an HR team ranks employees by risk and offers early, supportive action (a conversation, workload review). Not for penalties or automated decisions.
- **Target:** `Attrition` (Yes = 1, No = 0), binary classification.
- **Unit of observation:** one employee (one row, one snapshot).
- **Size:** 1470 rows; 237 left (16.1%).
- **Source terms:** the Kaggle page lists the licence as "Database: Open Database, Contents: Database Contents" and describes the data as a fictional data set created by IBM data scientists (*verify on Kaggle page*). The CSV is not committed to this repository.
- **How to get the data:** download from the Kaggle URL above, or run `kaggle datasets download -d pavansubhasht/ibm-hr-analytics-attrition-dataset` (needs the Kaggle CLI and your own API token), then unzip so that `data/WA_Fn-UseC_-HR-Employee-Attrition.csv` exists.

## Data preparation and split

**Issues and handling**
- No missing values and no duplicated rows, so no imputation.
- Dropped `EmployeeCount`, `Over18`, `StandardHours` (constant) and `EmployeeNumber` (identifier).
- Class imbalance (16.1% positive): stratified splits, ROC-AUC and PR-AUC instead of accuracy, threshold chosen on training data.
- Outliers in income and tenure are plausible values and are kept ([table](reports/tables/outliers.csv), [plot](reports/figures/outlier_boxplots.png)).
- Numeric features are standardised; categorical features are one-hot encoded.

**Split.** Stratified random 80/20 split, seed 42, made once: train 1176 rows (190 leavers, 16.2%), test 294 rows (47 leavers, 16.0%). There is no time column and no repeated employee, so no time-based or group split is needed.

**Leakage guards**
- Scaling, encoding and resampling are inside the pipeline and are fitted on training folds only.
- Model selection, the threshold and all SMOTE experiments use the training set only.
- The test set is scored once, for the selected model.
- No feature is derived from the target or recorded at exit; the best single feature reaches only 0.676 AUC ([screen](reports/tables/leakage_single_feature_auc.csv)).

## Metric, baseline, and experiments

**Metric.** ROC-AUC, higher is better: it measures ranking of leavers above stayers and needs no threshold. Accuracy is misleading here, since always predicting "No" is right for 83.9% of employees and finds no leaver. Secondary: PR-AUC, and recall, precision and F1 for "Yes" at a threshold that maximises F1 on out-of-fold training predictions.

**Baseline.** `DummyClassifier(strategy="prior")`.

**Model families.** Logistic regression, random forest (500 trees), histogram gradient boosting. The two tree models use fixed settings and were not tuned.

**Settings compared (logistic regression, all else fixed).** `C` in 0.01, 0.1, 1, 10 ([table](reports/tables/logreg_c_comparison.csv)); then `class_weight` None against "balanced" at the best `C` ([table](reports/tables/logreg_class_weight_comparison.csv)).

**ROC-AUC by fold** (same `StratifiedKFold(5, shuffle=True, random_state=42)` for every row; [CSV](reports/tables/cv_fold_scores.csv), [plot](reports/figures/cv_fold_roc_auc.png)):

| Model | F1 | F2 | F3 | F4 | F5 | Mean | Std | Min–max | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (prior) | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.000 | 0.500–0.500 | 0.162 |
| **LogReg C=1** | 0.820 | 0.820 | 0.860 | 0.886 | 0.810 | 0.839 | 0.032 | 0.810–0.886 | 0.651 |
| RandomForest | 0.797 | 0.774 | 0.860 | 0.854 | 0.790 | 0.815 | 0.039 | 0.774–0.860 | 0.571 |
| HistGradientBoosting | 0.783 | 0.770 | 0.843 | 0.834 | 0.786 | 0.803 | 0.033 | 0.770–0.843 | 0.566 |
| LogReg C=0.01 | 0.836 | 0.807 | 0.850 | 0.851 | 0.746 | 0.818 | 0.044 | 0.746–0.851 | 0.623 |
| LogReg C=0.1 | 0.820 | 0.825 | 0.861 | 0.884 | 0.795 | 0.837 | 0.036 | 0.795–0.884 | 0.648 |
| LogReg C=10 | 0.823 | 0.809 | 0.861 | 0.880 | 0.810 | 0.837 | 0.032 | 0.809–0.880 | 0.642 |
| LogReg C=1 balanced | 0.807 | 0.798 | 0.842 | 0.876 | 0.814 | 0.827 | 0.032 | 0.798–0.876 | 0.606 |

**Variance.** Standard deviation across folds is 0.032–0.044; each validation fold has only about 38 leavers. `C` = 0.1, 1 and 10 differ by less than 0.003, so they are effectively tied. `class_weight="balanced"` raises recall at 0.5 from 0.44 to 0.74, lowers precision from 0.78 to 0.37, and does not improve ROC-AUC.

**Final selection.** Highest mean CV ROC-AUC, smaller std as tie-breaker: **LogReg C=1** (0.839 ± 0.032).

## Final result and limitations

**Held-out test** (294 employees, 47 leavers), model LogReg C=1, threshold 0.368 chosen on training data ([CSV](reports/tables/final_test_results.csv)):

| ROC-AUC | PR-AUC | Recall | Precision | F1 | TP | FP | FN | TN |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 0.812 | 0.584 | 0.447 | 0.553 | 0.494 | 21 | 17 | 26 | 230 |

The model flags 38 employees, 21 of whom left. Test ROC-AUC is below the CV mean, and recall (0.45) is clearly below the out-of-fold estimate on train (0.61), so the threshold transfers only roughly.

Charts: [ROC, PR and confusion matrix](reports/figures/final_test_curves.png), [errors by group](reports/figures/group_errors.png).

**Error comparison by group** ([CSV](reports/tables/group_errors.csv)):

| Group (test) | n | Leavers | ROC-AUC | Recall | False positive rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| OverTime: Yes | 76 | 30 | 0.817 | 0.600 | 0.174 |
| OverTime: No | 218 | 17 | 0.677 | 0.176 | 0.045 |
| Age: <30 | 68 | 17 | 0.834 | 0.588 | 0.176 |
| Age: 30-45 | 178 | 21 | 0.861 | 0.476 | 0.038 |
| Age: >45 | 48 | 9 | 0.707 | 0.111 | 0.051 |

The model is much weaker for employees without overtime (recall 0.18 against 0.60) and for those over 45 (recall 0.11, only 9 leavers). The groups are small, so these are signals to investigate, not precise estimates.

**Failure case.** 26 of 47 leavers were missed. Compared with the 21 caught, they are older (39 against 31), have longer tenure (8.3 against 3.2 years) and work overtime less often (46% against 86%). The most confidently missed cases include senior, long-serving employees who look very safe to the model; reasons for leaving such as retirement or an outside offer are not in the data ([cases](reports/tables/false_negatives.csv), [profile](reports/tables/false_negative_profile.csv), [coefficients](reports/tables/logreg_coefficients.csv)).

**Limitations**
- The data is fictional (synthesised by IBM data scientists); conclusions need not hold in a real company.
- Small: 47 test leavers, so estimates are uncertain.
- One snapshot with no time dimension: no forecast of *when*, no validation on a later period.
- Fairness: `Gender`, `Age` and `MaritalStatus` are inputs. They should be removed or audited before real use.

**Kaggle result link:** N/A, this is a public dataset and not a competition.

## Reproduction steps

Tested on Windows 11 with Python 3.11.5. The pinned packages need Python 3.11 or newer.

```bash
git clone https://github.com/yerikken1/itb-3004-kaggle-final-project.git
cd itb-3004-kaggle-final-project
python -m venv .venv
# Windows PowerShell:  .venv\Scripts\Activate.ps1
# macOS / Linux:       source .venv/bin/activate
pip install -r requirements.txt
# put WA_Fn-UseC_-HR-Employee-Attrition.csv into data/  (create the folder)
jupyter nbconvert --to notebook --execute notebooks/01_project.ipynb --inplace
```

Seed: `RANDOM_STATE = 42` ([src/config.py](src/config.py)). The single notebook runs all sections in order and rewrites `reports/`.

Code: [data.py](src/data.py) (load, clean, split), [models.py](src/models.py) (pipelines), [evaluate.py](src/evaluate.py) (CV, metrics, plots).

## Sources and assistance

- Data: [IBM HR Analytics Employee Attrition & Performance](https://www.kaggle.com/datasets/pavansubhasht/ibm-hr-analytics-attrition-dataset) on Kaggle.
- Libraries: [scikit-learn](https://scikit-learn.org), [imbalanced-learn](https://imbalanced-learn.org), pandas, NumPy, Matplotlib, seaborn, Jupyter.
- Method: Chawla et al. (2002), the SMOTE paper cited below.
- No code was copied from Kaggle notebooks.
- **AI assistance:** an AI coding assistant, Claude Code (Anthropic, model Claude Sonnet 5.5), was used to write the code, notebook and documentation from my project brief. I reviewed the results.

## Defence materials

[Defence outline](defence/outline.md)

## Related machine learning paper (A level)

**Citation.** Chawla, N. V., Bowyer, K. W., Hall, L. O., & Kegelmeyer, W. P. (2002). SMOTE: Synthetic Minority Over-sampling Technique. *Journal of Artificial Intelligence Research*, 16, 321–357. https://doi.org/10.1613/jair.953

**Research question.** Does creating synthetic minority examples, by interpolating between minority nearest neighbours, improve performance on the minority class compared with no resampling or random over-sampling?

**Method.** SMOTE (k = 5) combined with under-sampling of the majority class, evaluated with ROC curves and AUC on C4.5, Ripper and Naive Bayes.

**Key finding.** SMOTE with under-sampling can give better ROC performance than under-sampling alone, or than changing loss ratios (Ripper) or class priors (Naive Bayes). A limitation is that plain SMOTE is made for continuous features; the paper proposes SMOTE-NC for mixed data.

**Implemented idea and hypothesis.** SMOTE (k = 5, seed 42) after preprocessing inside an imbalanced-learn pipeline, so it only sees training folds. Hypothesis: it raises recall for "Yes" at the chosen threshold, may slightly raise PR-AUC, and changes ROC-AUC little.

**Code:** section 4.7 of [the notebook](notebooks/01_project.ipynb) and [src/models.py](src/models.py).

**With and without SMOTE** (logistic regression, C = 1, no class weights, same folds; [per-fold CSV](reports/tables/smote_comparison.csv), [plot](reports/figures/smote_comparison.png)):

| Variant (5-fold CV, train) | ROC-AUC | PR-AUC | Recall @ 0.368 | Precision @ 0.368 | F1 at own threshold* |
| --- | ---: | ---: | ---: | ---: | ---: |
| Without SMOTE | 0.839 ± 0.032 | 0.651 ± 0.068 | 0.605 ± 0.077 | 0.652 ± 0.064 | 0.627 |
| SMOTE | 0.830 ± 0.029 | 0.601 ± 0.075 | 0.784 ± 0.068 | 0.329 ± 0.032 | 0.581 |
| RandomOverSampler | 0.824 ± 0.035 | 0.598 ± 0.109 | 0.816 ± 0.077 | 0.318 ± 0.022 | 0.567 |
| SMOTE + undersampling | 0.837 ± 0.037 | 0.613 ± 0.086 | 0.763 ± 0.085 | 0.385 ± 0.036 | 0.585 |
| SMOTE-NC | 0.815 ± 0.024 | 0.549 ± 0.103 | 0.716 ± 0.090 | 0.346 ± 0.023 | 0.529 |

\* Each variant's F1-optimal threshold from its own out-of-fold training predictions ([CSV](reports/tables/smote_own_threshold.csv)).

The threshold 0.368 was tuned on the without-SMOTE predictions over these same folds, so precision at that threshold favours the baseline. The own-threshold column is the fair comparison.

**Robustness check: less training data** (stratified subsamples of train, 5-fold CV inside each; fixed threshold 0.368; [CSV](reports/tables/smote_robustness.csv), [plot](reports/figures/smote_robustness.png)):

| Train data | Variant | Leavers | ROC-AUC | PR-AUC | Recall | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 25% | Without SMOTE | 48 | 0.720 ± 0.099 | 0.443 ± 0.115 | 0.393 | 0.414 |
| 25% | SMOTE | 48 | 0.712 ± 0.098 | 0.430 ± 0.125 | 0.584 | 0.421 |
| 50% | Without SMOTE | 95 | 0.833 ± 0.027 | 0.623 ± 0.046 | 0.547 | 0.593 |
| 50% | SMOTE | 95 | 0.817 ± 0.032 | 0.580 ± 0.058 | 0.789 | 0.490 |
| 100% | Without SMOTE | 190 | 0.839 ± 0.032 | 0.651 ± 0.068 | 0.605 | 0.626 |
| 100% | SMOTE | 190 | 0.830 ± 0.029 | 0.601 ± 0.075 | 0.784 | 0.461 |

**Interpretation**
- Recall up: **confirmed** (+0.179, higher in 5 of 5 folds), but precision fell by 0.324.
- PR-AUC slightly up: **rejected** (-0.050, higher in 0 of 5 folds).
- ROC-AUC little changed: **confirmed** (-0.009).
- With its own threshold SMOTE gives F1 0.581 against 0.627 without, so the recall gain is a shift of probabilities (mean predicted risk 0.16 to 0.33), not better detection.
- With less data SMOTE's F1 cost at the fixed threshold disappears (at 25%: 0.421 against 0.414), but it never improves ranking.
- **Against the paper:** I agree that SMOTE moves the model towards higher recall; I do not see the ROC improvement here. Likely reasons: the paper's learners (C4.5, Ripper, Naive Bayes) react more to resampling than regularised logistic regression; the imbalance here is moderate; many features are categorical or ordinal. The setups differ, so this does not refute the paper.
