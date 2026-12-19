# Defence outline

## 1. Task and user
- Predict `Attrition` (Yes/No) for one employee.
- User: an HR team that wants to intervene early.
- Output: a risk ranking to prioritise supportive conversations, never penalties.

## 2. Data and EDA
- IBM HR Analytics (fictional): 1470 employees, no missing values.
- Imbalance: 237 leavers = 16.1%.
- Dropped 3 constant columns and the ID. Outliers kept (plausible values).
- Overtime 30.5% vs 10.4%; Sales Representatives 39.8%; age 18–25 35.8%.

![attrition by group](../reports/figures/attrition_by_group.png)

## 3. Split and leakage
- Stratified 80/20, seed 42: train 1176 (190 leavers), test 294 (47).
- No time column, no repeated employees.
- Preprocessing inside the pipeline; choices made by CV on train; test scored once.
- No feature derived from the target or recorded at exit.

## 4. Metric choice
- Primary ROC-AUC (higher is better): threshold-independent ranking.
- Accuracy misleads: "always No" scores 83.9% and finds nobody.
- Secondary: PR-AUC, recall, precision, F1. Threshold 0.368 from out-of-fold train predictions.

## 5. Baseline vs models
| Model | F1 | F2 | F3 | F4 | F5 | Mean | Std | Min–max | PR-AUC |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline (prior) | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 | 0.000 | 0.500–0.500 | 0.162 |
| **LogReg C=1** | 0.820 | 0.820 | 0.860 | 0.886 | 0.810 | 0.839 | 0.032 | 0.810–0.886 | 0.651 |
| RandomForest | 0.797 | 0.774 | 0.860 | 0.854 | 0.790 | 0.815 | 0.039 | 0.774–0.860 | 0.571 |
| HistGradientBoosting | 0.783 | 0.770 | 0.843 | 0.834 | 0.786 | 0.803 | 0.033 | 0.770–0.843 | 0.566 |

- `C` 0.1 / 1 / 10: 0.837 / 0.839 / 0.837 (tied). `C` 0.01: 0.818. Balanced weights: 0.827.
- Selected: LogReg C=1. Tree models were not tuned.

## 6. Final held-out result
- ROC-AUC **0.812**, PR-AUC **0.584** (0.16 by chance).
- Threshold 0.368: recall 0.45 (21 of 47), precision 0.55 (21 of 38 flagged).

![test curves](../reports/figures/final_test_curves.png)

## 7. Group errors
| Group (test) | n | Leavers | ROC-AUC | Recall | False positive rate |
| --- | ---: | ---: | ---: | ---: | ---: |
| OverTime: Yes | 76 | 30 | 0.817 | 0.600 | 0.174 |
| OverTime: No | 218 | 17 | 0.677 | 0.176 | 0.045 |
| Age: <30 | 68 | 17 | 0.834 | 0.588 | 0.176 |
| Age: 30-45 | 178 | 21 | 0.861 | 0.476 | 0.038 |
| Age: >45 | 48 | 9 | 0.707 | 0.111 | 0.051 |

- Weak without overtime and over age 45; small groups.

## 8. Failure case and limitation
- 26 leavers missed: older (39 vs 31), longer tenure, little overtime (46% vs 86%).
- Example: senior employees with decades of experience get a risk near zero.
- Limitations: fictional data, small, one snapshot, Gender/Age/MaritalStatus as inputs.

## 9. The SMOTE paper
- Chawla et al. (2002), JAIR 16.
- Question: do interpolated synthetic minority examples help the minority class?
- Method: SMOTE (k = 5) plus majority under-sampling, ROC/AUC, C4.5 / Ripper / Naive Bayes.
- Finding: better ROC performance than under-sampling alone or changing priors / loss ratios.

## 10. My comparison and robustness check
| Variant (5-fold CV, train) | ROC-AUC | PR-AUC | Recall @ 0.368 | Precision @ 0.368 | F1 at own threshold* |
| --- | ---: | ---: | ---: | ---: | ---: |
| Without SMOTE | 0.839 ± 0.032 | 0.651 ± 0.068 | 0.605 ± 0.077 | 0.652 ± 0.064 | 0.627 |
| SMOTE | 0.830 ± 0.029 | 0.601 ± 0.075 | 0.784 ± 0.068 | 0.329 ± 0.032 | 0.581 |
| RandomOverSampler | 0.824 ± 0.035 | 0.598 ± 0.109 | 0.816 ± 0.077 | 0.318 ± 0.022 | 0.567 |
| SMOTE + undersampling | 0.837 ± 0.037 | 0.613 ± 0.086 | 0.763 ± 0.085 | 0.385 ± 0.036 | 0.585 |
| SMOTE-NC | 0.815 ± 0.024 | 0.549 ± 0.103 | 0.716 ± 0.090 | 0.346 ± 0.023 | 0.529 |

\* threshold chosen separately for each variant.

- Recall +0.179 at a fixed threshold, but PR-AUC -0.050 and ROC-AUC -0.009.
- 25% / 50% / 100% of train, ROC-AUC without vs with: 0.720 vs 0.712 / 0.833 vs 0.817 / 0.839 vs 0.830.
- Agree: more recall. Disagree: no ranking gain for this model and data.

![robustness](../reports/figures/smote_robustness.png)

## Likely questions

**What is data leakage and how did you avoid it?**
Information that will not be available at prediction time gets into training or model choice, so scores look too good. I split first, fit scaling, encoding and SMOTE inside each training fold, chose everything on train, scored test once, and checked that no feature records the exit.

**Why stratified cross-validation?**
With 16% positives, random folds could differ a lot in the number of leavers. Stratification keeps the rate equal, and five folds show the variation instead of one lucky number.

**Why ROC-AUC and not accuracy?**
"Always No" gets 84% accuracy. ROC-AUC asks whether a leaver is ranked above a stayer, independent of the threshold. I also report PR-AUC because positives are rare.

**Why must SMOTE be inside the fold?**
SMOTE builds new points from neighbours. If it runs before splitting, synthetic points made from validation employees end up in training, and the score is inflated.

**What is the trade-off of the chosen threshold?**
Lower threshold: more leavers found, more false alarms. In CV at 0.368: recall 0.61, precision 0.65; at 0.5: recall 0.44, precision 0.78. HR should set it from the cost of a missed leaver against an unneeded conversation.

**Why is test recall lower than in CV?**
The threshold was tuned on about 190 leavers and tested on 47; both numbers are noisy.
