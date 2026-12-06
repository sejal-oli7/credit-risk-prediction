
# Final Model Evaluation Report
## Home Credit Default Risk Prediction

### 1. Project Overview

This project predicts whether a loan applicant may experience payment difficulties using the Home Credit Default Risk dataset.

The objective is to identify applicants who may have difficulty repaying their loans while evaluating the trade-off between detecting actual defaulters and incorrectly flagging reliable applicants.

**Dataset overview:**
- Total records: 307,511
- Original features: 122
- Target variable: `TARGET`
- Target 0: 282,686 applicants (91.93%)
- Target 1: 24,825 applicants (8.07%)
- Class imbalance ratio: approximately 11.39:1

Target interpretation:
- `0`: No payment difficulties
- `1`: Payment difficulties

### 2. Data Quality and Preprocessing

The dataset quality analysis identified:

- Missing cells: 9,152,465 (approximately 24.40%)
- Columns containing missing values: 67
- Duplicate rows: 0
- Duplicate applicant IDs: 0
- Infinite values: 0

Preprocessing included:
- Numerical missing-value imputation
- Categorical missing-value imputation
- Categorical encoding
- Stratified train-validation splitting
- Feature engineering

The dataset was divided into:
- Training samples: 246,008
- Validation samples: 61,503

The split used an 80:20 ratio with stratification and random state 42.

### 3. Feature Engineering

Additional applicant-related features were created:

- `CREDIT_INCOME_RATIO`
- `ANNUITY_INCOME_RATIO`
- `GOODS_CREDIT_RATIO`
- `CREDIT_TERM`
- `EMPLOYED_TO_AGE_RATIO`
- `REGISTRATION_TO_AGE_RATIO`
- `AGE_YEARS`
- `EMPLOYMENT_YEARS`
- `INCOME_PER_FAMILY_MEMBER`
- `CREDIT_PER_FAMILY_MEMBER`

The special `DAYS_EMPLOYED = 365243` placeholder was treated as missing before calculating employment duration.

The engineered dataset contains 132 columns, including the original target and identifier columns.

### 4. Model Comparison

Several machine learning models were evaluated.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (balanced) | 0.6637 | 0.1527 | 0.6961 | 0.2505 | 0.7428 |
| Decision Tree | 0.6657 | 0.1458 | 0.6465 | 0.2379 | 0.7063 |
| Random Forest | 0.7062 | 0.1634 | 0.6409 | 0.2605 | 0.7377 |
| SMOTE Logistic Regression | 0.8441 | 0.2304 | 0.3982 | 0.2919 | 0.7420 |
| Gradient Boosting (balanced) | 0.6998 | 0.1668 | 0.6806 | 0.2680 | 0.7582 |

The balanced Gradient Boosting model achieved the highest ROC-AUC among these reported model configurations.

The unweighted Gradient Boosting model achieved approximately 91.97% accuracy but only 1.51% recall. This demonstrates why accuracy alone is not appropriate for evaluating an imbalanced classification problem.

### 5. Cross-Validation

Five-fold stratified cross-validation was performed on the training data.

**Balanced Gradient Boosting results:**

| Metric | Mean | Standard Deviation |
|---|---:|---:|
| Accuracy | 0.6983 | 0.0027 |
| Precision | 0.1654 | 0.0017 |
| Recall | 0.6766 | 0.0042 |
| F1 Score | 0.2658 | 0.0024 |
| ROC-AUC | 0.7545 | 0.0019 |

The relatively small standard deviations indicate consistent performance across the five folds.

### 6. Decision Threshold Analysis

The default classification threshold of 0.50 was compared with alternative thresholds.

| Metric | Threshold 0.50 | Threshold 0.65 |
|---|---:|---:|
| Accuracy | 0.6998 | 0.8390 |
| Precision | 0.1668 | 0.2369 |
| Recall | 0.6806 | 0.4475 |
| F1 Score | 0.2680 | 0.3098 |

Threshold 0.65 achieved the highest F1 score among the tested thresholds (0.10 to 0.90).

However, recall decreased from approximately 68.06% to 44.75%.

This means the higher threshold reduces false alarms but also misses more actual applicants with payment difficulties.

The threshold of 0.65 is a validation-selected candidate, not a confirmed production threshold.

### 7. Model Calibration

The balanced Gradient Boosting model was evaluated using a calibration curve.

- Brier Score: 0.196006

The predicted probabilities were generally higher than the observed default frequencies across the ten probability bins.

For example:
- Mean predicted probability: approximately 0.909
- Observed positive frequency: approximately 0.649

This suggests that the model's predicted probabilities may overestimate default risk.

Calibration should be improved and evaluated before interpreting predicted probabilities as reliable real-world risk estimates.

### 8. Prediction Error Analysis

At the default threshold of 0.50, the validation confusion matrix was:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 39,661 | 16,877 |
| Actual 1 | 1,586 | 3,379 |

- True Negatives (TN): 39,661
- False Positives (FP): 16,877
- False Negatives (FN): 1,586
- True Positives (TP): 3,379

False positives represent applicants incorrectly flagged as having payment difficulties.

False negatives represent applicants with actual payment difficulties who were not identified by the model.

Both error types matter in a credit-risk application. Their relative importance depends on the lender's business costs and risk policy.

### 9. False Positive and False Negative Profile Analysis

The applicant profiles of false positives and false negatives were compared.

Some descriptive observations:

- False-positive applicants had lower average external credit scores.
- False-negative applicants had higher average external credit scores.
- False-negative applicants were older on average.
- False-negative applicants had longer average employment duration.

These are descriptive differences in the validation predictions. They do not establish causal reasons for model errors.

### 10. SHAP Explainability

SHAP PermutationExplainer was used to explore feature contributions for a small sample of validation applicants.

Top features by mean absolute SHAP value:

| Feature | Mean Absolute SHAP |
|---|---:|
| EXT_SOURCE_3 | 0.106960 |
| EXT_SOURCE_2 | 0.092185 |
| EXT_SOURCE_1 | 0.030441 |
| AMT_GOODS_PRICE | 0.028415 |
| CODE_GENDER | 0.024544 |
| NAME_EDUCATION_TYPE | 0.020539 |
| AMT_CREDIT | 0.019148 |
| AMT_ANNUITY | 0.014885 |
| DAYS_EMPLOYED | 0.013235 |
| AMT_REQ_CREDIT_BUREAU_YEAR | 0.010592 |

The external credit-related features had the largest average absolute SHAP values in this sample.

**Important limitations:**
- The analysis used only 10 validation applicants and 5 background samples.
- Categorical values were temporarily mapped to integers for the explainer. This can introduce artificial ordinal relationships between categories.
- Mean absolute SHAP values show contribution magnitude, not whether a feature increases or decreases risk.
- SHAP values describe model behavior, not causal relationships.

Therefore, these results are exploratory and should not be treated as definitive global explanations.

### 11. Limitations

1. The dataset is imbalanced, with approximately 8.07% positive cases.
2. The validation dataset was reused for several model comparisons and threshold experiments.
3. Selecting a threshold using the same validation data can lead to optimistic performance estimates.
4. Probability calibration needs further improvement.
5. SHAP analysis used a small sample and has categorical encoding limitations.
6. IQR-based outlier detection can flag legitimate binary and ordinal values.
7. The evaluated models have not been tested in a real lending environment.

### 12. Conclusion

The project explored a complete credit-risk classification workflow, including data quality validation, preprocessing, feature engineering, feature selection, model comparison, cross-validation, threshold tuning, calibration, error analysis, and model explainability.

Among the evaluated configurations, balanced Gradient Boosting achieved the highest reported ROC-AUC of approximately 0.7582.

At the default threshold of 0.50, it achieved approximately 68.06% recall. Increasing the threshold to 0.65 improved the F1 score from 0.2680 to 0.3098, but reduced recall to 44.75%.

The results demonstrate that credit-risk prediction requires balancing precision, recall, probability calibration, and the practical costs of classification errors.

Further work should include independent test-set evaluation, improved probability calibration, more robust explainability, and cost-sensitive threshold selection.

**Disclaimer:** This project is an educational machine learning study. Its predictions should not be used as the sole basis for real-world lending or financial decisions.
