# Model Card: Home Credit Default Risk Prediction

## 1. Model Overview

| Field | Description |
|---|---|
| Model Name | Home Credit Default Risk Prediction |
| Model Type | Gradient Boosting Classifier |
| Learning Task | Binary Classification |
| Primary Objective | Predict the likelihood of payment difficulties |
| Dataset | Home Credit Default Risk |
| Target Variable | `TARGET` |
| Development Framework | Python, pandas, scikit-learn |
| Model Status | Experimental / Research Portfolio Project |

## 2. Intended Use

The model explores how machine learning can identify patterns associated with potential loan repayment difficulties.

Potential research and educational uses:
- Studying credit risk prediction.
- Exploring financial risk indicators.
- Comparing classification algorithms.
- Understanding class imbalance and threshold selection.
- Demonstrating model evaluation and explainability techniques.

This model is not approved for real-world lending or automated credit decisions.

## 3. Dataset Information

The project uses the Home Credit Default Risk dataset.

| Property | Value |
|---|---:|
| Total observations | 307,511 |
| Original columns | 122 |
| Non-default observations | 282,686 |
| Default observations | 24,825 |
| Non-default percentage | 91.93% |
| Default percentage | 8.07% |
| Class imbalance ratio | Approximately 11.39:1 |

The target variable:
- `0`: No recorded payment difficulties.
- `1`: Recorded payment difficulties.

## 4. Data Processing

The project includes:

- Missing-value analysis and preprocessing.
- Numerical median imputation.
- Categorical most-frequent imputation.
- Ordinal encoding for categorical variables.
- Feature engineering.
- Stratified train, validation, and test splitting.

Ten additional engineered features were explored, including credit-to-income ratio, annuity-to-income ratio, credit term, and income per family member.

Preprocessing transformations are fitted within the model pipeline to avoid fitting imputation and encoding statistics on validation or test data.

## 5. Model Architecture

**Algorithm:** HistGradientBoostingClassifier

Baseline configuration:

| Hyperparameter | Value |
|---|---:|
| Maximum iterations | 100 |
| Learning rate | 0.1 |
| Maximum leaf nodes | 15 |
| L2 regularization | 1.0 |
| Class weighting | Balanced |
| Random state | 42 |

The model uses class weighting to account for the imbalanced target distribution.

## 6. Evaluation Strategy

The dataset was divided using stratified sampling:

| Dataset | Percentage |
|---|---:|
| Training | 64% |
| Validation | 16% |
| Independent test | 20% |

Validation data was used for model comparison, threshold selection, and experiments.

The independent test set was used for final evaluation. It should not be reused for further model selection or tuning.

## 7. Final Test Results

The final threshold evaluation used a decision threshold of 0.65, selected using validation data.

| Metric | Test Result |
|---|---:|
| Accuracy | 0.8394 |
| Precision | 0.2406 |
| Recall | 0.4590 |
| F1 Score | 0.3157 |
| ROC-AUC | 0.7651 |

### Confusion Matrix

| | Predicted Non-default | Predicted Default |
|---|---:|---:|
| Actual Non-default | 49,346 | 7,192 |
| Actual Default | 2,686 | 2,279 |

The selected threshold improves precision and F1 compared with the 0.50 threshold, but reduces recall.

This means the model identifies fewer actual defaulters at the selected threshold.

## 8. Additional Experiments

The project explores:

- Logistic Regression.
- Decision Tree.
- Random Forest.
- Gradient Boosting.
- SMOTE-based classification.
- Class weighting.
- Cross-validation.
- Decision threshold tuning.
- Cost-sensitive evaluation.
- Probability calibration.
- Hyperparameter tuning.
- Feature ablation.
- Permutation feature importance.
- Subgroup performance analysis.
- Model stability analysis.
- SHAP-based exploratory explainability.

Experiment results are stored in the `reports/` directory.

## 9. Feature Importance

Permutation importance on validation data identified the following leading features:

| Feature | Importance |
|---|---:|
| EXT_SOURCE_3 | 0.05582 |
| EXT_SOURCE_2 | 0.04419 |
| EXT_SOURCE_1 | 0.01465 |
| CREDIT_TERM | 0.01326 |
| CODE_GENDER | 0.00529 |

Importance measures model reliance on predictive information. It does not establish causation.

## 10. Limitations and Risks

- The dataset may not represent current lending populations.
- Historical patterns may not generalize to other financial institutions.
- Class imbalance affects precision and recall.
- False positives and false negatives have different potential consequences.
- Feature importance does not establish causal relationships.
- Calibration results require further independent assessment.
- Subgroup performance differences require careful investigation.
- Sensitive attributes and proxy variables may create fairness concerns.
- No external validation has been conducted.

## 11. Ethical Considerations

This project is for educational and research purposes.

It should not be used as the sole basis for approving or rejecting loans.

Real-world deployment would require:
- Independent external validation.
- Fairness and bias assessments.
- Regulatory and legal review.
- Data privacy safeguards.
- Human oversight.
- Continuous monitoring.
- Evaluation of financial and social consequences.

## 12. Conclusion

This project demonstrates an end-to-end credit risk machine learning workflow, from exploratory data analysis and feature engineering to model evaluation, explainability, and stability analysis.

Although the model achieves a test ROC-AUC of 0.7651, its default-class precision and recall demonstrate that further improvements and independent validation are necessary before any practical application.

**Project status:** Educational ML portfolio project — not production-ready.