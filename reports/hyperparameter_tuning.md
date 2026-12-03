# Logistic Regression Hyperparameter Tuning

## Objective
Improve the baseline Logistic Regression model through hyperparameter tuning.

## Methodology
- Algorithm: Logistic Regression
- Search method: GridSearchCV
- Cross-validation: 3-fold
- Tuning samples: 60,000
- Scoring metric: ROC-AUC

## Best Parameters
- C: 0.1
- Class weight: None
- Maximum iterations: 500

## Performance Comparison

| Metric | Original Model | Tuned Model |
|---|---:|---:|
| Accuracy | 0.6893 | 0.9193 |
| Precision | 0.1608 | 0.5106 |
| Recall | 0.6755 | 0.0097 |
| F1 Score | 0.2598 | 0.0190 |
| ROC-AUC | 0.7459 | 0.7441 |

## Findings
The tuned model achieved higher accuracy and precision but significantly lower recall and F1-score.

The model failed to identify most customers experiencing payment difficulties because it favored the majority class.

## Conclusion
The original Logistic Regression model remains preferable for identifying potential high-risk customers based on recall, F1-score, and ROC-AUC.

Further experimentation with class weights, decision thresholds, and other classification techniques is required.