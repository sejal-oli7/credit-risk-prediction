# Best Model Evaluation Report

## Project: Home Credit Default Risk Prediction

## Cross-Validation Summary

This report summarizes the 5-Fold Stratified Cross-Validation results of three classification models.

## Model Performance

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting Balanced | 0.6983 | 0.1654 | 0.6766 | 0.2658 | 0.7545 |
| Logistic Regression | 0.6803 | 0.1564 | 0.6727 | 0.2537 | 0.7398 |
| Random Forest | 0.7032 | 0.1610 | 0.6355 | 0.2569 | 0.7344 |

## Best Model by Metric

- **Accuracy:** Random Forest (0.7032)
- **Precision:** Gradient Boosting Balanced (0.1654)
- **Recall:** Gradient Boosting Balanced (0.6766)
- **F1 Score:** Gradient Boosting Balanced (0.2658)
- **ROC-AUC:** Gradient Boosting Balanced (0.7545)

## Overall Best Model

**Gradient Boosting Balanced** achieved the highest ROC-AUC score of **0.7545**.

## Interpretation

- Accuracy measures the proportion of correct predictions.
- Precision measures how many predicted defaults were actual defaults.
- Recall measures how many actual defaults were detected.
- F1 Score balances precision and recall.
- ROC-AUC measures the model's ability to distinguish between classes.

Gradient Boosting Balanced achieved the strongest overall cross-validation performance based on ROC-AUC, precision, recall, and F1 Score. Random Forest achieved the highest accuracy.

## Important Limitation

The models use different algorithms and model-specific settings. Cross-validation results provide a more reliable estimate of performance, but do not guarantee identical performance on unseen data.

This project is an educational machine learning project and should not be used as a real-world credit approval system.