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

The same independent test split was used only for the final evaluation of the selected Gradient Boosting and Neural Network models. It was not used for model selection or threshold tuning and should not be reused for further experimentation.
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
---

# Additional Model Card: Neural Network

## 13. Neural Network Model Overview

A feedforward Neural Network was developed as an additional deep learning experiment for Home Credit Default Risk Prediction.

| Field | Description |
|---|---|
| Model Name | L2 Regularization Neural Network |
| Model Type | Feedforward Neural Network |
| Learning Task | Binary Classification |
| Framework | TensorFlow and Keras |
| Input Features | 254 |
| Hidden Layers | 256, 128, 64 |
| Output Layer | 1 neuron with Sigmoid activation |
| Trainable Parameters | 106,497 |
| Regularization | L2 |
| L2 Strength | 0.001 |
| Optimizer | Adam |
| Loss Function | Binary Cross-Entropy |
| Model Status | Experimental / Research Portfolio Project |

Saved model:

`models/neural_network_regularized_l2.keras`

## 14. Neural Network Training

The Neural Network experiments investigated:

- Baseline Neural Network training.
- Class-weighted training.
- Different network architectures.
- Dropout regularization.
- L2 regularization.
- Combined Dropout and L2 regularization.
- Learning rate experiments.
- Batch size experiments.
- Early stopping based on validation ROC-AUC.

Class weights were calculated using training labels to address the imbalanced target distribution.

The final selected model uses the deep architecture with L2 regularization.

## 15. Neural Network Model Selection

Nine candidate models were compared using the same validation dataset.

The primary selection metric was ROC-AUC, with Average Precision as a secondary comparison metric.

| Metric | Selected Model |
|---|---:|
| Validation ROC-AUC | 0.7484 |
| Validation Average Precision | 0.2237 |
| Validation F1 at threshold 0.50 | 0.2600 |
| Parameters | 106,497 |

The L2 Regularization model ranked first by validation ROC-AUC.

This selection does not mean that the model achieved the best result for every classification metric.

## 16. Neural Network Threshold Selection

The classification threshold was selected using validation probabilities by maximizing the F1 score.

| Property | Result |
|---|---:|
| Selected threshold | 0.654183 |
| Validation precision | 0.2357 |
| Validation recall | 0.4333 |
| Validation F1 Score | 0.3053 |

The selected threshold was frozen before evaluating the independent test dataset.

## 17. Neural Network Independent Test Results

The final Neural Network was evaluated on the independent test dataset containing 61,503 records.

| Metric | Test Result |
|---|---:|
| Accuracy | 0.8393 |
| Precision | 0.2302 |
| Recall | 0.4230 |
| F1 Score | 0.2982 |
| ROC-AUC | 0.7517 |
| Average Precision | 0.2368 |
| Classification Threshold | 0.654183 |

### Neural Network Confusion Matrix

| | Predicted Non-Default | Predicted Default |
|---|---:|---:|
| Actual Non-Default | 49,517 | 7,021 |
| Actual Default | 2,865 | 2,100 |

The model correctly identified 2,100 actual default cases and missed 2,865 actual default cases.

Default-class precision was 0.2302, meaning that a substantial proportion of applicants flagged as potential defaulters were not actual defaulters in the test data.

The results demonstrate a trade-off between identifying default cases and incorrectly flagging non-default cases.

## 18. Gradient Boosting and Neural Network Comparison

The validation comparison at threshold 0.50 showed:

| Model | ROC-AUC | Average Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| Gradient Boosting | 0.7591 | 0.2443 | 0.0194 | 0.0376 |
| Neural Network (L2) | 0.7484 | 0.2237 | 0.6694 | 0.2600 |

Gradient Boosting achieved higher ROC-AUC and Average Precision in this validation comparison.

The Neural Network achieved higher recall and F1 score at threshold 0.50.

These results should be interpreted alongside class imbalance and threshold-dependent classification behavior.

## 19. Neural Network Limitations

- The dataset contains approximately 8.07% positive cases.
- The model has limited default-class precision.
- A substantial number of actual default cases remain undetected.
- False-positive predictions may affect applicants who would not experience recorded payment difficulties.
- Threshold selection involves trade-offs between precision and recall.
- The model has not undergone external validation.
- Validation performance may not represent future lending populations.
- Sensitive features and correlated proxy variables require fairness and legal review.
- Neural Network predictions should not be interpreted as causal explanations.
- The model is not suitable for automated lending decisions.

## 20. Neural Network Intended Use and Ethical Considerations

The Neural Network is intended for:

- Educational demonstrations of deep learning.
- Research into imbalanced binary classification.
- Comparing neural networks with traditional machine learning models.
- Studying regularization and architecture choices.
- Exploring classification threshold trade-offs.

It is not intended for:

- Automated loan approval or rejection.
- Sole-basis creditworthiness assessment.
- Real-world financial decision-making.
- Production deployment without additional validation and governance.

Any practical application would require independent validation, fairness assessment, privacy safeguards, regulatory review, human oversight, and continuous monitoring.

## 21. Neural Network Conclusion

The L2 Regularization Neural Network achieved a test ROC-AUC of 0.7517 and an F1 score of 0.2982 at the validation-selected threshold of 0.654183.

The model identified 42.30% of actual default cases, with default-class precision of 23.02%.

These results demonstrate that a Neural Network can learn useful patterns from the dataset, but false positives and missed default cases remain significant limitations.

**Model status:** Experimental deep learning research — not production-ready.
