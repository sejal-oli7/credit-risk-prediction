# Credit Risk Prediction System

An end-to-end Machine Learning project that predicts the likelihood of loan repayment difficulties using the **Home Credit Default Risk** dataset.

## Project Overview

The goal of this project is to analyze financial applicant data and develop machine learning models that can identify applicants who may experience difficulties repaying loans.

The project covers the complete machine learning workflow, including exploratory data analysis, data quality validation, preprocessing, feature engineering, class imbalance handling, model training, hyperparameter tuning, cross-validation, threshold optimization, probability calibration, error analysis, subgroup evaluation, model stability, and explainability.

## Objectives

- Perform Exploratory Data Analysis (EDA).
- Analyze numerical and categorical features.
- Validate dataset quality and identify duplicate records.
- Handle missing values and preprocess data.
- Detect potential outliers.
- Perform financial feature engineering.
- Address class imbalance using SMOTE and class weighting.
- Apply statistical feature selection.
- Train and evaluate multiple machine learning models.
- Perform hyperparameter tuning and cross-validation.
- Analyze classification thresholds and probability calibration.
- Investigate false positive and false negative predictions.
- Explore model explainability using SHAP and permutation importance.
- Evaluate subgroup performance and model stability.
- Document model behavior, limitations, and intended use.

## Dataset

**Home Credit Default Risk Dataset**

- Source: [Kaggle - Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data)
- Training dataset: `application_train.csv`
- Dataset shape: 307,511 rows and 122 original columns.
- Target column: `TARGET`

### Target Distribution

| Target | Meaning | Percentage |
|---|---|---:|
| 0 | No payment difficulties | 91.93% |
| 1 | Payment difficulties | 8.07% |

The dataset is highly imbalanced, with approximately 11.39 negative cases for every positive case. Therefore, accuracy alone is not sufficient for evaluating model performance.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- SHAP
- Jupyter Notebook
- uv

## Machine Learning Models

The following models and configurations were explored:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. SMOTE Logistic Regression
5. SMOTENC Logistic Regression
6. Gradient Boosting
7. Gradient Boosting with Balanced Class Weights

## Data Quality and Preprocessing

Dataset validation identified:

- Total records: 307,511
- Missing cells: 9,152,465 (approximately 24.40%)
- Columns containing missing values: 67
- Duplicate rows: 0
- Duplicate applicant IDs: 0
- Infinite values: 0

Preprocessing includes:

- Numerical missing-value imputation.
- Categorical missing-value imputation.
- Categorical feature encoding.
- Stratified data splitting.
- Feature engineering.

Two splitting workflows were explored:

- Earlier experiments used an 80% training and 20% validation split.
- The later independent evaluation workflow uses a stratified three-way split: 64% training, 16% validation, and 20% testing.

The three-way split contains:

| Dataset | Records | Percentage |
|---|---:|---:|
| Training | 196,806 | 64% |
| Validation | 49,202 | 16% |
| Test | 61,503 | 20% |

The three-way split preserves the target distribution and checks that the resulting datasets do not overlap.

Preprocessing transformations such as imputation and categorical encoding are fitted within the model pipeline using training data.

## Feature Engineering

Financial and applicant-related features were created to capture relationships between income, credit amount, payment obligations, age, and employment duration.

Engineered features include:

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

The special `DAYS_EMPLOYED = 365243` placeholder is treated as missing before calculating employment duration.

## Feature Selection

Statistical feature selection was performed using:

- ANOVA F-test (`f_classif`)
- `SelectKBest`
- Top 30 selected features

Feature selection was fitted using training data to avoid using validation labels during selection.

The results are available in:

- `reports/feature_selection_scores.png`

## Class Imbalance Analysis

Experiments were performed using:

- Class weighting (`class_weight="balanced"`)
- SMOTE (Synthetic Minority Over-sampling Technique)
- SMOTENC (SMOTE for mixed numerical and categorical data)

These experiments help evaluate how different imbalance-handling techniques affect model performance, particularly recall and F1 score.

## Model Evaluation

Models are evaluated using:

- Accuracy
- Precision
- Recall
- F1 Score
- ROC-AUC
- Confusion Matrix
- ROC Curve
- Precision-Recall Curve
- Stratified Cross-Validation

### Earlier Model Comparison

The following results are from earlier validation experiments.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (Balanced) | 66.37% | 15.27% | 69.61% | 25.05% | 74.28% |
| Decision Tree | 66.57% | 14.58% | 64.65% | 23.79% | 70.63% |
| Random Forest | 70.62% | 16.34% | 64.09% | 26.05% | 73.77% |
| SMOTE Logistic Regression | 84.41% | 23.04% | 39.82% | 29.19% | 74.20% |
| Gradient Boosting (Balanced) | 69.98% | 16.68% | 68.06% | 26.80% | **75.82%** |

Among these reported configurations, Gradient Boosting with Balanced Class Weights achieved the highest ROC-AUC of 75.82%.

The unweighted Gradient Boosting model achieved approximately 91.97% accuracy but only 1.51% recall. This demonstrates why accuracy can be misleading when working with imbalanced datasets.

### Cross-Validation Results

Stratified 5-Fold Cross-Validation was performed on the training data.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting (Balanced) | 69.83% | 16.54% | 67.66% | **26.58%** | **75.45%** |
| Logistic Regression | 68.03% | 15.64% | 67.27% | 25.37% | 73.98% |
| Random Forest | **70.32%** | 16.10% | 63.55% | 25.69% | 73.44% |

Gradient Boosting with Balanced Class Weights achieved the highest cross-validation ROC-AUC, recall, and F1 score among these three models. Random Forest achieved the highest average accuracy.

SMOTE cross-validation was attempted but discontinued because of the computational cost of repeatedly applying SMOTE to the large training dataset.

## Independent Test Evaluation

A separate three-way split was introduced to evaluate the model on an independent test dataset.

The test set contains 61,503 records. It was used only for the final evaluation of the selected Gradient Boosting and Neural Network models, not for model selection or threshold tuning.

### Test Results at Threshold 0.50

| Metric | Result |
|---|---:|
| Accuracy | 70.34% |
| Precision | 16.97% |
| Recall | 68.72% |
| F1 Score | 27.22% |
| ROC-AUC | 76.51% |
| Average Precision | 25.36% |

Confusion matrix:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 39,848 | 16,690 |
| Actual 1 | 1,553 | 3,412 |

These results show that the model identifies a substantial portion of applicants with payment difficulties, but also produces many false-positive predictions.

## Decision Threshold Analysis

The classification threshold controls how predicted probabilities are converted into class labels.

A threshold of 0.50 was compared with alternative thresholds using validation data.

### Validation Threshold Selection

The validation threshold sweep tested values from 0.20 to 0.80.

The best tested threshold by F1 score was 0.65.

| Metric | Threshold 0.50 | Threshold 0.65 |
|---|---:|---:|
| Accuracy | 69.92% | 83.78% |
| Precision | 16.81% | 23.64% |
| Recall | 67.60% | 45.27% |
| F1 Score | 26.92% | **31.06%** |

The selected threshold is the best among the tested values, not necessarily the globally optimal threshold.

### Final Independent Test Results at Threshold 0.65

The validation-selected threshold was then evaluated on the independent test set.

| Metric | Threshold 0.50 | Threshold 0.65 |
|---|---:|---:|
| Accuracy | 70.34% | 83.94% |
| Precision | 16.97% | 24.06% |
| Recall | 68.72% | 45.90% |
| F1 Score | 27.22% | **31.57%** |
| ROC-AUC | 76.51% | 76.51% |

Confusion matrix at threshold 0.65:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 49,346 | 7,192 |
| Actual 1 | 2,686 | 2,279 |

Increasing the threshold improved precision and F1 score but reduced recall. The model missed more applicants who actually experienced payment difficulties.

ROC-AUC remains unchanged because changing the classification threshold does not change the underlying probability ranking.

The threshold of 0.65 is an experimental, validation-selected candidate. It is not a production-approved decision threshold.

## Cost-Sensitive Evaluation

A cost-sensitive evaluation compared different hypothetical costs for false-positive and false-negative predictions.

At threshold 0.50, the evaluation used:

- True Negatives: 39,848
- False Positives: 16,690
- False Negatives: 1,553
- True Positives: 3,412

Several relative cost scenarios were explored:

| Scenario | False Positive Cost | False Negative Cost | Total Cost |
|---|---:|---:|---:|
| Equal Cost | 1 | 1 | 18,243 |
| Higher FN Cost | 1 | 3 | 21,349 |
| Much Higher FN Cost | 1 | 5 | 24,455 |
| Higher FP Cost | 3 | 1 | 51,623 |

These costs are hypothetical and are used only to demonstrate how different business priorities can affect model evaluation. They are not actual lending costs.

## Hyperparameter Tuning

Gradient Boosting experiments compared five configurations:

- Baseline configuration.
- More estimators.
- Lower learning rate.
- More leaves.
- Stronger regularization.

The best ROC-AUC among these configurations was approximately 0.7590, achieved by the configuration with more estimators.

The differences between configurations were small. The baseline configuration remains a useful reference rather than claiming that the tested configuration is globally optimal.

Earlier Random Forest experiments also compared:

- Number of estimators.
- Maximum tree depth.
- Minimum samples per leaf.

Among the three tested configurations, the model with 100 estimators, maximum depth 12, and minimum samples per leaf 50 achieved the highest ROC-AUC.

## Feature Ablation Analysis

Feature ablation was used to investigate the effect of removing groups of features.

| Configuration | ROC-AUC | F1 Score |
|---|---:|---:|
| Without Age/Employment Features | 0.7595 | 0.2696 |
| Without Household Features | 0.7591 | 0.2690 |
| Full Feature Set | 0.7586 | 0.2692 |
| Without Engineered Features | 0.7527 | 0.2640 |
| Without Affordability Features | 0.7523 | 0.2637 |

Removing engineered or affordability-related features reduced the reported ROC-AUC in these experiments.

These results suggest that the feature groups may provide useful predictive information. They do not establish causal relationships.

## Permutation Feature Importance

Permutation importance was used to estimate how much model performance changes when individual features are shuffled.

Top features included:

| Feature | Importance |
|---|---:|
| EXT_SOURCE_3 | 0.05582 |
| EXT_SOURCE_2 | 0.04419 |
| EXT_SOURCE_1 | 0.01465 |
| CREDIT_TERM | 0.01326 |
| CODE_GENDER | 0.00529 |
| GOODS_CREDIT_RATIO | 0.00497 |
| AMT_ANNUITY | 0.00417 |
| NAME_EDUCATION_TYPE | 0.00342 |
| DAYS_BIRTH | 0.00181 |
| AMT_GOODS_PRICE | 0.00178 |

Permutation importance indicates model reliance on features, not causation. Correlated features may share predictive information.

The presence of sensitive attributes such as gender in importance results requires particular caution. Their use in real lending decisions would require appropriate legal, ethical, and fairness review.

## Model Calibration

Probability calibration was investigated to understand whether predicted probabilities correspond to observed default frequencies.

An earlier calibration experiment reported:

- Brier Score: 0.196006
- Number of probability bins: 10

A later validation calibration analysis reported:

- Original model Brier Score: 0.193890
- Sigmoid calibration Brier Score: 0.067817
- Isotonic calibration Brier Score: 0.067838

The sigmoid calibration method achieved the lowest Brier score among these validation comparisons, with isotonic calibration producing a very similar result.

ROC-AUC values were also compared:

| Method | Brier Score | ROC-AUC |
|---|---:|---:|
| Original | 0.193890 | 0.758589 |
| Sigmoid | 0.067817 | 0.758754 |
| Isotonic | 0.067838 | 0.758079 |

Calibration methods were fitted using training data and compared using validation data.

These results are experimental. A lower validation Brier score does not guarantee reliable real-world probability estimates. Calibration should be assessed on appropriately independent data before operational use.

## Prediction Error Analysis

Earlier validation error analysis at threshold 0.50 produced:

| | Predicted 0 | Predicted 1 |
|---|---:|---:|
| Actual 0 | 39,661 | 16,877 |
| Actual 1 | 1,586 | 3,379 |

- True Negatives (TN): 39,661
- False Positives (FP): 16,877
- False Negatives (FN): 1,586
- True Positives (TP): 3,379

False positives represent applicants incorrectly flagged as having payment difficulties. False negatives represent applicants with actual payment difficulties who were not identified by the model.

Both error types matter in credit-risk applications. Their relative importance depends on business costs and risk policies.

## False Positive and False Negative Profile Analysis

Applicant profiles for false positives and false negatives were compared using selected financial and demographic features.

Some descriptive observations:

- False-positive applicants had lower average external credit scores.
- False-negative applicants had higher average external credit scores.
- False-negative applicants were older on average.
- False-negative applicants had longer average employment duration.

These observations describe differences between prediction groups and do not establish causal reasons for model errors.

## Subgroup Performance Analysis

Subgroup performance was examined across income and credit-amount groups using validation data.

Examples of observed results:

| Group | Applicants | Default Rate | ROC-AUC |
|---|---:|---:|---:|
| Low Income | 16,191 | 8.41% | 0.7574 |
| High Income | 11,373 | 7.10% | 0.7514 |
| Low Credit | 12,570 | 6.98% | 0.7620 |
| High Credit | 12,064 | 6.42% | 0.7262 |

These are descriptive comparisons, not proof of fairness or evidence of causation. Subgroup evaluation should be expanded with appropriate fairness metrics and careful consideration of sensitive attributes.

## Model Stability Analysis

Repeated stratified 80/20 holdout experiments were conducted using random seeds 21, 42, and 100.

| Random State | ROC-AUC | F1 Score |
|---|---:|---:|
| 21 | 0.7628 | 0.2707 |
| 42 | 0.7668 | 0.2756 |
| 100 | 0.7591 | 0.2674 |
| Mean | 0.7629 | 0.2712 |
| Standard Deviation | 0.0038 | 0.0041 |

The relatively small variation across these runs suggests some consistency across the tested random splits.

This is a repeated holdout stability diagnostic, not external validation or proof of generalization to future lending populations.

## SHAP Model Explainability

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

External credit-related features had the largest average absolute SHAP values in the analyzed sample.

**Limitations of this analysis:**

- Only 10 validation applicants and 5 background samples were used.
- Categorical values were temporarily mapped to integers, which can introduce artificial ordinal relationships.
- Mean absolute SHAP values show contribution magnitude, not direction.
- SHAP explains model behavior, not causal relationships.

The results are exploratory and should not be treated as definitive global explanations.

## Model Card

A model card is provided to document the model's intended use, evaluation results, limitations, and ethical considerations.

See:

- `reports/MODEL_CARD.md`

The model is an experimental research portfolio project and is not intended for automated real-world loan approval.

## Reports and Visualizations

Additional analysis outputs are available in the `reports/` directory.

| Report or Visualization | Description |
|---|---|
| `dataset_quality_summary.csv` | Dataset quality validation |
| `outlier_detection.csv` | IQR-based outlier analysis |
| `outlier_percentage.png` | Outlier percentage visualization |
| `feature_selection_scores.png` | Statistical feature selection scores |
| `random_forest_tuning.csv` | Random Forest tuning results |
| `random_forest_tuning_analysis.md` | Random Forest tuning interpretation |
| `gradient_boosting_thresholds.csv` | Earlier threshold comparison results |
| `gradient_boosting_threshold_performance.png` | Threshold performance visualization |
| `model_calibration.csv` | Earlier calibration results |
| `model_calibration.png` | Earlier calibration curve |
| `error_analysis.csv` | Prediction error metrics |
| `fp_fn_profile_comparison.csv` | False positive and false negative profile comparison |
| `shap_feature_importance.csv` | SHAP feature importance |
| `shap_feature_importance.png` | SHAP feature importance visualization |
| `independent_test_classification_report.csv` | Independent test classification report |
| `independent_test_precision_recall.csv` | Independent test precision-recall data |
| `independent_test_precision_recall.png` | Independent test precision-recall curve |
| `cost_sensitive_evaluation.csv` | Hypothetical cost-sensitive evaluation |
| `validation_threshold_selection.csv` | Validation threshold comparison |
| `final_threshold_test_metrics.csv` | Independent test metrics at selected threshold |
| `final_threshold_test_classification_report.csv` | Classification report at selected threshold |
| `validation_probability_calibration.csv` | Validation calibration analysis |
| `validation_probability_calibration.png` | Validation calibration curve |
| `probability_calibration_comparison.csv` | Calibration method comparison |
| `gradient_boosting_hyperparameter_tuning.csv` | Gradient Boosting configuration comparison |
| `feature_ablation_analysis.csv` | Feature group ablation results |
| `permutation_feature_importance.csv` | Permutation feature importance |
| `subgroup_performance_analysis.csv` | Validation subgroup performance |
| `model_stability_analysis.csv` | Repeated holdout stability results |
| `MODEL_CARD.md` | Model documentation and limitations |
| `final_evaluation_report.md` | Earlier final model evaluation report |

## Project Structure

```text
credit-risk-prediction/
│
├── data/
│   ├── raw/
│   └── processed/
│
├── models/
│
├── notebooks/
│
├── reports/
│   ├── *.csv
│   ├── *.png
│   └── *.md
│
├── src/
│   ├── data_split.py
│   ├── three_way_data_split.py
│   ├── feature_engineering.py
│   ├── feature_selection.py
│   ├── gradient_boosting.py
│   ├── random_forest.py
│   ├── model_comparison.py
│   ├── independent_test_evaluation.py
│   ├── validation_threshold_selection.py
│   ├── final_threshold_test_evaluation.py
│   ├── probability_calibration_comparison.py
│   ├── permutation_feature_importance.py
│   ├── subgroup_performance_analysis.py
│   ├── model_stability_analysis.py
│   └── ...
│
├── .gitignore
├── pyproject.toml
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/sejal-oli7/credit-risk-prediction.git
cd credit-risk-prediction
```

### 2. Install dependencies

Install [uv](https://docs.astral.sh/uv/) if it is not already installed.

```bash
uv sync
```

### 3. Add the dataset

Download the Home Credit Default Risk dataset from Kaggle and place `application_train.csv` inside:

```text
data/raw/application_train.csv
```

### 4. Run analysis scripts

Run commands from the project root directory.

Examples:

```bash
uv run python -m src.dataset_quality_check
uv run python -m src.duplicate_id_analysis
uv run python -m src.outlier_detection
uv run python -m src.outlier_visualization
uv run python -m src.feature_engineering
uv run python -m src.feature_selection
uv run python -m src.feature_selection_visualization
uv run python -m src.random_forest_tuning_analysis
uv run python -m src.gradient_boosting_threshold_tuning
uv run python -m src.gradient_boosting_threshold_visualization
uv run python -m src.model_calibration_analysis
uv run python -m src.error_analysis
uv run python -m src.false_positive_negative_analysis
uv run python -m src.shap_explainability
```

Newer independent evaluation and analysis scripts include:

```bash
uv run python -m src.three_way_data_split
uv run python -m src.independent_test_evaluation
uv run python -m src.independent_test_classification_report
uv run python -m src.independent_test_precision_recall
uv run python -m src.cost_sensitive_evaluation
uv run python -m src.validation_threshold_selection
uv run python -m src.final_threshold_test_evaluation
uv run python -m src.validation_probability_calibration
uv run python -m src.probability_calibration_comparison
uv run python -m src.gradient_boosting_hyperparameter_tuning
uv run python -m src.feature_ablation_analysis
uv run python -m src.permutation_feature_importance
uv run python -m src.subgroup_performance_analysis
uv run python -m src.model_stability_analysis
```

Individual scripts may require the dataset and dependencies to be available.

## Limitations and Future Improvements

- The dataset is imbalanced, with approximately 8.07% positive cases.
- Earlier experiments reused validation data for several model comparisons and threshold experiments.
- Selecting a threshold using the same validation data can lead to optimistic performance estimates.
- The newer three-way workflow provides an independent test evaluation, but further external validation is needed.
- Probability calibration needs further evaluation before probabilities can be interpreted as real-world risk estimates.
- SHAP analysis needs a larger and more representative sample with better categorical handling.
- Permutation importance can be affected by correlated features.
- Subgroup analysis is descriptive and does not establish fairness.
- Sensitive attributes require careful legal and ethical review.
- IQR-based outlier detection can flag legitimate binary and ordinal values.
- The models have not been tested in a real lending environment.
- Hypothetical cost scenarios do not represent actual lending costs.

Future work:

- Evaluate the model on additional external datasets.
- Investigate calibration on independent data.
- Explore business-informed cost-sensitive threshold selection.
- Experiment with XGBoost and LightGBM.
- Improve explainability methodology.
- Perform more comprehensive fairness evaluation.
- Explore neural networks for credit-risk prediction.
- Build a prediction API and user interface.

## Disclaimer

This project is developed for educational and research purposes. Predictions are experimental and should not be used as the sole basis for real-world loan approval or financial decisions.

## Author

**Sejal Oli**

- GitHub: [sejal-oli7](https://github.com/sejal-oli7)
- LinkedIn: [Sejal Oli](https://www.linkedin.com/in/sejal-oli-56bab932a/)
---

## Deep Learning: Neural Network Experiments

A feedforward Neural Network was developed using TensorFlow and Keras to investigate deep learning approaches for imbalanced credit-risk classification.

### Neural Network Preprocessing

The Neural Network preprocessing pipeline includes:

- Numerical missing-value imputation using median values.
- Numerical feature standardization using StandardScaler.
- Categorical missing-value imputation using most frequent values.
- One-hot encoding of categorical features.
- Sparse feature representation before neural network training.
- Conversion to dense float32 arrays for TensorFlow training.

The preprocessing pipeline is fitted using training data only.

The final processed dataset contains 254 features.

### Neural Network Architectures

The following architectures were compared:

| Architecture | Hidden Layers | Parameters |
|---|---|---:|
| Small | 64, 32 | 18,433 |
| Baseline | 128, 64 | 40,961 |
| Deep | 256, 128, 64 | 106,497 |

The experiments also investigated:

- Class-weighted training.
- Dropout regularization.
- L2 regularization.
- Combined Dropout and L2 regularization.
- Different learning rates.
- Different batch sizes.
- Early stopping based on validation ROC-AUC.

### Regularization Comparison

The following results were obtained on validation data at threshold 0.50.

| Configuration | ROC-AUC | Precision | Recall | F1 Score |
|---|---:|---:|---:|---:|
| L2 Regularization | **0.7484** | 0.1613 | 0.6694 | 0.2600 |
| No Regularization | 0.7468 | 0.1553 | 0.6986 | 0.2542 |
| Dropout + L2 | 0.7464 | 0.1629 | 0.6611 | **0.2614** |
| Dropout | 0.7464 | 0.1545 | 0.7004 | 0.2531 |

L2 regularization achieved the highest validation ROC-AUC among these configurations. Dropout + L2 achieved the highest F1 score at the default threshold.

The differences were relatively small and should not be interpreted as proof of superior generalization.

### Neural Network vs Gradient Boosting

Both model families were compared on the same validation split at threshold 0.50.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Average Precision |
|---|---:|---:|---:|---:|---:|---:|
| Gradient Boosting | 91.98% | 60.16% | 1.94% | 3.76% | **0.7591** | **0.2443** |
| Neural Network (L2) | 69.23% | 16.13% | 66.94% | **26.00%** | 0.7484 | 0.2237 |

Gradient Boosting achieved better ROC-AUC and Average Precision in this comparison, while the Neural Network identified a larger proportion of default cases at threshold 0.50.

The results illustrate the effect of class imbalance and classification thresholds on model behavior.

### Final Neural Network Model Selection

Nine saved Neural Network candidates were evaluated using the same validation dataset.

The selection criterion was:

1. ROC-AUC as the primary metric.
2. Average Precision as the secondary metric.

The L2 Regularization model ranked first with validation ROC-AUC of 0.7484.

Selected model:

`models/neural_network_regularized_l2.keras`

Architecture:

`254 → 256 → 128 → 64 → 1`

Regularization:

- L2 strength: 0.001
- Output activation: Sigmoid
- Hidden-layer activation: ReLU
- Optimizer: Adam

### Final Independent Neural Network Test Evaluation

The classification threshold was selected by maximizing F1 score on validation data and then frozen before test evaluation.

Selected threshold: **0.654183**

Final independent test results:

| Metric | Test Result |
|---|---:|
| Accuracy | 83.93% |
| Precision | 23.02% |
| Recall | 42.30% |
| F1 Score | 29.82% |
| ROC-AUC | 75.17% |
| Average Precision | 23.68% |

Confusion matrix:

| | Predicted Non-Default | Predicted Default |
|---|---:|---:|
| Actual Non-Default | 49,517 | 7,021 |
| Actual Default | 2,865 | 2,100 |

The model correctly identified 2,100 of the 4,965 actual default cases in the test dataset.

The default-class precision of 23.02% indicates that many applicants flagged as potential defaulters did not experience recorded payment difficulties.

The test results are reported using the validation-selected threshold. The independent test set was not used to tune the threshold or select the Neural Network model.

### Neural Network Reports and Scripts

Important implementation files:

- `src/neural_network_preprocessing.py`
- `src/neural_network_model.py`
- `src/neural_network_training.py`
- `src/neural_network_class_weight_training.py`
- `src/neural_network_validation_evaluation.py`
- `src/neural_network_threshold_tuning.py`
- `src/neural_network_precision_recall.py`
- `src/neural_network_architecture_comparison.py`
- `src/neural_network_regularization.py`
- `src/neural_network_training_configuration.py`
- `src/neural_network_vs_gradient_boosting.py`
- `src/neural_network_final_model_selection.py`
- `src/neural_network_final_test_evaluation.py`

Important generated reports:

- `reports/neural_network_loss_curve.png`
- `reports/neural_network_auc_curve.png`
- `reports/neural_network_precision_recall_curve.png`
- `reports/neural_network_architecture_comparison.csv`
- `reports/neural_network_regularization_comparison.csv`
- `reports/neural_network_training_configuration.csv`
- `reports/neural_network_vs_gradient_boosting.csv`
- `reports/neural_network_final_model_selection.csv`
- `reports/neural_network_final_test_evaluation.csv`
- `reports/neural_network_final_test_confusion_matrix.csv`
- `reports/neural_network_final_test_classification_report.csv`

### Neural Network Probability Calibration

Probability calibration was evaluated using the existing validation predictions from the selected regularized Neural Network.

Two calibration methods were compared:

- Platt Scaling
- Isotonic Regression

The original validation predictions were divided into two stratified subsets using `random_state=42`:

- Calibration-fit subset: 24,601 applicants.
- Calibration-evaluation subset: 24,601 applicants.

Both calibration methods were fitted on the calibration-fit subset and evaluated on the separate calibration-evaluation subset.

#### Calibration Method Comparison

| Method | Brier Score | Log Loss | ECE |
|---|---:|---:|---:|
| Original | 0.192942 | 0.565991 | 0.324098 |
| Platt Scaling | 0.068338 | 0.248283 | 0.005990 |
| Isotonic Regression | 0.068239 | 0.248902 | 0.002273 |

Lower values indicate better probability calibration for all three metrics.

Both calibration methods substantially improved probability accuracy compared with the original model predictions.

#### Paired Bootstrap Comparison

A paired bootstrap analysis with 1,000 iterations was performed to compare Platt Scaling and Isotonic Regression.

The same bootstrap applicant indices were used for both methods in every iteration.

The difference was defined as:

`Platt Scaling - Isotonic Regression`

| Metric | Difference | 95% CI Lower | 95% CI Upper |
|---|---:|---:|---:|
| Brier Score | 0.000099 | -0.000010 | 0.000207 |
| ECE | 0.003717 | -0.000399 | 0.004568 |

Both confidence intervals include zero. Therefore, this analysis does not establish a statistically significant difference between the two calibration methods at the 5% significance level.

Isotonic Regression achieved lower point estimates for both metrics, but its superiority over Platt Scaling is not established by this paired bootstrap comparison.

#### Calibration Analysis Limitations

- Calibration was evaluated on a held-out portion of the existing validation predictions, not an untouched external dataset.
- Bootstrap intervals estimate uncertainty conditional on the fitted calibration models and evaluation subset.
- The calibration models were not refitted during bootstrap resampling.
- ECE depends on the binning strategy.
- Calibration improves probability reliability but does not necessarily improve model discrimination.
- The independent test dataset was not accessed during these calibration experiments.

Important implementation files:

- `src/neural_network_probability_calibration.py`
- `src/neural_network_calibration_comparison.py`
- `src/neural_network_calibrated_subgroup_evaluation.py`
- `src/neural_network_calibration_bootstrap_confidence_intervals.py`
- `src/neural_network_paired_calibration_bootstrap.py`

Important generated reports:

- `reports/neural_network_calibration_summary.csv`
- `reports/neural_network_calibration_comparison.csv`
- `reports/neural_network_calibrated_gender_evaluation.csv`
- `reports/neural_network_calibrated_age_evaluation.csv`
- `reports/neural_network_calibration_bootstrap_ci.csv`
- `reports/neural_network_paired_calibration_bootstrap.csv`

### Neural Network Calibration Stability Analysis

Calibration stability was evaluated across five stratified random splits using random states 42, 43, 44, 45, and 46.

Each split used:
- 50% calibration-fit subset.
- 50% calibration-evaluation subset.
- Platt Scaling and Isotonic Regression fitted independently.
- Brier Score and Expected Calibration Error (ECE) for evaluation.

#### Five-Split Stability Results

| Method | Mean Brier Score | Brier Std | Mean ECE | ECE Std |
|---|---:|---:|---:|---:|
| Original | 0.193402 | 0.001092 | 0.323913 | 0.001240 |
| Platt Scaling | 0.068593 | 0.000292 | 0.005920 | 0.000339 |
| Isotonic Regression | 0.068565 | 0.000325 | 0.002740 | 0.000983 |

#### Findings

- Both calibration methods substantially improved probability calibration compared with the original predictions.
- Isotonic Regression achieved a slightly lower mean Brier Score.
- Isotonic Regression achieved a lower mean ECE.
- Platt Scaling showed lower standard deviation for both metrics across these five splits.
- These results suggest both methods are reasonably consistent across the tested splits, with different strengths.

These are descriptive results, not a statistical significance test. The five splits reuse the same validation population and should not be considered five independent datasets.

#### Limitations

- The analysis uses existing validation predictions rather than an independent external dataset.
- Calibration models are refitted for each split.
- The independent test dataset was not accessed.
- Results may vary with different random splits and binning choices for ECE.

Implementation:

- `src/neural_network_calibration_stability.py`

Generated reports:

- `reports/neural_network_calibration_stability.csv`
- `reports/neural_network_calibration_stability_summary.csv`

#### Calibration Stability Visualizations

Three visualizations were generated to examine calibration performance across five stratified random splits (random states 42–46).

**Brier Score Stability**

![Brier Score Stability](reports/figures/neural_network_calibration_brier_stability.png)

**Expected Calibration Error Stability**

![ECE Stability](reports/figures/neural_network_calibration_ece_stability.png)

**Platt Scaling vs Isotonic Regression**

![Calibration Stability Comparison](reports/figures/neural_network_calibration_stability_comparison.png)

#### Visualization Findings

- Both calibration methods maintained relatively stable Brier Scores across the five splits.
- Isotonic Regression achieved slightly lower Brier Scores on average.
- Isotonic Regression consistently produced lower ECE than Platt Scaling in these five experiments.
- Platt Scaling showed slightly lower variation in Brier Score and ECE across the tested splits.
- The original model's calibration errors remained substantially higher than those of the calibrated models.

These visualizations provide descriptive comparisons only. They do not establish statistical significance or guarantee performance on unseen external datasets.

Implementation:

- `src/neural_network_calibration_stability_visualization.py`

Generated figures:

- `reports/figures/neural_network_calibration_brier_stability.png`
- `reports/figures/neural_network_calibration_ece_stability.png`
- `reports/figures/neural_network_calibration_stability_comparison.png`


### Neural Network Fairness Bootstrap Confidence Intervals

A stratified nonparametric bootstrap analysis was performed to estimate 95% confidence intervals for neural network fairness metrics across gender and age groups.

**Experimental configuration:**

- Model: Selected regularized neural network.
- Decision threshold: 0.654183 (selected using validation data).
- Evaluation population: 49,202 validation applicants.
- Bootstrap iterations: 1,000.
- Confidence level: 95%.
- Random state: 42.
- Gender analysis excludes the single XNA gender record, consistent with the original fairness analysis.
- Bootstrap resampling preserves the observed sample size of each demographic group.

#### Bootstrap Results

| Fairness Metric | Gender Point Estimate | Gender 95% CI | Age Point Estimate | Age 95% CI |
|---|---:|---:|---:|---:|
| Demographic Parity Difference | 0.107669 | 0.100666–0.114745 | 0.355530 | 0.333286–0.377339 |
| Equal Opportunity Difference | 0.135655 | 0.105192–0.167438 | 0.629456 | 0.546430–0.701773 |
| False Positive Rate Difference | 0.095149 | 0.088114–0.102134 | 0.316911 | 0.294308–0.338835 |
| Equalized Odds Difference | 0.135655 | 0.105192–0.167438 | 0.629456 | 0.546430–0.701773 |

#### Findings

- All 1,000 bootstrap iterations produced valid estimates for every reported metric.
- The confidence intervals quantify sampling uncertainty in the observed subgroup fairness gaps.
- Age-group fairness gaps were larger than gender-group gaps in this validation analysis.
- All reported confidence intervals are above zero, indicating nonzero observed subgroup gaps under this bootstrap procedure.
- The point estimates reproduce the existing neural network fairness summary.

#### Limitations

- The analysis uses the existing validation population, not an independent external dataset.
- Bootstrap intervals are conditional on the selected model, threshold, and observed demographic group sizes.
- The analysis does not capture model-training uncertainty or establish the causes of subgroup differences.
- Fairness metrics depend on group definitions, sample composition, and the selected decision threshold.
- These results do not independently establish unlawful discrimination or determine whether a lending decision is fair.
- The independent test dataset was not accessed during this analysis.

Implementation:

- `src/neural_network_fairness_bootstrap.py`

Generated report:

- `reports/neural_network_fairness_bootstrap_ci.csv`

#### Fairness Bootstrap Confidence Interval Visualizations

Two horizontal error-bar visualizations were generated to compare fairness metric point estimates and their 95% bootstrap confidence intervals across gender and age groups.

**Gender Fairness — 95% Bootstrap Confidence Intervals**

![Gender Fairness Bootstrap Confidence Intervals](reports/figures/neural_network_gender_fairness_bootstrap_ci.png)

**Age Fairness — 95% Bootstrap Confidence Intervals**

![Age Fairness Bootstrap Confidence Intervals](reports/figures/neural_network_age_fairness_bootstrap_ci.png)

The visualizations show:

- Point estimates for four fairness metrics.
- Lower and upper 95% bootstrap confidence interval boundaries.
- A zero-difference reference line.
- Differences in the magnitude and uncertainty of gender and age subgroup fairness gaps.

These figures are descriptive summaries of validation-set bootstrap estimates. They do not establish causality or independently determine whether a model is fair.

Implementation:

- `src/neural_network_fairness_bootstrap_visualization.py`

Generated figures:

- `reports/figures/neural_network_gender_fairness_bootstrap_ci.png`
- `reports/figures/neural_network_age_fairness_bootstrap_ci.png`


### Neural Network Threshold-wise Fairness Bootstrap Confidence Intervals

A threshold-wise nonparametric bootstrap analysis was performed to quantify uncertainty in demographic fairness gaps across multiple classification thresholds.

Unlike the previous fairness bootstrap analysis, which evaluated only the selected decision threshold, this experiment evaluates fairness metrics across seven thresholds to examine how subgroup disparities vary with classification decisions.

**Experimental configuration:**

- Model: Selected regularized neural network.
- Evaluation population: 49,202 validation applicants.
- Thresholds: 0.30, 0.40, 0.50, 0.60, 0.654183, 0.70, and 0.80.
- Demographic analyses: Gender and age groups.
- Gender groups: F and M; the single XNA record is excluded.
- Age groups: Under 25, 25-34, 35-44, 45-54, 55-64, and 65+.
- Bootstrap iterations: 1,000 per demographic analysis.
- Confidence level: 95%.
- Random state: 42.
- Resampling: Independently within each demographic subgroup while preserving observed subgroup sample sizes.
- Confidence interval method: Percentile bootstrap.
- Data source: Validation predictions only.

#### Fairness Metrics

The following subgroup disparity metrics were evaluated:

- Demographic Parity Difference.
- Equal Opportunity Difference.
- False Positive Rate Difference.
- Equalized Odds Difference.

For each metric, the difference is calculated as the maximum subgroup rate minus the minimum subgroup rate. Equalized Odds Difference is the maximum of the equal opportunity and false positive rate differences.

#### Results at the Selected Threshold

The selected validation threshold was 0.654183.

| Fairness Metric | Gender Estimate | Gender 95% CI | Age Estimate | Age 95% CI |
|---|---:|---:|---:|---:|
| Demographic Parity Difference | 0.107638 | 0.100639–0.114680 | 0.355530 | 0.332081–0.377202 |
| Equal Opportunity Difference | 0.135219 | 0.104430–0.167003 | 0.629456 | 0.547961–0.699599 |
| False Positive Rate Difference | 0.095149 | 0.088114–0.102134 | 0.316911 | 0.293336–0.338155 |
| Equalized Odds Difference | 0.135219 | 0.104481–0.167003 | 0.629456 | 0.547961–0.699599 |

#### Findings

- A total of 56 confidence intervals were generated across seven thresholds, two demographic analyses, and four fairness metrics.
- All 1,000 bootstrap iterations were valid for both gender and age analyses.
- Age-group fairness gaps were larger than gender-group gaps at the selected threshold.
- The age equal opportunity difference was particularly large, with a point estimate of 0.629456.
- Gender demographic parity difference decreased from 0.175718 at threshold 0.50 to 0.026847 at threshold 0.80.
- Age demographic parity difference decreased from 0.593144 at threshold 0.50 to 0.085723 at threshold 0.80.
- The results demonstrate that measured subgroup disparities depend on the classification threshold.
- All confidence intervals at the selected threshold were above zero.

#### Limitations

- The analysis uses validation data and does not use the independent test dataset.
- Bootstrap intervals are conditional on the trained model, observed validation population, and demographic subgroup sizes.
- Saved prediction probabilities are rounded to six decimal places, which may introduce small differences compared with analyses using full-precision predictions.
- The bootstrap procedure does not capture model-training uncertainty.
- Changes in fairness metrics across thresholds do not necessarily indicate improvements in overall model quality.
- These statistical estimates do not establish causality or independently determine whether a lending decision is fair or discriminatory.

Implementation:

- `src/neural_network_fairness_threshold_bootstrap.py`

Generated report:

- `reports/neural_network_fairness_threshold_bootstrap_ci.csv`

The CSV contains all 56 confidence intervals, including point estimates, lower and upper confidence bounds, bootstrap iteration counts, and random-state information.

#### Threshold-wise Fairness Bootstrap Visualizations

Two publication-quality visualizations were generated to examine how demographic fairness disparities and their uncertainty change across seven classification thresholds.

**Visualization configuration:**

- Demographic analyses: Gender and age.
- Fairness metrics: Demographic Parity Difference, Equal Opportunity Difference, False Positive Rate Difference, and Equalized Odds Difference.
- Classification thresholds: 0.30, 0.40, 0.50, 0.60, 0.654183, 0.70, and 0.80.
- Confidence intervals: 95% percentile bootstrap intervals.
- Bootstrap iterations: 1,000.
- Resolution: 300 DPI.

**Generated figures:**

- `reports/figures/neural_network_gender_threshold_fairness_bootstrap_ci.png`
- `reports/figures/neural_network_age_threshold_fairness_bootstrap_ci.png`

Each figure contains four panels showing fairness point estimates and their 95% confidence intervals across classification thresholds. The selected threshold (0.654183) is highlighted with a vertical reference line.

**Implementation:**

- `src/neural_network_fairness_threshold_bootstrap_visualization.py`

These visualizations use validation predictions only and complement the threshold-wise bootstrap confidence interval CSV report.
#### Fairness Bootstrap Random Seed Stability

A bootstrap random seed stability experiment was conducted to evaluate how the random number generator affects fairness confidence interval estimates.

The experiment uses the same validation predictions, demographic subgroups, fairness metrics, and classification thresholds while varying only the bootstrap random seed.

**Experimental configuration:**

- Random seeds: 42, 21, 100, 2026, and 7.
- Bootstrap iterations: 1,000 per seed and demographic analysis.
- Total iterations: 5,000 per demographic analysis.
- Demographic analyses: Gender and age.
- Classification thresholds: 0.30, 0.40, 0.50, 0.60, 0.654183, 0.70, and 0.80.
- Confidence level: 95%.
- Confidence interval method: Percentile bootstrap.
- Resampling: Independently within each demographic subgroup while preserving observed subgroup sample sizes.
- Data source: Validation predictions only.
- Independent test dataset: Not used.

#### Results at the Selected Threshold

The selected validation threshold was 0.654183.

Mean confidence interval widths across the five random seeds:

| Fairness Metric | Gender Mean CI Width | Age Mean CI Width |
|---|---:|---:|
| Demographic Parity Difference | 0.014369 | 0.043617 |
| Equal Opportunity Difference | 0.061181 | 0.154887 |
| False Positive Rate Difference | 0.013993 | 0.045633 |
| Equalized Odds Difference | 0.061119 | 0.154887 |

#### Seed Stability Findings

- All five random seeds completed successfully.
- All 1,000 bootstrap iterations were valid for every seed and demographic analysis.
- The experiment generated 280 seed-specific confidence interval records and 56 aggregated stability summaries.
- Point estimates remained identical across all five seeds, with a maximum standard deviation of 0.000000.
- The maximum standard deviation of confidence interval widths was 0.001428 for gender and 0.007880 for age.
- Age-group confidence intervals generally had greater widths than gender-group confidence intervals.
- The results indicate that the estimated fairness point disparities are unchanged by bootstrap random seed selection, while confidence interval boundaries exhibit small Monte Carlo variation.

#### Limitations

- The experiment measures Monte Carlo sensitivity of bootstrap confidence intervals to random seed selection, not model-training instability.
- The intervals are conditional on the trained model, observed validation population, and demographic subgroup sizes.
- Five random seeds provide a limited assessment of random seed sensitivity.
- Bootstrap confidence intervals do not capture uncertainty arising from model retraining or changes in the underlying population.
- The analysis uses validation predictions only and does not access the independent test dataset.

**Implementation:**

- `src/neural_network_fairness_seed_stability.py`

**Generated reports:**

- `reports/neural_network_fairness_seed_stability.csv`
- `reports/neural_network_fairness_seed_stability_summary.csv`

The seed-specific report contains confidence interval estimates for every combination of demographic group, threshold, fairness metric, and random seed. The summary report aggregates confidence interval bounds and widths across the five seeds.
### Neural Network Fairness Bootstrap Convergence Analysis

To investigate the sensitivity of fairness confidence intervals to the number of bootstrap iterations, a cumulative bootstrap convergence analysis was performed using validation predictions.

**Experimental configuration:**
- Bootstrap random seed: `42`
- Confidence level: `95%`
- Bootstrap checkpoints: `100`, `250`, `500`, `750`, and `1,000`
- Sampling strategy: Cumulative bootstrap samples, reusing earlier samples at subsequent checkpoints
- Classification thresholds: `0.30`, `0.40`, `0.50`, `0.60`, `0.654183`, `0.70`, and `0.80`
- Demographic groups: Gender and age
- Fairness metrics: Demographic Parity Difference, Equal Opportunity Difference, False Positive Rate Difference, and Equalized Odds Difference
- Evaluation data: Validation set only

**Generated reports:**
- `reports/neural_network_fairness_bootstrap_convergence.csv`
- `reports/neural_network_fairness_bootstrap_convergence_summary.csv`

The convergence report contains 280 confidence interval records covering both demographic analyses, all seven thresholds, four fairness metrics, and five bootstrap checkpoints. All 1,000 bootstrap samples were valid for both demographic analyses.

**Convergence observations:**

At the selected threshold of `0.654183`, the confidence interval widths changed across checkpoints:

| Demographic group | Metric | 100 iterations | 250 iterations | 500 iterations | 750 iterations | 1,000 iterations |
|---|---|---:|---:|---:|---:|---:|
| Gender | Demographic Parity Difference | 0.013488 | 0.013631 | 0.013543 | 0.014111 | 0.014041 |
| Gender | Equal Opportunity Difference | 0.063419 | 0.059399 | 0.063589 | 0.062904 | 0.062574 |
| Gender | False Positive Rate Difference | 0.014152 | 0.013571 | 0.013709 | 0.014141 | 0.014020 |
| Gender | Equalized Odds Difference | 0.060867 | 0.059399 | 0.062720 | 0.062518 | 0.062522 |
| Age | Demographic Parity Difference | 0.037579 | 0.043725 | 0.044059 | 0.045512 | 0.045121 |
| Age | Equal Opportunity Difference | 0.149570 | 0.146580 | 0.144513 | 0.147466 | 0.151637 |
| Age | False Positive Rate Difference | 0.040757 | 0.043164 | 0.044226 | 0.045332 | 0.044820 |
| Age | Equalized Odds Difference | 0.149570 | 0.146580 | 0.144513 | 0.147466 | 0.151637 |

The maximum absolute changes in confidence interval width between consecutive checkpoints, across all thresholds and metrics, were:

| Checkpoint transition | Maximum absolute CI-width change |
|---|---:|
| 100 to 250 | 0.054400 |
| 250 to 500 | 0.014727 |
| 500 to 750 | 0.005451 |
| 750 to 1,000 | 0.020446 |

The largest remaining changes were concentrated in age-based Equal Opportunity Difference. At threshold `0.30`, its confidence interval width changed by `0.020446` between 750 and 1,000 iterations.

**Interpretation:**

- Gender-based confidence intervals generally exhibited smaller widths and smaller checkpoint-to-checkpoint changes than age-based intervals.
- Age-based Equal Opportunity Difference showed greater bootstrap variability, particularly at lower and intermediate classification thresholds.
- Confidence interval widths did not decrease monotonically as bootstrap iterations increased. This is expected because empirical percentile estimates fluctuate with finite bootstrap samples.
- Although some intervals showed relatively small changes, the analysis does not establish definitive convergence at 1,000 iterations.
- Using a fixed random seed and cumulative samples makes checkpoint comparisons reproducible and ensures that earlier bootstrap samples are retained at later checkpoints.

This experiment provides an empirical assessment of bootstrap sensitivity and highlights the importance of subgroup-specific uncertainty analysis.

**Research limitation:** This analysis uses validation data only, one fixed bootstrap seed, and a maximum of 1,000 iterations. It does not establish convergence across independent random seeds or provide evidence of fairness on unseen test data.
### Neural Network Fairness Bootstrap Sample-Size Analysis

An additional bootstrap experiment was conducted to investigate how the sample size of individual bootstrap replicates affects the precision of demographic fairness confidence intervals.

**Experimental configuration:**
- Bootstrap iterations: `1,000` per configuration
- Bootstrap sample fractions: `25%`, `50%`, `75%`, and `100%`
- Confidence level: `95%`
- Bootstrap random seed: `42`
- Sampling strategy: Stratified sampling with replacement within each demographic group
- Classification threshold: `0.654183`
- Demographic analyses: Gender and age
- Fairness metrics: Demographic Parity Difference, Equal Opportunity Difference, False Positive Rate Difference, and Equalized Odds Difference
- Evaluation data: Validation set only

The original validation population contained 49,202 applicants. Gender analysis excluded the single unknown-gender record, resulting in 49,201 applicants. Age analysis included all 49,202 applicants.

**Generated reports:**
- `reports/neural_network_fairness_bootstrap_sample_size.csv`

**Generated visualizations:**
- `reports/figures/neural_network_gender_bootstrap_sample_size.png`
- `reports/figures/neural_network_age_bootstrap_sample_size.png`

The experiment evaluated eight configurations across two demographic analyses and four fairness metrics, producing 32 confidence interval records. All 1,000 bootstrap iterations were valid for every configuration.

**Confidence interval width comparison:**

Gender fairness:

| Metric | 25% | 50% | 75% | 100% |
|---|---:|---:|---:|---:|
| Demographic Parity Difference | 0.028226 | 0.018974 | 0.017056 | 0.013986 |
| Equal Opportunity Difference | 0.126870 | 0.086881 | 0.078884 | 0.064906 |
| False Positive Rate Difference | 0.027281 | 0.019426 | 0.017207 | 0.013676 |
| Equalized Odds Difference | 0.108008 | 0.081441 | 0.077374 | 0.064825 |

Age fairness:

| Metric | 25% | 50% | 75% | 100% |
|---|---:|---:|---:|---:|
| Demographic Parity Difference | 0.084205 | 0.064456 | 0.051868 | 0.044047 |
| Equal Opportunity Difference | 0.304751 | 0.224621 | 0.182656 | 0.149722 |
| False Positive Rate Difference | 0.088966 | 0.065804 | 0.055217 | 0.045310 |
| Equalized Odds Difference | 0.304751 | 0.224621 | 0.182656 | 0.149722 |

**Key findings:**

- All eight fairness metrics exhibited strictly decreasing confidence interval widths as bootstrap replicate sample size increased from 25% to 100%.
- Gender-based confidence intervals were consistently narrower than age-based confidence intervals.
- Age-based Equal Opportunity Difference had the widest confidence intervals across all sample-size configurations.
- Age-based Equal Opportunity Difference confidence interval width decreased from `0.304751` at 25% to `0.149722` at 100%, representing an approximately `50.9%` reduction.
- Point estimates remained unchanged across sample-size configurations because they were calculated using the original validation population.

**Interpretation:**

Increasing the number of observations in each bootstrap replicate improved the precision of the estimated fairness confidence intervals in this experiment. The findings also demonstrate that uncertainty varies considerably across demographic groups and fairness metrics.

This experiment evaluates statistical uncertainty, not changes in model fairness or predictive performance.

**Research limitations:** The experiment uses one fixed random seed, 1,000 bootstrap iterations per configuration, and validation data only. The results do not establish generalization to unseen test data or guarantee that the observed sample-size relationship holds for other datasets and models.
### Neural Network Fairness Bootstrap Distribution Analysis

A bootstrap distribution analysis was conducted to examine the variability and shape of demographic fairness gap estimates.

### Fairness Confidence Interval Comparison

Compared bootstrap confidence intervals for demographic fairness gaps between Gender and Age groups using validation data.

**Configuration:**
- Classification threshold: 0.654183
- Bootstrap iterations: 1,000 per demographic group
- Confidence level: 95%
- Bootstrap method: Independent group-wise bootstrap resampling
- Random state: 42
- Metrics: Demographic Parity, Equal Opportunity, False Positive Rate, and Equalized Odds

**Results:**

| Fairness Metric | Gender Gap | Age Gap | Age − Gender | 95% Difference CI |
|---|---:|---:|---:|---:|
| Demographic Parity | 0.107669 | 0.355530 | 0.247862 | [0.224892, 0.271465] |
| Equal Opportunity | 0.135655 | 0.629456 | 0.493801 | [0.401855, 0.573364] |
| False Positive Rate | 0.095149 | 0.316911 | 0.221762 | [0.197668, 0.244629] |
| Equalized Odds | 0.135655 | 0.629456 | 0.493801 | [0.401855, 0.573364] |

**Key Findings:**
- None of the four Gender and Age confidence interval pairs overlap.
- All four bootstrap difference confidence intervals exclude zero.
- The bootstrap proportion of Age gaps exceeding Gender gaps was 1.000 across all four metrics.
- Age-related fairness gaps were consistently larger than Gender-related gaps in this validation analysis.
- Equal Opportunity and Equalized Odds produced identical point-estimate differences because the TPR gap dominated the Equalized Odds calculation.

**Methodological Notes:**
- Difference intervals were calculated from independently generated bootstrap samples for Age and Gender.
- Bootstrap iteration indices do not represent paired applicant observations.
- Bootstrap proportions are descriptive and should not be interpreted as hypothesis-test p-values.
- Confidence interval overlap is descriptive; the bootstrap difference interval provides the more direct comparison.
- These results do not establish causality or prove discrimination.

**Output:**
- `reports/neural_network_fairness_ci_comparison.csv`
- `src/neural_network_fairness_ci_comparison.py`

### Fairness Metric Threshold Sensitivity Analysis

Evaluated how demographic fairness metrics change across seven classification thresholds using validation-set bootstrap results.

**Configuration:**
- Thresholds: 0.30, 0.40, 0.50, 0.60, 0.654183, 0.70, 0.80
- Demographic groups: Gender and Age
- Fairness metrics: Demographic Parity, Equal Opportunity, False Positive Rate, Equalized Odds
- Confidence level: 95%
- Bootstrap iterations: 1,000 per threshold and demographic group
- Data source: Existing validation-only threshold-wise bootstrap report

**Key Findings:**
- All eight group-metric combinations exhibited non-monotonic behavior.
- Age Demographic Parity had a gap range of 0.540741.
- Age Equal Opportunity had a gap range of 0.545966.
- Age False Positive Rate had a gap range of 0.538544.
- Gender fairness metric ranges were considerably smaller.
- Age False Positive Rate had a strong negative threshold-gap Pearson correlation of -0.9313.
- Gender Equal Opportunity had a weak negative correlation of -0.1808.
- All eight metrics reached their minimum observed gaps at threshold 0.80.

**Methodology:**
- Calculated minimum and maximum fairness gaps and their corresponding thresholds.
- Measured fairness gap ranges and percentage changes between the first and last thresholds.
- Calculated linear trend slopes and Pearson correlations.
- Summarized the widths of existing 95% bootstrap confidence intervals.

**Limitations:**
- Correlation and linear slope describe overall association, not causation.
- Non-monotonic behavior means a single linear trend does not fully describe threshold sensitivity.
- A lower fairness gap alone does not establish a better classification threshold.
- Results are limited to the tested validation thresholds and demographic group definitions.

**Output:**
- `reports/neural_network_fairness_metric_sensitivity.csv`
- `src/neural_network_fairness_metric_sensitivity.py`


### Fairness–Performance Trade-off Analysis

A validation-only analysis was conducted to examine how classification threshold changes affect overall neural network performance and demographic fairness.

**Configuration:**
- Model: Regularized neural network (`neural_network_regularized_l2.keras`)
- Dataset: Validation set only
- Validation applicants: 49,202
- Thresholds: 0.30, 0.40, 0.50, 0.60, 0.654183, 0.70, 0.80
- Selected operating threshold: 0.654183
- Demographic groups: Gender and Age
- Fairness metrics: Demographic Parity Difference, Equal Opportunity Difference, False Positive Rate Difference, and Equalized Odds Difference

**Methodology:**

Overall performance metrics (Accuracy, Precision, Recall, F1-score, ROC-AUC, and Average Precision) were calculated from validation predictions at each threshold.

Demographic fairness gaps were calculated using the existing subgroup threshold metrics. Each gap represents the maximum minus minimum metric value across groups within the corresponding demographic category.

Equalized Odds Difference is defined as the maximum of the Equal Opportunity Difference and False Positive Rate Difference.

Gender fairness calculations compare the F and M groups; one XNA applicant is excluded from gender subgroup analysis. Overall performance metrics use all 49,202 validation applicants. Age subgroup analysis includes all six age groups.

Two undefined subgroup F1 values for the 65+ age group at thresholds 0.70 and 0.80 were retained as missing values in the source report. They do not affect this analysis because subgroup F1 is not used to calculate fairness gaps.

**Overall Performance Results:**

| Threshold | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.4371 | 0.1142 | 0.8844 | 0.2024 | 0.7484 |
| 0.40 | 0.5796 | 0.1363 | 0.7883 | 0.2324 | 0.7484 |
| 0.50 | 0.6923 | 0.1613 | 0.6694 | 0.2600 | 0.7484 |
| 0.60 | 0.7912 | 0.1992 | 0.5249 | 0.2888 | 0.7484 |
| 0.654183 | 0.8408 | 0.2357 | 0.4333 | 0.3053 | 0.7484 |
| 0.70 | 0.8721 | 0.2649 | 0.3291 | 0.2935 | 0.7484 |
| 0.80 | 0.9110 | 0.3480 | 0.1176 | 0.1758 | 0.7484 |

**Fairness–Performance Findings:**

At the selected threshold of 0.654183:

| Fairness Metric | Gender | Age |
|---|---:|---:|
| Demographic Parity Difference | 0.1076 | 0.3555 |
| Equal Opportunity Difference | 0.1352 | 0.6295 |
| False Positive Rate Difference | 0.0951 | 0.3169 |
| Equalized Odds Difference | 0.1352 | 0.6295 |

Key observations:

- Threshold 0.80 produced the lowest observed fairness gaps for both demographic categories.
- However, recall decreased to 0.1176, indicating that the model identified substantially fewer actual defaulters.
- Threshold 0.654183 achieved the highest F1-score among the seven evaluated thresholds (0.3053).
- Age-related fairness gaps were consistently larger than gender-related gaps across all evaluated thresholds.
- ROC-AUC remained constant across thresholds because it evaluates probability ranking rather than threshold-specific class predictions.
- No single evaluated threshold optimized all performance and fairness objectives simultaneously.

**Limitations:**

- This analysis is descriptive and does not establish causal relationships.
- Lower demographic fairness gaps do not automatically establish that a threshold is fair or appropriate.
- Fairness metrics depend on the selected demographic grouping and threshold.
- The analysis uses validation data only. The independent test set was not used for threshold selection or fairness analysis.
- Predicted probabilities in the individual prediction report are rounded to six decimal places, which may cause small differences from calculations using full-precision probabilities.

**Generated Report:**
- `reports/neural_network_fairness_performance_tradeoff.csv`
- 14 records (7 thresholds × 2 demographic categories)
- 14 columns
### Fairness–Performance Pareto Frontier Analysis

A multi-objective Pareto frontier analysis was conducted to identify non-dominated classification thresholds across predictive performance and demographic fairness objectives.

**Configuration:**
- Model: Regularized neural network (`neural_network_regularized_l2.keras`)
- Evaluation dataset: Validation set only
- Validation applicants: 49,202
- Demographic categories: Gender and Age
- Evaluated thresholds: 0.30, 0.40, 0.50, 0.60, 0.654183, 0.70, 0.80
- Selected operating threshold: 0.654183

**Optimization Objectives:**

The analysis considered five objectives simultaneously:

| Objective | Optimization Direction |
|---|---|
| F1-score | Maximize |
| Recall | Maximize |
| Demographic Parity Difference | Minimize |
| Equal Opportunity Difference | Minimize |
| False Positive Rate Difference | Minimize |

Equalized Odds Difference was excluded as a separate optimization objective because it is defined as the maximum of Equal Opportunity Difference and False Positive Rate Difference. Including it would introduce a redundant objective.

**Methodology:**

Each threshold was evaluated using the five objectives for Gender and Age separately.

A threshold was considered Pareto-optimal if no other evaluated threshold performed at least as well across every objective and strictly better in at least one objective.

Fairness gaps were converted into minimization objectives, while F1-score and Recall were treated as maximization objectives.

The analysis used the previously generated validation-only performance and subgroup fairness metrics. The independent test set was not used.

**Pareto Frontier Results:**

| Demographic Category | Evaluated Thresholds | Pareto-Optimal Thresholds | Dominated Thresholds |
|---|---:|---:|---:|
| Gender | 7 | 7 | 0 |
| Age | 7 | 7 | 0 |

All seven evaluated thresholds were Pareto-optimal for both demographic categories.

The selected operating threshold of `0.654183` was also Pareto-optimal for Gender and Age.

**Key Findings:**

- No evaluated threshold dominated another across all five optimization objectives.
- Lower thresholds generally offered higher recall, while higher thresholds reduced demographic fairness gaps.
- Intermediate thresholds provided stronger F1-score performance.
- All seven thresholds remained on the Pareto frontier because improvements in some objectives involved trade-offs in others.
- Being Pareto-optimal does not mean that a threshold is equally fair, equally useful, or suitable for deployment.
- The Pareto frontier provides a structured way to understand competing objectives rather than identifying one universally optimal threshold.

**Generated Visualizations:**

Gender Pareto Frontier:

![Gender Fairness Pareto Frontier](reports/figures/neural_network_gender_fairness_pareto.png)

Age Pareto Frontier:

![Age Fairness Pareto Frontier](reports/figures/neural_network_age_fairness_pareto.png)

**Generated Report:**
- `reports/neural_network_fairness_pareto_frontier.csv`
- 14 records (7 thresholds × 2 demographic categories)
- 16 columns

**Generated Figures:**
- `reports/figures/neural_network_gender_fairness_pareto.png`
- `reports/figures/neural_network_age_fairness_pareto.png`

**Limitations:**

- Pareto optimality is relative only to the seven evaluated thresholds and five selected objectives.
- A larger or continuous threshold search could identify additional trade-off solutions.
- Pareto optimality does not establish fairness, eliminate discrimination, or guarantee suitability for real-world lending decisions.
- The analysis is descriptive and does not establish causal relationships.
- The analysis uses validation data only; the independent test set was not used.
## Pareto Frontier Robustness Analysis

### Objective

Evaluated the robustness of the neural network's fairness-performance Pareto frontier under different objective combinations. The analysis investigates whether decision thresholds remain Pareto-optimal when the optimization criteria change.

All experiments use validation predictions only. The independent test set was not accessed.

### Methodology

- **Input:** Fairness-performance trade-off results across seven decision thresholds.
- **Demographic groups:** Gender and Age.
- **Objectives:** Five optimization criteria:
  - F1 Score (maximize)
  - Recall (maximize)
  - Demographic Parity Difference (minimize)
  - Equal Opportunity Difference (minimize)
  - False Positive Rate Difference (minimize)
- **Objective combinations:** All 31 non-empty subsets of the five objectives.
- **Total evaluations:** 434 threshold-level records (31 combinations × 7 thresholds × 2 demographic groups).
- **Selected threshold:** 0.654183.
- **Pareto dominance:** A solution is dominated when another solution performs at least as well across every selected objective and strictly better in at least one objective.

Fairness minimization objectives were transformed into maximization objectives for consistent Pareto dominance evaluation.

### Results

**Selected threshold robustness**

| Group | Pareto appearances | Frequency |
|---|---:|---:|
| Gender | 22/31 | 70.97% |
| Age | 22/31 | 70.97% |

**Threshold Pareto frequency**

| Threshold | Gender | Age |
|---:|---:|---:|
| 0.30 | 20/31 | 20/31 |
| 0.40 | 8/31 | 8/31 |
| 0.50 | 8/31 | 12/31 |
| 0.60 | 14/31 | 14/31 |
| 0.654183 | 22/31 | 22/31 |
| 0.70 | 20/31 | 20/31 |
| 0.80 | 28/31 | 28/31 |

The selected threshold remained Pareto-optimal in 70.97% of objective combinations for both demographic groups.

Threshold 0.80 had the highest frontier frequency (28/31), but frontier frequency alone does not establish that it is the best operational threshold. Its previously measured validation recall was only 0.1176.

**Objective-count sensitivity**

| Objective Count | Gender Average Frontier Size | Age Average Frontier Size |
|---:|---:|---:|
| 1 | 1.0 | 1.0 |
| 2 | 3.0 | 3.1 |
| 3 | 4.8 | 5.0 |
| 4 | 6.0 | 6.2 |
| 5 | 7.0 | 7.0 |

The average Pareto frontier size increased as more objectives were included. This is consistent with the increasing difficulty of dominating another threshold across multiple optimization criteria.

### Interpretation

- The selected threshold demonstrates reasonable robustness to objective selection, remaining Pareto-optimal in 22 of 31 combinations.
- Gender and Age show identical selected-threshold robustness frequencies.
- Threshold 0.80 appears most frequently on the frontier, but its low recall illustrates why fairness and predictive performance must be considered together.
- Increasing the number of objectives generally produces larger Pareto frontiers because dominance becomes more difficult.

These frequencies are descriptive sensitivity measures, not probabilities or statistical confidence estimates. The 31 objective combinations overlap and are not independent experiments.

### Generated Reports

**Scripts**
- `src/neural_network_fairness_pareto_robustness.py`
- `src/neural_network_fairness_pareto_robustness_visualization.py`

**CSV Reports**
- `reports/neural_network_fairness_pareto_robustness.csv`
- `reports/neural_network_fairness_pareto_robustness_summary.csv`

**Visualizations**

![Threshold Pareto Frequency](reports/figures/neural_network_fairness_pareto_robustness_frequency.png)

*Figure: Pareto frontier frequency across decision thresholds for Gender and Age.*

![Objective Count Sensitivity](reports/figures/neural_network_fairness_pareto_robustness_objective_sensitivity.png)

*Figure: Average Pareto-optimal threshold count across objective combinations.*

### Data Integrity

- Detailed report: 434 rows × 11 columns.
- Summary report: 62 rows × 7 columns.
- Missing values: 0.
- Duplicate records: 0.
- Independent test set: Not used.

### Intersectional Fairness Bootstrap Confidence Intervals

To assess the sampling variability of intersectional fairness
metrics, a stratified bootstrap analysis was performed using
the validation-set confusion matrix counts.

**Configuration:**
- Bootstrap iterations: 2,000
- Random seed: 42
- Confidence level: 95%
- Confidence interval method: Percentile Bootstrap
- Eligible intersectional groups: 11
- Excluded groups: 1 (insufficient positive-class support)

**Bootstrap Results:**

| Fairness Metric | Bootstrap Mean | 95% Confidence Interval |
|---|---:|---:|
| Demographic Parity Difference | 0.43855 | [0.40552, 0.47252] |
| Equal Opportunity Difference | 0.69778 | [0.59011, 0.79612] |
| False Positive Rate Difference | 0.40349 | [0.36796, 0.43865] |
| Equalized Odds Difference | 0.69778 | [0.59011, 0.79612] |

**Methodological Notes:**

- Resampling was performed separately within each eligible
  intersectional group's actual-default and actual-non-default
  classes.
- The class counts were held fixed during resampling.
- These intervals quantify conditional variability in the
  observed prediction outcomes, not model-training variability
  or uncertainty in demographic group prevalence.
- The analysis used fixed validation predictions. The independent
  test set was not used.
- Bootstrap confidence intervals should not be interpreted as
  evidence of causality or as proof that disparities generalize
  to the entire population.

**Experimental configuration:**
- Bootstrap iterations: `1,000` per demographic group
- Total bootstrap samples: `2,000`
- Confidence level: `95%`
- Random seed: `42`
- Classification threshold: `0.654183`
- Demographic analyses: Gender and Age
- Sampling strategy: Independent sampling with replacement within each demographic group
- Evaluation data: Validation set only

**Generated reports:**
- `reports/neural_network_fairness_bootstrap_distribution.csv`
- `reports/neural_network_fairness_bootstrap_distribution_samples.csv`

**Generated visualizations:**
- `reports/figures/neural_network_gender_bootstrap_distributions.png`
- `reports/figures/neural_network_age_bootstrap_distributions.png`

The individual bootstrap dataset contains 2,000 records and six columns, including demographic type, iteration number, and four fairness metrics. Validation confirmed zero missing values and zero duplicate rows.

**Distribution summary:**

| Demographic | Metric | Bootstrap Mean | Standard Deviation | Skewness |
|---|---|---:|---:|---:|
| Gender | Demographic Parity | 0.1077 | 0.0036 | 0.0830 |
| Gender | Equal Opportunity | 0.1355 | 0.0155 | 0.0611 |
| Gender | False Positive Rate | 0.0952 | 0.0035 | 0.1044 |
| Gender | Equalized Odds | 0.1355 | 0.0154 | 0.0788 |
| Age | Demographic Parity | 0.3553 | 0.0113 | 0.0342 |
| Age | Equal Opportunity | 0.6287 | 0.0393 | -0.2011 |
| Age | False Positive Rate | 0.3167 | 0.0115 | 0.0148 |
| Age | Equalized Odds | 0.6287 | 0.0393 | -0.2011 |

**Key findings:**

- Gender bootstrap distributions showed relatively small skewness across all four metrics.
- Age Equal Opportunity and Equalized Odds exhibited negative skewness of approximately `-0.2011`.
- Age-based fairness estimates had greater bootstrap variability than gender-based estimates.
- Equal Opportunity and Equalized Odds had the largest standard deviations in both demographic analyses.
- Bootstrap means remained close to their corresponding original point estimates.

**Interpretation:**

The bootstrap distributions provide additional information about the variability and asymmetry of demographic fairness estimates. The results indicate greater uncertainty in age-based fairness estimates compared with gender-based estimates.

**Research limitations:** The analysis uses one fixed random seed and 1,000 bootstrap iterations per demographic group. Skewness describes distribution asymmetry but does not establish normality. The analysis uses validation data only and does not represent independent test-set evaluation.
### Neural Network Fairness Bootstrap Correlation Analysis

A pairwise correlation analysis was performed to investigate relationships between demographic fairness metrics across bootstrap samples.

**Experimental configuration:**
- Bootstrap samples: 1,000 per demographic group
- Total observations: 2,000
- Demographic groups: Gender and Age
- Correlation methods: Pearson and Spearman
- Metrics: Demographic Parity Difference, Equal Opportunity Difference, False Positive Rate Difference, and Equalized Odds Difference
- Evaluation data: Validation-set bootstrap samples only

**Generated report:**
- `reports/neural_network_fairness_bootstrap_correlation.csv`

The report contains 12 pairwise comparisons: six for Gender and six for Age. Validation confirmed zero missing values and zero duplicate rows.

**Gender correlation results:**

| Metric Pair | Pearson | Spearman |
|---|---:|---:|
| Demographic Parity – Equal Opportunity | 0.3562 | 0.3266 |
| Demographic Parity – False Positive Rate | 0.8930 | 0.8887 |
| Demographic Parity – Equalized Odds | 0.3588 | 0.3268 |
| Equal Opportunity – False Positive Rate | -0.0229 | -0.0206 |
| Equal Opportunity – Equalized Odds | 0.9997 | 1.0000 |
| False Positive Rate – Equalized Odds | -0.0201 | -0.0204 |

**Age correlation results:**

| Metric Pair | Pearson | Spearman |
|---|---:|---:|
| Demographic Parity – Equal Opportunity | 0.3323 | 0.3277 |
| Demographic Parity – False Positive Rate | 0.9179 | 0.9104 |
| Demographic Parity – Equalized Odds | 0.3323 | 0.3277 |
| Equal Opportunity – False Positive Rate | 0.0446 | 0.0508 |
| Equal Opportunity – Equalized Odds | 1.0000 | 1.0000 |
| False Positive Rate – Equalized Odds | 0.0446 | 0.0508 |

**Key findings:**

- Demographic Parity Difference and False Positive Rate Difference showed strong positive correlations for both Gender and Age.
- The DP–FPR correlation was slightly higher for Age (Pearson: 0.9179) than Gender (Pearson: 0.8930).
- Equal Opportunity Difference and Equalized Odds Difference were almost perfectly correlated.
- Equal Opportunity Difference and False Positive Rate Difference showed negligible correlations.
- Pearson and Spearman coefficients showed similar patterns across the comparisons.

**Interpretation and limitations:**

These correlations describe relationships between paired bootstrap fairness estimates, not causal relationships or direct evidence of fairness improvement. Equalized Odds Difference is defined as the maximum of the TPR and FPR gaps. Its strong relationship with Equal Opportunity Difference reflects this mathematical construction and the dominance of the TPR gap in these bootstrap samples.

The analysis uses one fixed set of validation-derived bootstrap samples. It does not use the independent test set.
### Neural Network Fairness Equalized Odds Component Dominance Analysis

An additional bootstrap analysis investigated which component determines the Equalized Odds Difference across demographic groups.

Equalized Odds Difference is calculated as the maximum of the Equal Opportunity Difference (TPR gap) and False Positive Rate Difference (FPR gap).

**Experimental configuration:**
- Bootstrap samples: 1,000 per demographic group
- Total observations: 2,000
- Demographic groups: Gender and Age
- Dominance tolerance: `1e-10`
- Evaluation data: Validation-set bootstrap samples only

**Generated report:**
- `reports/neural_network_fairness_equalized_odds_dominance.csv`

**Results:**

| Measure | Gender | Age |
|---|---:|---:|
| Equal Opportunity dominant | 995 (99.50%) | 1,000 (100.00%) |
| False Positive Rate dominant | 5 (0.50%) | 0 (0.00%) |
| Tied components | 0 (0.00%) | 0 (0.00%) |
| Mean TPR − FPR gap | 0.040338 | 0.312017 |
| Median TPR − FPR gap | 0.040002 | 0.314472 |
| Standard deviation | 0.015932 | 0.040480 |
| Minimum TPR − FPR gap | -0.010401 | 0.178253 |
| Maximum TPR − FPR gap | 0.096502 | 0.433697 |

**Key findings:**

- Equal Opportunity Difference determined Equalized Odds Difference in 99.50% of Gender bootstrap samples.
- Equal Opportunity Difference dominated in all 1,000 Age bootstrap samples.
- False Positive Rate Difference dominated in only five Gender samples.
- No exact ties were observed within the specified numerical tolerance.
- The Age group showed a substantially larger positive average difference between TPR and FPR gaps.

**Interpretation:**

The results demonstrate that Equalized Odds Difference was predominantly determined by the TPR gap, particularly for the Age demographic group. This explains the near-perfect correlation between Equal Opportunity Difference and Equalized Odds Difference observed in the preceding bootstrap correlation analysis.

**Limitations:** These findings describe the component dominance within bootstrap estimates derived from the validation set. They do not establish causal relationships or demonstrate fairness improvement. The analysis does not use the independent test set.
### Deep Learning Limitations

- The dataset has a substantial class imbalance.
- Neural Network accuracy can be misleading without examining minority-class performance.
- The selected model still misses a substantial number of actual default cases.
- Many non-default applicants are incorrectly classified as potential defaulters.
- Threshold selection depends on the evaluation objective.
- The results are based on one dataset and one predefined split.
- Further external validation and fairness analysis are required.
- The model has not been evaluated in a real lending environment.

The Neural Network is an experimental research model and is not approved for real-world lending decisions.

## Intersectional Fairness Threshold Sensitivity Analysis

### Objective

Evaluated how classification threshold changes affect fairness metrics and predictive performance across Gender × Age intersectional groups.

The analysis uses the existing validation predictions and does not retrain the neural network or access the independent test set.

### Experimental Configuration

| Configuration | Value |
|---|---|
| Dataset | Home Credit Default Risk |
| Prediction split | Validation |
| Validation applicants | 49,202 |
| Eligible intersectional applicants | 48,951 |
| Total intersectional groups | 12 |
| Eligible groups | 11 |
| Excluded group | M_65+ |
| Minimum group size | 100 |
| Minimum class support | 20 |
| Threshold range | 0.30–0.80 |
| Threshold step | 0.05 |
| Selected threshold | 0.654183 |
| Number of thresholds | 12 |

The M_65+ group was excluded from the primary fairness comparisons because it contained only 9 actual default cases, below the minimum positive-class support requirement of 20.

The same 11 eligible groups were maintained across all thresholds to ensure consistent comparisons.

### Evaluation Metrics

**Group-level predictive performance**

- Accuracy
- Precision
- Recall / True Positive Rate
- False Positive Rate
- F1-score
- Selection rate
- Confusion matrix counts

**Intersectional fairness metrics**

- Demographic Parity Difference
- Demographic Parity Ratio
- Equal Opportunity Difference
- False Positive Rate Difference
- Equalized Odds Difference

Selection rate represents the proportion of applicants classified as predicted defaults, not the proportion approved for credit.

### Threshold Sensitivity Results

| Threshold | DP Difference | EO Difference | FPR Difference | Equalized Odds Difference | Mean Group Accuracy | Mean Group F1 |
|---:|---:|---:|---:|---:|---:|---:|
| 0.30 | 0.6236 | 0.4062 | 0.6232 | 0.6232 | 0.4137 | 0.1978 |
| 0.35 | 0.6705 | 0.5000 | 0.6649 | 0.6649 | 0.4843 | 0.2110 |
| 0.40 | 0.6908 | 0.6250 | 0.6774 | 0.6774 | 0.5493 | 0.2240 |
| 0.45 | 0.6940 | 0.6562 | 0.6761 | 0.6761 | 0.6085 | 0.2383 |
| 0.50 | 0.6728 | 0.8362 | 0.6460 | 0.8362 | 0.6576 | 0.2412 |
| 0.55 | 0.6347 | 0.8695 | 0.6024 | 0.8695 | 0.7088 | 0.2520 |
| 0.60 | 0.5470 | 0.8016 | 0.5109 | 0.8016 | 0.7626 | 0.2672 |
| 0.65 | 0.4463 | 0.7066 | 0.4111 | 0.7066 | 0.8131 | 0.2752 |
| **0.654183** | **0.4384** | **0.6969** | **0.4034** | **0.6969** | **0.8174** | **0.2766** |
| 0.70 | 0.3354 | 0.6408 | 0.2971 | 0.6408 | 0.8536 | 0.2595 |
| 0.75 | 0.2376 | 0.4951 | 0.2049 | 0.4951 | 0.8822 | 0.2292 |
| 0.80 | 0.1315 | 0.2621 | 0.1148 | 0.2621 | 0.9011 | 0.1554 |

### Key Findings

1. Mean group accuracy increased from 0.4137 at threshold 0.30 to 0.9011 at threshold 0.80.
2. Equalized Odds Difference reached its highest value of 0.8695 at threshold 0.55.
3. The lowest Equalized Odds Difference was 0.2621 at threshold 0.80.
4. Demographic Parity Difference decreased from its maximum of 0.6940 at threshold 0.45 to 0.1315 at threshold 0.80.
5. At the selected threshold of 0.654183, Equalized Odds Difference was 0.6969 and mean group accuracy was 0.8174.
6. Mean group F1 reached 0.2766 at the selected threshold, compared with 0.1554 at threshold 0.80.

### Interpretation

The results demonstrate that fairness measurements and predictive performance are sensitive to classification threshold selection.

Higher thresholds generally increased group-level accuracy while reducing the measured fairness gaps in this experiment. However, the improvement in fairness gaps at higher thresholds was accompanied by a reduction in mean group F1-score.

Therefore, minimizing a single fairness metric does not necessarily produce the best overall classification outcome.

Threshold selection involves trade-offs between predictive performance and multiple fairness objectives.

These findings are descriptive and do not establish causal discrimination.

### Methodological Notes

- All threshold comparisons use the same validation applicants and eligible intersectional groups.
- The saved `Predicted_Class` values are reused at threshold 0.654183 to preserve consistency with the original intersectional fairness report.
- Predictions at other thresholds are recalculated using saved predicted probabilities.
- One selected-threshold boundary mismatch was within the documented probability-rounding tolerance.
- The independent test set was not used for threshold sensitivity analysis.

### Generated Artifacts

**Source code**

- `src/neural_network_intersectional_threshold_sensitivity.py`

**Reports**

- `reports/neural_network_intersectional_threshold_group_metrics.csv`
- `reports/neural_network_intersectional_threshold_fairness_gaps.csv`
- `reports/neural_network_intersectional_threshold_sensitivity_summary.csv`

---

## Intersectional Fairness Threshold Optimization

### Objective

Identify Pareto-optimal classification thresholds for the neural network using intersectional Gender × Age fairness and subgroup performance metrics.

The analysis evaluates three competing objectives while enforcing minimum subgroup accuracy constraints.

All experiments use validation predictions only. The independent test set remains untouched.

### Methodology

**Optimization objectives:**

| Objective | Direction | Description |
|---|---|---|
| Mean Group F1 | Maximize | Average F1 across 11 eligible intersectional groups |
| Equalized Odds Difference | Minimize | Maximum of the TPR gap and FPR gap |
| Demographic Parity Difference | Minimize | Difference between maximum and minimum predicted-default rates |

**Accuracy constraints:**

Three minimum subgroup accuracy constraints are evaluated:

- 0.50 — relaxed constraint
- 0.60 — primary constraint
- 0.70 — stricter constraint

A threshold is feasible only when the minimum accuracy across all 11 eligible intersectional groups meets the specified constraint.

**Pareto optimization:**

- Uses dominance-based Pareto frontier identification.
- Maximizes Mean Group F1.
- Minimizes Equalized Odds Difference and Demographic Parity Difference.
- Identifies a separate Pareto frontier for each accuracy constraint.
- Does not use an arbitrary weighted fairness-performance score.

### Experimental Configuration

| Parameter | Configuration |
|---|---|
| Model | Regularized neural network with L2 |
| Prediction source | Saved validation predictions |
| Selected threshold | 0.654183 |
| Candidate thresholds | 12 |
| Eligible intersectional groups | 11 |
| Applicants evaluated | 48,951 |
| Accuracy constraints | 0.50, 0.60, 0.70 |
| Pareto tolerance | 1e-12 |
| Independent test set | Not accessed |

### Optimization Results

| Minimum Accuracy | Feasible Thresholds | Pareto-optimal Thresholds |
|---:|---:|---:|
| 0.50 | 6 | 4 |
| 0.60 | 4 | 4 |
| 0.70 | 2 | 2 |

**Pareto-optimal candidates:**

| Threshold | Mean Group F1 | Equalized Odds Difference | Demographic Parity Difference | Minimum Group Accuracy |
|---:|---:|---:|---:|---:|
| 0.654183 | 0.2766 | 0.6969 | 0.4384 | 0.6015 |
| 0.700000 | 0.2595 | 0.6408 | 0.3354 | 0.6876 |
| 0.750000 | 0.2292 | 0.4951 | 0.2376 | 0.7583 |
| 0.800000 | 0.1554 | 0.2621 | 0.1315 | 0.8135 |

The same four thresholds form the Pareto frontier under both the 0.50 and 0.60 constraints.

Under the stricter 0.70 constraint, only thresholds 0.75 and 0.80 remain feasible and Pareto-optimal.

### Key Findings

1. **Performance-oriented candidate:** Threshold 0.654183 achieves the highest Mean Group F1 of 0.2766 among feasible candidates under the 0.60 constraint.
2. **Fairness-gap-oriented candidate:** Threshold 0.80 achieves the lowest Equalized Odds Difference (0.2621) and Demographic Parity Difference (0.1315).
3. **Performance-fairness trade-off:** Increasing the threshold reduces measured fairness gaps but also reduces Mean Group F1. At 0.80, Mean Group F1 decreases to 0.1554.
4. **Constraint sensitivity:** The previously selected threshold 0.654183 is feasible and Pareto-optimal under the 0.50 and 0.60 constraints, but infeasible under the 0.70 constraint.
5. **No universally optimal threshold:** Multiple Pareto-optimal candidates remain because performance and fairness objectives compete.

### Interpretation

Under the primary minimum subgroup accuracy constraint of 0.60, threshold 0.654183 remains a defensible performance-oriented choice.

Threshold 0.80 offers smaller measured fairness gaps, but its substantially lower Mean Group F1 illustrates the cost of prioritizing these objectives.

Pareto optimality indicates that no other feasible candidate is at least as good across every selected objective and strictly better in at least one. It does not establish that a model is fair, unbiased, or free from discrimination.

The minimum subgroup accuracy constraints are experimental evaluation requirements, not universal fairness standards.

### Methodological Notes and Limitations

- All optimization uses existing validation-only intersectional reports.
- The independent test set is never accessed.
- The same 11 eligible intersectional groups are evaluated across all thresholds.
- Mean Group F1 gives equal weight to each eligible subgroup rather than weighting by subgroup population.
- The 12 candidate thresholds form a discrete search space; the analysis does not establish a globally optimal continuous threshold.
- Demographic Parity Difference measures differences in predicted-default rates, not credit approval rates.
- Fairness metrics are descriptive and do not establish causal discrimination.
- The 0.50, 0.60, and 0.70 constraints are sensitivity-analysis settings.

### Generated Artifacts

**Implementation:**

- `src/neural_network_intersectional_threshold_optimization.py`

**Reports:**

- `reports/neural_network_intersectional_threshold_optimization.csv`
- `reports/neural_network_intersectional_threshold_optimization_summary.csv`

---

## Intersectional Fairness Robustness Across Random Seeds

### Objective

Evaluate whether neural network predictive performance and Gender × Age intersectional fairness measurements remain consistent when the same model architecture is retrained using different random seeds.

Unlike bootstrap-based sensitivity analysis, this experiment independently retrains the neural network five times while keeping the training and validation datasets fixed.

The independent test set remains untouched.

### Methodology

**Random seeds:**

- 42
- 21
- 100
- 2026
- 7

**Experimental configuration:**

| Parameter | Configuration |
|---|---|
| Model | Regularized neural network |
| Architecture | 256 → 128 → 64 → 1 |
| L2 regularization | 0.001 |
| Dropout | 0.0 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Maximum epochs | 20 |
| Batch size | 512 |
| Early stopping monitor | Validation AUC |
| Early stopping patience | 3 |
| Class weighting | Balanced, calculated from training labels |
| Classification threshold | 0.654183 |
| Random seeds | 5 |
| Training applicants | 196,806 |
| Validation applicants | 49,202 |
| Input features | 254 |
| Independent test set | Not accessed |

**Data preparation:**

- Reproduces the existing stratified training and validation split.
- Fits preprocessing exclusively on training data.
- Applies the fitted preprocessing pipeline to validation data.
- Calculates class weights using training labels only.
- Keeps the same training and validation applicants across all five runs.
- Uses different TensorFlow random seeds for model initialization and training randomness.

**Fairness evaluation:**

The analysis evaluates 12 Gender × Age intersectional groups using the existing eligibility requirements:

- Minimum group size: 100 applicants.
- Minimum actual positive support: 20.
- Minimum actual negative support: 20.

Eleven groups satisfy all eligibility requirements. The M_65+ group is excluded from aggregate fairness comparisons because its actual positive support is below 20.

The validation set contains 32,464 female applicants, 16,737 male applicants, and one XNA applicant. The XNA applicant is not included in the F/M intersectional groups.

Therefore:

- Total validation applicants: 49,202.
- Applicants represented in F/M intersectional groups: 49,201.
- Applicants in the 11 eligible groups: 48,951.
- Eligible groups: 11.
- Excluded groups: 1.

### Model Performance Across Five Seeds

| Seed | Accuracy | Precision | Recall | F1 Score | ROC-AUC | Average Precision |
|---:|---:|---:|---:|---:|---:|---:|
| 42 | 0.8408 | 0.2356 | 0.4330 | 0.3051 | 0.7484 | 0.2237 |
| 21 | 0.8444 | 0.2395 | 0.4262 | 0.3067 | 0.7483 | 0.2241 |
| 100 | 0.8383 | 0.2312 | 0.4315 | 0.3011 | 0.7487 | 0.2228 |
| 2026 | 0.8426 | 0.2353 | 0.4220 | 0.3021 | 0.7485 | 0.2243 |
| 7 | 0.8442 | 0.2385 | 0.4242 | 0.3054 | 0.7483 | 0.2218 |

### Performance Stability Summary

| Metric | Mean | Standard Deviation | Range |
|---|---:|---:|---:|
| Accuracy | 0.8421 | 0.0026 | 0.0062 |
| Precision | 0.2360 | 0.0033 | 0.0083 |
| Recall | 0.4274 | 0.0047 | 0.0111 |
| F1 Score | 0.3041 | 0.0024 | 0.0056 |
| ROC-AUC | 0.7484 | 0.0002 | 0.0005 |
| Average Precision | 0.2233 | 0.0010 | 0.0026 |

### Intersectional Fairness Stability

All five runs use the same classification threshold of 0.654183 and the same 11 eligible intersectional groups.

| Fairness Metric | Mean | Standard Deviation | Range |
|---|---:|---:|---:|
| Demographic Parity Difference | 0.4325 | 0.0046 | 0.0098 |
| Demographic Parity Ratio | 0.0316 | 0.0041 | 0.0093 |
| Equal Opportunity Difference | 0.7066 | 0.0097 | 0.0194 |
| False Positive Rate Difference | 0.3957 | 0.0058 | 0.0135 |
| Equalized Odds Difference | 0.7066 | 0.0097 | 0.0194 |
| Mean Group Accuracy | 0.8197 | 0.0031 | 0.0069 |
| Mean Group F1 | 0.2761 | 0.0025 | 0.0065 |

### Key Findings

1. **Strong ROC-AUC stability:** ROC-AUC has a mean of 0.7484 and a standard deviation of approximately 0.0002 across five independently trained models.
2. **Consistent predictive performance:** The F1-score ranges from 0.3011 to 0.3067, indicating relatively small variation across random seeds.
3. **Stable fairness measurements:** Equal Opportunity Difference ranges from approximately 0.6969 to 0.7163 across the five runs.
4. **Persistent demographic disparities:** Demographic Parity Difference averages 0.4325, while Equalized Odds Difference averages 0.7066. These substantial gaps remain present across all five runs.
5. **Consistent subgroup eligibility:** All five runs retain the same 11 eligible groups and the same excluded M_65+ group.
6. **Limited seed sensitivity:** The observed performance and fairness metrics vary only modestly across the five random seeds.

### Interpretation

The results indicate that the selected neural network's predictive performance is relatively stable across the five tested random seeds.

The intersectional fairness measurements are also relatively stable. However, stability does not imply fairness.

The consistently large Demographic Parity and Equalized Odds differences indicate that substantial disparities remain across the evaluated Gender × Age groups, regardless of the random seed used for model training.

These findings suggest that the observed intersectional disparities are not merely an artifact of one particular model initialization.

This experiment evaluates robustness to training randomness under a fixed data split and classification threshold. It does not establish fairness, eliminate bias, or demonstrate generalization to unseen populations.

### Methodological Notes and Limitations

- All five models use the same training and validation split.
- Only the random seed changes between training runs.
- The selected classification threshold of 0.654183 is fixed across all five runs for comparability. It was selected in earlier validation-based analysis.
- Consequently, these results are validation-based robustness measurements, not independent estimates of generalization performance.
- The independent test set is never accessed.
- The five random seeds provide a limited descriptive assessment of training variability, not a statistical guarantee across all possible random initializations.
- The XNA applicant is excluded rather than assigned to either the female or male category.
- M_65+ is retained in group-level reporting but excluded from aggregate fairness comparisons because its actual positive support is below the eligibility requirement.
- Demographic Parity Difference measures differences in predicted-default rates, not credit approval rates.
- Fairness metrics are descriptive and do not establish causal discrimination.
- Stable fairness gaps should not be interpreted as evidence that the model is fair.

### Visualizations

**Model performance stability**

![Performance stability](reports/figures/neural_network_intersectional_seed_performance_stability.png)

**Intersectional fairness stability**

![Fairness stability](reports/figures/neural_network_intersectional_seed_fairness_stability.png)

**Metric variability across random seeds**

![Metric variability](reports/figures/neural_network_intersectional_seed_metric_variability.png)

### Generated Artifacts

**Implementation:**

- `src/neural_network_intersectional_model_seed_stability.py`
- `src/neural_network_intersectional_model_seed_stability_visualization.py`

**Reports:**

- `reports/neural_network_intersectional_seed_performance.csv`
- `reports/neural_network_intersectional_seed_group_metrics.csv`
- `reports/neural_network_intersectional_seed_fairness.csv`
- `reports/neural_network_intersectional_seed_stability_summary.csv`

**Visualizations:**

- `reports/figures/neural_network_intersectional_seed_performance_stability.png`
- `reports/figures/neural_network_intersectional_seed_fairness_stability.png`
- `reports/figures/neural_network_intersectional_seed_metric_variability.png`

---

## Contribution 20: Intersectional Fairness Error Analysis and Error Burden

This experiment extends the neural network's intersectional fairness evaluation by examining classification errors across Gender × Age groups.

Rather than evaluating fairness metrics alone, this analysis investigates how false-positive and false-negative errors are distributed across demographic intersections.

### Methodology

- Uses the saved validation predictions from the selected regularized neural network.
- Matches validation applicants with their original demographic attributes.
- Groups applicants by gender and age.
- Uses the existing classification threshold of 0.654183.
- Calculates True Negatives, False Positives, False Negatives and True Positives.
- Evaluates False Positive Rate, False Negative Rate, False Discovery Rate and False Omission Rate.
- Measures the contribution of each group to the total false-positive, false-negative and overall error burden.

Group eligibility requirements:

- Minimum group size: 100 applicants.
- Minimum actual default support: 20 applicants.
- Minimum actual non-default support: 20 applicants.

Eleven groups are eligible for comparison. M_65+ is excluded from aggregate comparisons because its actual default support is below 20.

The single XNA applicant is excluded from the primary F/M intersectional analysis.

### Key Findings

Across the 11 eligible groups:

- False positives: 5,578.
- False negatives: 2,243.
- Total classification errors: 7,821.

**Largest false-positive burdens:**

- M_25-34: 1,079 false positives (19.34%).
- F_25-34: 1,038 false positives (18.61%).
- M_35-44: 803 false positives (14.40%).

**Largest false-negative burdens:**

- F_35-44: 441 false negatives (19.66%).
- F_45-54: 315 false negatives (14.04%).
- F_25-34: 310 false negatives (13.82%).

**Largest overall error burdens:**

- F_25-34: 1,348 errors (17.24%).
- M_25-34: 1,326 errors (16.95%).
- F_35-44: 1,218 errors (15.57%).

### Interpretation

The distribution of classification errors varies across demographic intersections.

Some groups contribute more false positives, while others contribute more false negatives. This distinction is important because the two error types represent different prediction outcomes.

These findings identify where classification errors are concentrated. They do not establish the causes of those disparities or demonstrate discriminatory intent.

### Methodological Notes and Limitations

- The analysis uses validation predictions only.
- The selected classification threshold remains fixed at 0.654183.
- The independent test set is not accessed.
- XNA is excluded from the primary F/M comparison.
- Groups failing minimum support requirements are retained in reporting but excluded from eligible comparisons.
- Error counts depend on the selected classification threshold.
- Error burden and error rates are descriptive measurements, not causal evidence of discrimination.

### Generated Artifacts

**Implementation:**

- `src/neural_network_intersectional_error_analysis.py`
- `src/neural_network_intersectional_error_burden.py`

**Reports:**

- `reports/neural_network_intersectional_error_analysis.csv`
- `reports/neural_network_intersectional_error_analysis_audit.csv`
- `reports/neural_network_intersectional_error_burden.csv`

---

## Contribution 21: Intersectional Prediction Confidence and High-Confidence Error Analysis

This experiment investigates how confidently the selected neural network makes correct and incorrect predictions across Gender × Age groups.

The objective is to identify demographic intersections where the model assigns relatively high probability to an incorrect predicted class.

### Methodology

The analysis uses the saved validation predictions and defines prediction confidence as the probability assigned to the predicted class:

\[
Confidence =
\begin{cases}
p, & \text{if predicted class}=1\\
1-p, & \text{if predicted class}=0
\end{cases}
\]

Where \(p\) represents the predicted probability of default.

The experiment evaluates:

- Mean and median prediction confidence.
- Mean confidence of correct predictions.
- Mean and median confidence of incorrect predictions.
- False-positive confidence.
- False-negative confidence.
- High-confidence errors at thresholds of 80%, 90% and 95%.
- High-confidence false positives and false negatives.
- Confidence differences across Gender × Age groups.

The analysis retains the existing group eligibility requirements:

- Minimum group size: 100 applicants.
- Minimum actual default support: 20 applicants.
- Minimum actual non-default support: 20 applicants.

Eleven groups are eligible for comparison. M_65+ remains in the report but is excluded from eligible comparisons.

### Key Findings

Across the 11 eligible groups:

| Confidence threshold | High-confidence errors |
|---|---:|
| ≥80% | 1,057 |
| ≥90% | 37 |
| ≥95% | 2 |

**Subgroup findings:**

1. M_Under25 has the highest mean confidence among incorrect predictions, approximately 0.7300.
2. M_Under25 has 93 incorrect predictions with confidence of at least 80%.
3. M_25-34 has the largest number of high-confidence errors at the 80% threshold, with 211.
4. Only 37 errors across eligible groups have confidence of at least 90%.
5. Only two errors across eligible groups have confidence of at least 95%.

These findings indicate that the frequency and confidence of incorrect predictions vary across demographic intersections.

### Interpretation

High-confidence errors deserve attention because they represent incorrect predictions for which the model assigns a relatively strong probability to its predicted class.

The M_Under25 group has the highest mean confidence among incorrect predictions, while M_25-34 contributes the largest number of errors at the 80% threshold.

These are different measurements: one describes average confidence among errors, while the other describes the number of high-confidence errors.

Prediction confidence should not be interpreted as proof of prediction reliability. A high-confidence prediction can still be incorrect.

### Methodological Notes and Limitations

- Only saved validation predictions are used.
- The original predicted classes are retained.
- The independent test set is not accessed.
- The existing Gender × Age grouping and eligibility rules are reused.
- XNA is excluded from the primary F/M comparison.
- The confidence thresholds of 80%, 90% and 95% are descriptive analysis thresholds.
- Prediction confidence is not equivalent to calibration, epistemic uncertainty or guaranteed reliability.
- The analysis does not establish the causes of subgroup differences.
- The results are descriptive and do not establish causal discrimination or fairness.

### Generated Artifacts

**Implementation:**

- `src/neural_network_intersectional_prediction_confidence.py`

**Reports:**

- `reports/neural_network_intersectional_prediction_confidence.csv`
- `reports/neural_network_intersectional_prediction_confidence_audit.csv`

---

## Contribution 22: Intersectional Prediction Calibration and Reliability Analysis

This experiment evaluates whether the selected neural network's predicted default probabilities align with observed default rates across Gender × Age groups.

The objective is to investigate probability calibration at both the overall validation-population level and the intersectional subgroup level.

### Methodology

The analysis uses the saved validation predictions and evaluates the following calibration metrics:

- Brier Score.
- Mean predicted probability.
- Observed default rate.
- Calibration Gap.
- Expected Calibration Error (ECE).
- Maximum Calibration Error (MCE).

Calibration Gap is defined as:

\[
Calibration\ Gap =
Mean\ Predicted\ Probability
-
Observed\ Default\ Rate
\]

A positive calibration gap indicates that predicted default probabilities exceed the observed default rate on average.

The Brier Score measures the mean squared difference between predicted probabilities and actual binary outcomes:

\[
Brier\ Score =
\frac{1}{N}
\sum_{i=1}^{N}(p_i-y_i)^2
\]

Where:

- \(p_i\) represents the predicted probability of default.
- \(y_i\) represents the actual binary outcome.
- \(N\) represents the number of applicants.

The reliability analysis uses ten fixed-width probability bins:

- 0.0–0.1
- 0.1–0.2
- 0.2–0.3
- 0.3–0.4
- 0.4–0.5
- 0.5–0.6
- 0.6–0.7
- 0.7–0.8
- 0.8–0.9
- 0.9–1.0

Expected Calibration Error is calculated as the weighted average of the absolute differences between mean predicted probabilities and observed default rates across non-empty bins.

Maximum Calibration Error represents the largest absolute calibration gap across non-empty bins.

The analysis also evaluates calibration separately for the overall validation population and each eligible Gender × Age intersection.

The existing group eligibility requirements are retained:

- Minimum group size: 100 applicants.
- Minimum actual default support: 20 applicants.
- Minimum actual non-default support: 20 applicants.

Eleven intersectional groups are eligible for calibration analysis. M_65+ remains in the audit report but is excluded from eligible comparisons because it has only nine actual default cases.

### Key Findings

The overall validation population contains 49,202 applicants.

| Metric | Overall result |
|---|---:|
| Brier Score | 0.193155 |
| Mean Predicted Probability | 0.404250 |
| Observed Default Rate | 0.080728 |
| Calibration Gap | +0.323522 |
| Expected Calibration Error | 0.323522 |
| Maximum Calibration Error | 0.512188 |

The overall reliability analysis shows substantial overprediction across all ten probability bins.

**Selected subgroup findings:**

1. M_Under25 has the highest calibration gap at approximately 0.489845.
2. F_65+ has the lowest calibration gap at approximately 0.224096.
3. M_Under25 has the highest Brier Score at approximately 0.345975.
4. F_65+ has the lowest Brier Score at approximately 0.093226.
5. The overall observed default rate is approximately 8.07%, while the mean predicted default probability is approximately 40.43%.

### Reliability Analysis

Selected overall probability-bin results:

| Probability Bin | Mean Predicted Probability | Observed Default Rate |
|---|---:|---:|
| 0.0–0.1 | 0.076303 | 0.013231 |
| 0.5–0.6 | 0.550606 | 0.095428 |
| 0.7–0.8 | 0.746041 | 0.233853 |
| 0.9–1.0 | 0.915271 | 0.500000 |

The observed default rate increases across higher probability bins, indicating that the model retains some ability to rank applicants by predicted risk.

However, the predicted probabilities substantially exceed the corresponding observed default rates in every overall probability bin.

### Interpretation

The results indicate substantial probability overprediction in the validation population.

The overall mean predicted probability is approximately 40.43%, compared with an observed default rate of approximately 8.07%.

The subgroup analysis also reveals differences in calibration quality across Gender × Age intersections.

M_Under25 has the largest average calibration gap, whereas F_65+ has the smallest average calibration gap among eligible groups.

These differences are descriptive and should not be interpreted as evidence of causal demographic effects.

The Brier Score and calibration metrics measure different aspects of probabilistic prediction quality. A lower Brier Score does not necessarily imply a smaller calibration gap.

### Methodological Notes and Limitations

- Only saved validation predictions are used.
- Actual validation labels are obtained from the saved prediction file.
- Demographic information is restricted to applicant ID, gender and date of birth.
- The source TARGET column is not loaded by this analysis.
- The independent test set is not accessed.
- No model retraining or probability recalibration is performed.
- No classification threshold is optimized.
- The existing Gender × Age grouping and eligibility rules are reused.
- XNA is excluded from the primary F/M intersectional comparison.
- Ten fixed-width probability bins are used for reliability analysis.
- ECE and MCE depend on the selected binning strategy.
- MCE can be sensitive to bins containing relatively few applicants.
- The analysis evaluates probability calibration, not epistemic uncertainty.
- The results are descriptive and do not establish causal discrimination or fairness.

### Generated Artifacts

**Implementation:**

- `src/neural_network_intersectional_calibration.py`

**Reports:**

- `reports/neural_network_intersectional_calibration.csv`
- `reports/neural_network_intersectional_calibration_reliability.csv`
- `reports/neural_network_intersectional_calibration_audit.csv`

---

## Contribution 23: Intersectional Calibration Uncertainty Analysis

### Objective

This analysis evaluates the statistical uncertainty of neural network probability calibration metrics across the overall validation population and eligible Gender × Age intersectional groups.

Applicant-level bootstrap resampling is used to estimate 95% confidence intervals for calibration-related metrics.

The purpose is to assess how much the estimated calibration metrics vary under repeated resampling of the available validation applicants.

### Methodology

The analysis uses:

- Saved neural network validation predictions.
- Validation applicant IDs.
- Actual validation labels from the saved prediction file.
- Gender and date-of-birth demographic information.
- Applicant-level bootstrap resampling with replacement.

The following metrics are evaluated:

1. **Brier Score:** Measures the mean squared error of predicted probabilities.
2. **Mean Predicted Probability:** Average predicted probability of default.
3. **Observed Default Rate:** Actual proportion of applicants with recorded payment difficulties.
4. **Calibration Gap:** Difference between mean predicted probability and observed default rate.
5. **Expected Calibration Error (ECE):** Weighted average of absolute differences between mean predicted probabilities and observed default rates across non-empty probability bins.

For each metric, the analysis calculates:

- Original point estimate.
- Lower 95% bootstrap confidence bound.
- Upper 95% bootstrap confidence bound.
- Confidence interval width.

### Bootstrap Configuration

| Configuration | Value |
|---|---:|
| Bootstrap repetitions | 500 |
| Confidence level | 95% |
| Random seed | 42 |
| Resampling method | Applicant-level sampling with replacement |
| Confidence interval method | Percentile bootstrap |
| Overall validation applicants | 49,202 |
| Eligible intersectional groups | 11 |
| Total analyzed populations | 12 |

Bootstrap samples are generated separately within each analyzed population.

The overall validation population and each eligible intersectional group are evaluated independently.

The existing intersectional eligibility requirements are retained:

- Minimum group size: 100 applicants.
- Minimum actual default support: 20 applicants.
- Minimum actual non-default support: 20 applicants.

M_65+ is excluded because it contains only nine actual default cases.

### Overall Bootstrap Results

| Metric | Point Estimate | 95% CI Lower | 95% CI Upper | CI Width |
|---|---:|---:|---:|---:|
| Brier Score | 0.193155 | 0.191715 | 0.194750 | 0.003035 |
| Mean Predicted Probability | 0.404250 | 0.402575 | 0.405951 | 0.003376 |
| Observed Default Rate | 0.080728 | 0.078249 | 0.083250 | 0.005001 |
| Calibration Gap | 0.323522 | 0.320780 | 0.326369 | 0.005590 |
| Expected Calibration Error | 0.323522 | 0.320780 | 0.326369 | 0.005590 |

The overall calibration gap has a 95% bootstrap confidence interval of [0.320780, 0.326369].

The entire interval is above zero, indicating that the positive calibration gap remains present across the bootstrap resamples.

The overall mean predicted probability is approximately 40.43%, compared with an observed default rate of approximately 8.07%.

### Intersectional Uncertainty Findings

**Calibration Gap:**

| Intersectional Group | Applicant Count | Point Estimate | 95% CI Lower | 95% CI Upper | CI Width |
|---|---:|---:|---:|---:|---:|
| M_Under25 | 906 | 0.489845 | 0.466909 | 0.510631 | 0.043722 |
| F_Under25 | 1,041 | 0.412387 | 0.391645 | 0.430768 | 0.039123 |
| F_65+ | 1,007 | 0.224096 | 0.211071 | 0.236797 | 0.025727 |
| M_55-64 | 2,263 | 0.307239 | 0.296078 | 0.319408 | 0.023330 |
| M_45-54 | 3,563 | 0.337604 | 0.327044 | 0.346827 | 0.019783 |
| M_25-34 | 4,733 | 0.391726 | 0.382506 | 0.402081 | 0.019575 |
| M_35-44 | 5,022 | 0.351904 | 0.343069 | 0.360322 | 0.017253 |
| F_25-34 | 6,725 | 0.357861 | 0.349778 | 0.365629 | 0.015851 |
| F_35-44 | 8,493 | 0.299379 | 0.293139 | 0.305878 | 0.012740 |
| F_45-54 | 7,798 | 0.294916 | 0.288375 | 0.300195 | 0.011820 |
| F_55-64 | 7,400 | 0.267841 | 0.262001 | 0.273460 | 0.011458 |

**Key observations:**

1. M_Under25 has the widest calibration-gap confidence interval, with a width of 0.043722.
2. F_Under25 has the second-widest interval, with a width of 0.039123.
3. F_55-64 has the narrowest calibration-gap interval among eligible intersectional groups, with a width of 0.011458.
4. The overall population has a narrower interval than every individual intersectional group.
5. Smaller intersectional populations generally show wider bootstrap intervals in this analysis.

**Brier Score uncertainty:**

- M_Under25 has the widest Brier Score confidence interval, with a width of 0.029619.
- F_Under25 follows with a width of 0.022267.
- F_55-64 has the narrowest Brier Score interval among eligible intersectional groups, with a width of 0.005873.

Expected Calibration Error also shows wider intervals for smaller groups, with M_Under25 having the widest interval at 0.043722.

### Interpretation

The bootstrap analysis provides additional information about the uncertainty surrounding the intersectional calibration estimates.

The overall calibration-gap interval is relatively narrow, while smaller intersectional populations have wider intervals.

M_Under25 has the widest intervals for calibration gap, Brier Score, and Expected Calibration Error. This indicates comparatively greater sampling variability in its estimated calibration metrics.

The results also show that uncertainty should be considered when interpreting differences between intersectional groups. A difference between two point estimates alone does not establish a statistically meaningful difference.

The confidence intervals describe sampling uncertainty under the specified bootstrap procedure. They do not establish causal demographic effects or guarantee generalization to other populations.

### Methodological Notes and Limitations

- Only saved validation predictions are used.
- Bootstrap resampling is performed at the applicant level with replacement.
- Each analyzed population uses 500 bootstrap repetitions.
- A fixed random seed of 42 is used for reproducibility.
- Percentile-based 95% confidence intervals are reported.
- The original point estimates are calculated from the corresponding unresampled populations.
- Demographic information is restricted to applicant ID, gender, and date of birth.
- The source TARGET column is not loaded by this analysis.
- The independent test set is not accessed.
- No model retraining or probability recalibration is performed.
- No classification threshold is optimized.
- Existing Gender × Age grouping and eligibility rules are retained.
- XNA is excluded from the primary F/M intersectional comparison.
- M_65+ is excluded because of insufficient actual default support.
- Bootstrap intervals quantify sampling variability conditional on the saved validation predictions.
- They do not capture uncertainty arising from model training, model selection, or changes in the training dataset.
- The analysis does not establish causal discrimination or fairness.
- The results should not be interpreted as evidence of statistically significant differences between groups without an appropriate direct comparison procedure.

### Generated Artifacts

**Implementation:**

- `src/neural_network_intersectional_calibration_uncertainty.py`

**Reports:**

- `reports/neural_network_intersectional_calibration_uncertainty.csv`
- `reports/neural_network_intersectional_calibration_uncertainty_audit.csv`

---

## Contribution 24: Intersectional Calibration Bootstrap Seed Stability Analysis

### Objective

This analysis evaluates the sensitivity of intersectional calibration bootstrap confidence intervals to random seed selection.

The objective is to determine whether confidence interval endpoints and widths remain consistent when the same applicant-level bootstrap procedure is repeated using different random seeds.

This is a Monte Carlo sensitivity analysis conditional on the saved validation predictions. It does not measure model-training uncertainty or replace the bootstrap sampling uncertainty analysis in Contribution 23.

### Methodology

The analysis reuses:

- Saved neural network validation predictions.
- Validation applicant IDs.
- Gender and date-of-birth demographic information.
- Existing Gender × Age intersectional grouping.
- Existing group eligibility criteria.
- Bootstrap metric calculations from Contribution 23.

Five independent random seeds are evaluated:

- 21
- 42
- 100
- 2026
- 500

For each seed, 500 applicant-level bootstrap repetitions are performed independently within each analyzed population.

The following five metrics are evaluated:

1. Brier Score.
2. Mean Predicted Probability.
3. Observed Default Rate.
4. Calibration Gap.
5. Expected Calibration Error (ECE).

For each seed and population, the analysis calculates percentile-based 95% bootstrap confidence intervals.

The stability summary includes:

- Original point estimate.
- Number of random seeds.
- Mean lower confidence interval endpoint.
- Standard deviation of lower endpoints.
- Minimum and maximum lower endpoints.
- Mean upper confidence interval endpoint.
- Standard deviation of upper endpoints.
- Minimum and maximum upper endpoints.
- Mean confidence interval width.
- Standard deviation of confidence interval widths.
- Minimum and maximum confidence interval widths.
- Confidence interval width range.
- Mean bootstrap standard error.

### Experimental Configuration

| Configuration | Value |
|---|---:|
| Random seeds | 5 |
| Seeds | 21, 42, 100, 2026, 500 |
| Bootstrap repetitions per seed | 500 |
| Total bootstrap repetitions | 12,500 |
| Confidence level | 95% |
| Confidence interval method | Percentile bootstrap |
| Metrics | 5 |
| Eligible intersectional groups | 11 |
| Overall population | 1 |
| Total analyzed populations | 12 |
| Detailed result rows | 300 |
| Summary result rows | 60 |

The same population definitions and eligibility criteria from the previous intersectional analyses are retained.

M_65+ remains excluded because it has only nine actual default cases, below the minimum required support of 20.

### Reproducibility Validation

Seed 42 is used as a reproduction check against Contribution 23.

The confidence interval estimates generated with seed 42 reproduce the original Contribution 23 results within an absolute numerical tolerance of 1e-8.

This confirms that the shared bootstrap calculation and random-number generation methodology remain consistent with the previous uncertainty analysis.

### Overall Calibration Gap Stability

| Measurement | Result |
|---|---:|
| Point Estimate | 0.323522 |
| Mean CI Lower | 0.320888 |
| Mean CI Upper | 0.326240 |
| Standard Deviation of Lower Endpoints | 0.000208 |
| Standard Deviation of Upper Endpoints | 0.000210 |
| Mean CI Width | 0.005351 |
| CI Width Range | 0.000749 |

The overall calibration-gap confidence interval shows relatively low variation across the five random seeds.

The confidence interval width range of 0.000749 indicates that the difference between the widest and narrowest interval is small for the overall validation population.

### Intersectional Calibration Gap Seed Stability

The following table summarizes confidence interval width variability across the five seeds.

| Intersectional Group | Applicants | Point Estimate | Mean CI Width | CI Width Range |
|---|---:|---:|---:|---:|
| M_55-64 | 2,263 | 0.307239 | 0.022889 | 0.004397 |
| F_65+ | 1,007 | 0.224096 | 0.025511 | 0.004284 |
| F_Under25 | 1,041 | 0.412387 | 0.040223 | 0.003274 |
| M_Under25 | 906 | 0.489845 | 0.043285 | 0.002495 |
| M_35-44 | 5,022 | 0.351904 | 0.017143 | 0.002333 |
| M_25-34 | 4,733 | 0.391726 | 0.019370 | 0.001731 |
| F_25-34 | 6,725 | 0.357861 | 0.015064 | 0.001614 |
| F_45-54 | 7,798 | 0.294916 | 0.011706 | 0.001297 |
| F_55-64 | 7,400 | 0.267841 | 0.011163 | 0.001135 |
| M_45-54 | 3,563 | 0.337604 | 0.020306 | 0.000844 |
| Overall | 49,202 | 0.323522 | 0.005351 | 0.000749 |
| F_35-44 | 8,493 | 0.299379 | 0.012534 | 0.000667 |

### Key Findings

1. **Overall stability:** The overall calibration-gap confidence interval has a width range of only 0.000749 across the five seeds.

2. **Highest width variation:** M_55-64 has the largest confidence interval width range at 0.004397.

3. **Second-highest variation:** F_65+ has a width range of 0.004284.

4. **Widest average interval:** M_Under25 has the largest mean calibration-gap confidence interval width at 0.043285.

5. **Small-group variability:** F_Under25 and M_Under25 also have relatively high mean confidence interval widths.

6. **Lower variation:** F_35-44 has the smallest confidence interval width range at 0.000667.

These findings show that confidence interval width and seed sensitivity are different properties. A population can have a wide average interval without having the largest variation in interval width across random seeds.

### Interpretation

The overall calibration-gap estimate is relatively insensitive to the five tested bootstrap random seeds.

Some intersectional groups show greater Monte Carlo variation in their confidence interval widths, particularly M_55-64 and F_65+.

The results also demonstrate why confidence interval width should not be interpreted as the same quantity as seed sensitivity.

- Mean CI Width describes the average uncertainty interval size across seeds.
- CI Width Range measures the difference between the widest and narrowest intervals across seeds.
- Standard deviations of CI endpoints describe how much the estimated interval boundaries vary across seeds.

The results provide evidence about reproducibility under the selected bootstrap configuration, but five seeds are not sufficient to establish universal random-seed stability.

### Methodological Notes and Limitations

- Only saved validation predictions are used.
- Demographic information is restricted to applicant ID, gender, and date of birth.
- The source TARGET column is not loaded by this analysis.
- The independent test set is not accessed.
- No model retraining or probability recalibration is performed.
- No classification threshold is optimized.
- Five random seeds are evaluated.
- Each seed uses 500 bootstrap repetitions per analyzed population.
- Bootstrap resampling is performed at the applicant level with replacement.
- The original point estimates are calculated from the unresampled populations.
- Seed 42 is checked against Contribution 23 for reproducibility.
- Results are conditional on the saved validation predictions and the selected bootstrap procedure.
- The analysis measures Monte Carlo random-seed sensitivity, not model-training uncertainty.
- It does not establish causal demographic effects, discrimination, or fairness.
- A small confidence interval width range does not prove population-level or model-level stability.
- More seeds and bootstrap repetitions could provide a more comprehensive sensitivity assessment.

### Generated Artifacts

**Implementation:**

- `src/neural_network_intersectional_calibration_seed_stability.py`
- `src/neural_network_intersectional_calibration_seed_stability_visualization.py`

**Reports:**

- `reports/neural_network_intersectional_calibration_seed_stability.csv`
- `reports/neural_network_intersectional_calibration_seed_stability_summary.csv`
- `reports/neural_network_intersectional_calibration_seed_stability_audit.csv`

**Visualizations:**

- `reports/figures/neural_network_intersectional_calibration_mean_ci_width.png`
- `reports/figures/neural_network_intersectional_calibration_endpoint_variability.png`
- `reports/figures/neural_network_intersectional_calibration_ci_width_range.png`
## Contribution 25: Intersectional Calibration Robustness Analysis

This analysis evaluates whether intersectional calibration conclusions remain consistent under different equal-width reliability-bin configurations.

Four configurations are compared: 5, 10, 15, and 20 probability bins.

The analysis examines the sensitivity of Expected Calibration Error (ECE) and Maximum Calibration Error (MCE) while checking metrics that should remain independent of reliability-bin configuration.

Only saved neural network validation predictions are used. The independent test set is not accessed.

### Objectives

- Evaluate calibration metric sensitivity to the number of reliability bins.
- Compare ECE and MCE across four bin configurations.
- Verify that Brier Score and other bin-independent metrics remain unchanged.
- Examine how increasing the number of bins affects applicant counts within occupied bins.
- Identify extreme calibration errors associated with sparse reliability bins.

### Methodology

The analysis reuses:

- Saved neural network validation predictions.
- Applicant IDs and demographic information.
- Existing Gender × Age intersectional groups.
- Existing population eligibility criteria.
- The same validation-only analysis methodology used in previous contributions.

The four equal-width bin configurations are:

1. 5 bins.
2. 10 bins (baseline).
3. 15 bins.
4. 20 bins.

The following metrics are calculated for each population and configuration:

1. Brier Score.
2. Mean Predicted Probability.
3. Observed Default Rate.
4. Calibration Gap.
5. Expected Calibration Error (ECE).
6. Maximum Calibration Error (MCE).

ECE measures the weighted average absolute difference between predicted probabilities and observed default rates across occupied bins.

MCE measures the largest absolute calibration gap among occupied bins.

The analysis also records:

- Number of occupied bins.
- Number of empty bins.
- Mean occupied-bin applicant count.
- Minimum occupied-bin applicant count.
- Maximum occupied-bin applicant count.
- Absolute and relative changes in ECE and MCE compared with the 10-bin baseline.

### Experimental Configuration

| Configuration | Value |
|---|---:|
| Bin configurations | 5, 10, 15, 20 |
| Baseline configuration | 10 bins |
| Total analyzed populations | 12 |
| Eligible intersectional groups | 11 |
| Overall population | 1 |
| Calibration summary rows | 48 |
| Reliability records | 600 |
| Audit records | 15 |
| Minimum group size | 100 |
| Minimum actual default support | 20 |
| Minimum actual non-default support | 20 |

The same intersectional eligibility criteria from previous analyses are retained.

M_65+ remains excluded because it has only nine actual default cases, below the minimum required support of 20.

### Mean Calibration Metrics Across Populations

| Number of Bins | Mean ECE | Mean MCE | Mean Brier Score |
|---:|---:|---:|---:|
| 5 | 0.338193 | 0.543320 | 0.206937 |
| 10 | 0.338207 | 0.652930 | 0.206937 |
| 15 | 0.338207 | 0.644185 | 0.206937 |
| 20 | 0.338215 | 0.752344 | 0.206937 |

### Overall Population Results

| Metric | 5 Bins | 10 Bins | 15 Bins | 20 Bins |
|---|---:|---:|---:|---:|
| ECE | 0.323522 | 0.323522 | 0.323522 | 0.323522 |
| MCE | 0.509182 | 0.512188 | 0.621682 | 0.990233 |
| Brier Score | 0.193155 | 0.193155 | 0.193155 | 0.193155 |

### Key Findings

1. **ECE stability:** Mean ECE ranges from 0.338193 to 0.338215 across the four configurations. The difference between the highest and lowest mean ECE is only 0.000022.

2. **Overall ECE consistency:** Overall ECE remains 0.323522 across all four configurations.

3. **MCE sensitivity:** Mean MCE increases from 0.543320 with five bins to 0.752344 with 20 bins. The largest observed MCE is 0.990233.

4. **Brier Score invariance:** Mean Brier Score remains 0.206937 across all configurations because it is calculated directly from individual predicted probabilities and actual outcomes, independently of binning.

5. **Sparse reliability bins:** Increasing the number of bins reduces the median number of applicants per occupied bin across the analyzed populations.

### Occupied-Bin Population Distribution

| Number of Bins | Minimum Applicants | Median Applicants | Maximum Applicants |
|---:|---:|---:|---:|
| 5 | 1 | 752.5 | 16,546 |
| 10 | 1 | 339 | 8,771 |
| 15 | 1 | 272 | 6,272 |
| 20 | 1 | 198 | 4,898 |

These results demonstrate that finer binning produces smaller occupied-bin populations, making individual bin-level calibration estimates more sensitive to a small number of observations.

### Interpretation

ECE is highly stable across the four tested bin configurations. This suggests that the overall weighted calibration-error conclusions are not materially affected by the selected number of equal-width bins in this experiment.

MCE is considerably more sensitive to binning. With more bins, a small number of applicants can occupy an extreme probability interval and produce a large maximum calibration gap.

For example, some extreme bins contain only one or two applicants and have no observed defaults despite high mean predicted probabilities. Such observations can produce very high MCE values.

These sparse-bin estimates should not be interpreted as reliable population-level calibration conclusions.

The distinction between the metrics is important:

- **Brier Score:** Individual-level probability prediction error, independent of reliability binning.
- **ECE:** Weighted average calibration error across occupied bins.
- **MCE:** Largest calibration gap in any occupied bin, making it sensitive to sparse bins.
- **Calibration Gap:** Difference between overall mean predicted probability and observed default rate.

### Generated Visualizations

**ECE Stability Across Bin Configurations**

![Intersectional ECE robustness](reports/figures/neural_network_intersectional_calibration_robustness_ece.png)

**MCE Sensitivity Across Bin Configurations**

![Intersectional MCE robustness](reports/figures/neural_network_intersectional_calibration_robustness_mce.png)

**Applicant Distribution Across Occupied Bins**

![Occupied bin population distribution](reports/figures/neural_network_intersectional_calibration_robustness_bin_population.png)

### Methodological Notes and Limitations

- Only saved validation predictions are used.
- Demographic information is restricted to applicant ID, gender, and date of birth.
- The source TARGET column is not loaded by the analysis.
- The independent test set is not accessed.
- No model retraining is performed.
- No probability recalibration is performed.
- No classification threshold is optimized.
- The same intersectional populations and eligibility criteria are retained.
- Equal-width probability bins are used for all configurations.
- Empty reliability bins have no applicants and therefore have undefined bin-level calibration gaps.
- Brier Score, mean predicted probability, observed default rate, and overall calibration gap are independent of bin configuration.
- ECE and MCE are dependent on the selected binning procedure.
- Sparse bins can produce unstable maximum calibration-error estimates.
- The findings are conditional on the saved validation predictions and the selected binning configurations.
- This analysis does not establish causal demographic effects or prove fairness.

### Generated Artifacts

**Implementation:**

- `src/neural_network_intersectional_calibration_robustness.py`
- `src/neural_network_intersectional_calibration_robustness_visualization.py`

**Reports:**

- `reports/neural_network_intersectional_calibration_robustness.csv`
- `reports/neural_network_intersectional_calibration_robustness_reliability.csv`
- `reports/neural_network_intersectional_calibration_robustness_audit.csv`

**Visualizations:**

- `reports/figures/neural_network_intersectional_calibration_robustness_ece.png`
- `reports/figures/neural_network_intersectional_calibration_robustness_mce.png`
- `reports/figures/neural_network_intersectional_calibration_robustness_bin_population.png`

---

## Contribution 26: Intersectional Calibration Subgroup Ranking and Comparative Analysis

### Objective

This analysis evaluates and comparatively ranks the calibration performance of eligible gender-age intersectional subgroups using previously generated neural-network validation calibration results.

The objective is to identify differences in calibration performance across demographic subgroups and compare individual subgroup metrics against the overall validation population.

Four calibration-related metrics are independently ranked:

1. Brier Score
2. Expected Calibration Error (ECE)
3. Maximum Calibration Error (MCE)
4. Absolute Calibration Gap

A descriptive composite ranking is additionally calculated by averaging the four individual metric ranks.

### Data and Population

The analysis uses:

- Saved neural-network validation predictions.
- Existing intersectional calibration results.
- Gender and age-group demographic information.
- Previously established subgroup eligibility criteria.

**Validation population:** 49,202 applicants.

**Eligible intersectional subgroups:** 11.

**Independent test set:** Not accessed.

The overall population is used as a reference for subgroup comparisons and is not included in the subgroup ranking.

### Ranking Methodology

Each eligible subgroup receives an independent rank for each metric.

Lower metric values indicate better relative performance.

The ranking uses ascending order with average ranking for ties.

| Metric | Ranking Column | Interpretation |
|---|---|---|
| Brier Score | Brier_Rank | Lower individual-level probability prediction error |
| ECE | ECE_Rank | Lower weighted average calibration error |
| MCE | MCE_Rank | Lower maximum calibration error |
| Absolute Calibration Gap | Calibration_Gap_Rank | Smaller difference between mean predicted probability and observed default rate |

The mean rank is calculated as:

\[
MeanRank_i =
\frac{
R_{Brier,i}+
R_{ECE,i}+
R_{MCE,i}+
R_{Gap,i}
}{4}
\]

The composite rank is determined by ascending order of the mean rank.

This composite is a descriptive comparison rather than a formally validated fairness metric.

### Composite Subgroup Ranking Results

| Rank | Intersectional Group | Mean Rank | Composite Rank |
|---:|---|---:|---:|
| 1 | F_65+ | 2.75 | 1 |
| 2 | F_55-64 | 3.00 | 2 |
| 3 | M_45-54 | 4.75 | 3 |
| 4 | F_45-54 | 5.00 | 4 |
| 5 | F_35-44 | 5.50 | 5 |
| 6 | M_35-44 | 6.00 | 6.5 |
| 7 | M_55-64 | 6.00 | 6.5 |
| 8 | F_25-34 | 6.50 | 8 |
| 9 | M_25-34 | 7.75 | 9 |
| 10 | F_Under25 | 8.75 | 10 |
| 11 | M_Under25 | 10.00 | 11 |

### Best and Worst Relative Results

**Best composite-ranked subgroup: F_65+**

- Brier rank: 1
- ECE rank: 1
- MCE rank: 8
- Calibration gap rank: 1
- Mean rank: 2.75

**Worst composite-ranked subgroup: M_Under25**

- Brier rank: 11
- ECE rank: 11
- MCE rank: 7
- Calibration gap rank: 11
- Mean rank: 10.00

The subgroup rankings indicate that calibration performance varies across gender-age populations.

### Metric-wise Ranking Observations

- F_65+ achieves the best Brier Score, ECE, and Absolute Calibration Gap ranks.
- M_45-54 achieves the best MCE rank.
- F_45-54 receives the worst MCE rank despite ranking fourth in the composite comparison.
- M_35-44 and M_55-64 have the same mean rank but different metric-level ranking patterns.
- Brier Score, ECE, and Absolute Calibration Gap produce similar ranking patterns in this experiment.
- MCE produces a different ordering, demonstrating the influence of maximum bin-level calibration deviations.

### Overall Population Comparison

Each eligible subgroup is compared against the overall validation population using:

- Brier Score
- Expected Calibration Error
- Maximum Calibration Error
- Absolute Calibration Gap

The comparison report includes:

- Subgroup metric values.
- Overall population reference values.
- Absolute differences from overall metrics.
- Relative percentage differences where the reference value is non-zero.

A positive difference indicates that the subgroup metric is higher than the overall reference value. Since lower values are preferable for these metrics, a positive difference generally indicates worse relative performance.

### Generated Visualizations

**1. Composite Calibration Subgroup Ranking**

![Composite intersectional calibration ranking](reports/figures/neural_network_intersectional_calibration_composite_ranking.png)

**2. Metric-wise Subgroup Ranking Comparison**

![Metric-wise intersectional calibration ranking](reports/figures/neural_network_intersectional_calibration_metric_rankings.png)

**3. Subgroup Versus Overall Population Comparison**

![Intersectional calibration overall comparison](reports/figures/neural_network_intersectional_calibration_overall_comparison.png)

### Methodological Notes and Limitations

- Only saved validation predictions and existing validation calibration results are used.
- The independent test set is not accessed.
- No model retraining is performed.
- No probability recalibration is performed.
- No classification threshold is optimized.
- The existing subgroup eligibility criteria are retained.
- Only 11 eligible gender-age subgroups are included in the ranking.
- The overall population is used as a comparison reference, not as a subgroup ranking entry.
- Lower metric values are treated as better for all four ranking metrics.
- Brier Score measures individual-level probability prediction error and is not a pure calibration metric.
- ECE depends on the calibration binning procedure.
- MCE is particularly sensitive to sparse probability bins.
- The composite ranking assigns equal weight to four metric ranks and is not a validated fairness score.
- Differences in subgroup sample sizes and default support can affect the reliability of comparisons.
- Ranking does not establish statistical significance.
- These findings do not establish causal demographic effects or prove algorithmic fairness.
- Results are conditional on the saved validation predictions and the selected subgroup definitions.

### Generated Artifacts

**Implementation:**

- `src/neural_network_intersectional_calibration_ranking.py`
- `src/neural_network_intersectional_calibration_ranking_visualization.py`

**Reports:**

- `reports/neural_network_intersectional_calibration_ranking.csv`
- `reports/neural_network_intersectional_calibration_ranking_comparison.csv`
- `reports/neural_network_intersectional_calibration_ranking_audit.csv`

**Visualizations:**

- `reports/figures/neural_network_intersectional_calibration_composite_ranking.png`
- `reports/figures/neural_network_intersectional_calibration_metric_rankings.png`
- `reports/figures/neural_network_intersectional_calibration_overall_comparison.png`

## Contribution 27: Bootstrap-based Intersectional Subgroup Ranking Stability

### Objective

This analysis evaluates the stability and uncertainty of intersectional calibration subgroup rankings under repeated applicant-level bootstrap resampling.

The objective is to determine whether the relative calibration rankings observed in the original validation population remain consistent when applicants are resampled.

The analysis extends the previous intersectional calibration subgroup ranking by examining:

1. Bootstrap variability of individual calibration metric rankings.
2. Bootstrap variability of composite subgroup rankings.
3. Percentile-based uncertainty intervals for composite ranks.
4. Frequency of subgroups appearing among the best-ranked groups.
5. Stability of relative subgroup rankings across repeated resampling.

### Data and Population

The analysis uses:

- Saved neural-network validation predictions.
- Existing intersectional calibration subgroup definitions.
- Previously established subgroup eligibility criteria.
- Existing bootstrap ranking methodology.

**Validation population:** 49,202 applicants.

**Eligible intersectional subgroups:** 11.

**Bootstrap repetitions:** 500.

**Confidence level:** 95%.

**Independent test set:** Not accessed.

The same 11 eligible gender-age intersectional subgroups from Contribution 26 are retained.

### Bootstrap Methodology

Applicant-level bootstrap resampling is performed independently within each eligible subgroup.

For every bootstrap repetition:

1. Applicants are resampled with replacement within each subgroup.
2. Calibration metrics are recalculated using the resampled applicants.
3. Each subgroup receives a ranking for each calibration metric.
4. A mean rank is calculated from the four individual metric rankings.
5. Composite subgroup rankings are calculated across all 11 eligible groups.

The four ranking metrics are:

- Brier Score.
- Expected Calibration Error (ECE).
- Maximum Calibration Error (MCE).
- Absolute Calibration Gap.

Lower metric values indicate better relative calibration performance.

The composite mean rank is calculated as:

\[
MeanRank_i =
\frac{
R_{Brier,i}+
R_{ECE,i}+
R_{MCE,i}+
R_{Gap,i}
}{4}
\]

Subgroups are ranked in ascending order of their mean ranks, using average ranking for ties.

A total of 500 bootstrap repetitions produce:

- 5,500 subgroup-level bootstrap ranking records.
- 55 subgroup-metric summary records.

### Composite Ranking Stability

The bootstrap composite ranking distribution is summarized using:

- Original baseline rank.
- Bootstrap mean rank.
- Bootstrap median rank.
- Bootstrap rank standard deviation.
- 95% percentile confidence interval.
- Top-one frequency.
- Top-three frequency.
- Bottom-one frequency.
- Bottom-three frequency.

The percentile interval is calculated from the empirical distribution of bootstrap composite ranks.

### Composite Ranking Stability Results

| Intersectional Group | Baseline Rank | Bootstrap Mean Rank | Rank Std | 95% Percentile Interval | Top-3 Frequency |
|---|---:|---:|---:|---:|---:|
| F_55-64 | 2 | 1.401 | 0.484 | 1.0–2.5 | 99.6% |
| F_65+ | 1 | 1.658 | 0.438 | 1.0–2.5 | 100.0% |
| F_45-54 | 4 | 3.675 | 0.816 | 2.5–5.0 | 42.2% |
| M_45-54 | 3 | 4.257 | 1.132 | 3.0–7.0 | 23.0% |
| F_35-44 | 5 | 5.117 | 1.203 | 3.0–7.0 | 12.2% |
| M_55-64 | 6.5 | 5.734 | 1.225 | 3.0–7.0 | 9.4% |
| M_35-44 | 6.5 | 6.596 | 1.161 | 4.5–8.5 | 0.0% |
| F_25-34 | 8 | 7.671 | 0.844 | 5.5–9.5 | 0.0% |
| M_25-34 | 9 | 9.168 | 0.468 | 8.0–10.0 | 0.0% |
| F_Under25 | 10 | 9.724 | 0.476 | 8.5–10.0 | 0.0% |
| M_Under25 | 11 | 10.999 | 0.022 | 11.0–11.0 | 0.0% |

### Ranking Stability Observations

- F_55-64 has the lowest bootstrap mean composite rank of 1.401 and appears in the top three in 99.6% of repetitions.
- F_65+ maintains strong ranking stability, appearing in the top three in 100% of bootstrap repetitions.
- F_45-54 has a bootstrap mean rank of 3.675 and appears in the top three in 42.2% of repetitions.
- M_45-54 has a baseline rank of 3 but a bootstrap mean rank of 4.257, indicating that its original ranking is less stable under resampling.
- F_35-44 and M_55-64 show greater variability in their composite ranks than the leading subgroups.
- M_25-34 and F_Under25 generally remain in the lower-ranked portion of the composite ranking distribution.
- M_Under25 has a bootstrap mean rank of 10.999 and a rank standard deviation of approximately 0.022, indicating an extremely consistent bottom-ranked position in this experiment.

These findings describe ranking stability under the selected bootstrap procedure and do not establish statistically significant differences between subgroups.

### Metric-wise Ranking Stability

Bootstrap distributions are examined separately for:

1. Brier Score rank.
2. ECE rank.
3. MCE rank.
4. Absolute Calibration Gap rank.

Each eligible subgroup has 500 bootstrap rank observations for each metric.

The metric-wise distributions help identify whether subgroup rankings remain consistent across resampling and whether particular calibration metrics produce greater ranking variability.

MCE deserves particular attention because maximum bin-level calibration deviations can be sensitive to changes in calibration-bin population.

### Generated Visualizations

**1. Composite Calibration Ranking Stability**

Displays bootstrap mean composite ranks, 95% percentile intervals, and original baseline rankings.

![Bootstrap composite calibration ranking stability](reports/figures/neural_network_intersectional_calibration_composite_rank_stability.png)

**2. Top-Three Composite Ranking Frequency**

Shows how frequently each subgroup appears among the three highest-ranked subgroups across 500 bootstrap repetitions.

![Bootstrap top-three calibration ranking frequency](reports/figures/neural_network_intersectional_calibration_top_three_frequency.png)

**3. Metric-wise Bootstrap Ranking Stability**

Displays the bootstrap rank distributions for Brier Score, ECE, MCE, and Absolute Calibration Gap.

![Metric-wise bootstrap calibration ranking stability](reports/figures/neural_network_intersectional_calibration_metric_rank_stability.png)

### Methodological Notes and Limitations

- Only saved validation predictions are used.
- The independent test set is never accessed.
- No model retraining is performed.
- No probability recalibration is performed.
- No classification threshold is optimized.
- The existing 11 eligible intersectional subgroups are retained.
- Bootstrap sampling is performed independently within each subgroup.
- The analysis uses 500 bootstrap repetitions.
- Percentile intervals describe empirical bootstrap ranking variability and should not automatically be interpreted as formal hypothesis-testing confidence intervals.
- Bootstrap rankings are dependent on the selected validation population, subgroup definitions, and resampling procedure.
- Ranking stability does not establish statistical significance.
- Stable relative rankings do not imply that the underlying calibration performance is sufficiently good.
- The composite ranking assigns equal weight to four metric ranks and is a descriptive comparison, not a validated fairness metric.
- Differences in subgroup sample sizes and default support can affect ranking variability.
- These results do not establish causal demographic effects or prove algorithmic fairness.
- Findings are conditional on the saved validation predictions and the selected subgroup definitions.

### Generated Artifacts

**Implementation:**

- `src/neural_network_intersectional_calibration_ranking_stability.py`
- `src/neural_network_intersectional_calibration_ranking_stability_visualization.py`

**Reports:**

- `reports/neural_network_intersectional_calibration_ranking_stability.csv`
- `reports/neural_network_intersectional_calibration_ranking_stability_summary.csv`
- `reports/neural_network_intersectional_calibration_ranking_stability_audit.csv`

**Visualizations:**

- `reports/figures/neural_network_intersectional_calibration_composite_rank_stability.png`
- `reports/figures/neural_network_intersectional_calibration_top_three_frequency.png`
- `reports/figures/neural_network_intersectional_calibration_metric_rank_stability.png`

## Contribution 28: Pairwise Intersectional Subgroup Ranking Probability Analysis

### Objective

This analysis compares all eligible intersectional subgroups pairwise to quantify how frequently one subgroup achieves a better composite calibration rank than another across matched bootstrap repetitions.

The objective is to move beyond individual subgroup ranking stability and examine relative ranking outcomes between every possible pair of eligible groups.

### Methodology

- Uses the existing 5,500 bootstrap ranking records generated in Contribution 27.
- Retains all 11 eligible Gender × Age intersectional subgroups.
- Evaluates all 55 unique subgroup pairs.
- Uses 500 matched bootstrap repetitions for every pair.
- Compares composite ranks from the same bootstrap iteration to preserve paired resampling structure.
- A lower composite rank represents better relative calibration ranking.
- Records wins, losses, and ties for each pair.
- Calculates pairwise win, loss, and tie probabilities.
- Computes mean and median composite rank differences.
- Aggregates pairwise outcomes across the 10 opponents of each subgroup.

No model retraining, prediction regeneration, or independent test-set evaluation is performed.

### Pairwise Ranking Probability Results

The overall win probability represents the proportion of matched bootstrap comparisons in which a subgroup achieves a better composite rank than its opponent, averaged across its 10 opponents.

| Intersectional Group | Overall Win Probability | Overall Loss Probability | Overall Tie Probability |
|---|---:|---:|---:|
| F_55-64 | 94.56% | 2.58% | 2.86% |
| F_65+ | 92.02% | 5.18% | 2.80% |
| F_45-54 | 72.14% | 25.64% | 2.22% |
| M_45-54 | 65.76% | 30.90% | 3.34% |
| F_35-44 | 56.18% | 38.52% | 5.30% |
| M_55-64 | 49.82% | 44.50% | 5.68% |
| M_35-44 | 41.76% | 53.68% | 4.56% |
| F_25-34 | 32.24% | 65.66% | 2.10% |
| M_25-34 | 17.68% | 81.04% | 1.28% |
| F_Under25 | 12.18% | 86.66% | 1.16% |
| M_Under25 | 0.00% | 99.98% | 0.02% |

### Pairwise Ranking Observations

- F_55-64 achieves the highest overall pairwise win probability of 94.56%, indicating consistently better composite ranks than most other subgroups across matched bootstrap comparisons.
- F_65+ follows with a 92.02% overall win probability.
- F_45-54 and M_45-54 also show relatively strong pairwise ranking outcomes, with win probabilities of 72.14% and 65.76%, respectively.
- F_35-44 has a win probability above 50%, while M_55-64 has nearly balanced win and loss probabilities.
- M_25-34 and F_Under25 lose most pairwise comparisons.
- M_Under25 has a 99.98% loss probability, indicating an almost consistently lower-ranked position against the other eligible subgroups in this bootstrap experiment.

These probabilities describe relative ranking outcomes under the selected bootstrap procedure. They do not represent statistical significance, causal demographic effects, or proof of algorithmic fairness.

### Generated Visualizations

**1. Pairwise Subgroup Win Probability**

Displays each subgroup's overall probability of achieving a better composite rank against its opponents.

![Pairwise subgroup win probability](reports/figures/neural_network_intersectional_calibration_pairwise_win_probability.png)

**2. Pairwise Win Probability Heatmap**

Compares pairwise ranking outcomes across all 11 eligible intersectional subgroups. Each cell represents the probability that the row subgroup achieves a better composite rank than the column subgroup. Ties are split equally for heatmap presentation.

![Pairwise subgroup win probability heatmap](reports/figures/neural_network_intersectional_calibration_pairwise_win_heatmap.png)

**3. Pairwise Outcome Comparison**

Compares win, loss, and tie probabilities across the eligible intersectional subgroups.

![Pairwise subgroup outcome comparison](reports/figures/neural_network_intersectional_calibration_pairwise_outcome_comparison.png)

### Methodological Notes and Limitations

- Only the existing Contribution 27 bootstrap composite ranking results are used.
- The analysis contains 11 eligible intersectional subgroups and 55 unique pairs.
- Each pair is compared using 500 matched bootstrap iterations.
- The analysis produces 27,500 pairwise observations.
- The independent test set is never accessed.
- No model retraining or prediction regeneration is performed.
- No probability recalibration or classification threshold optimization is performed.
- Lower composite rank indicates better relative ranking.
- Pairwise comparisons preserve the matched bootstrap iteration between the two subgroups.
- Win, loss, and tie probabilities are descriptive bootstrap quantities, not hypothesis-testing results.
- Pairwise ranking outcomes depend on the validation population, subgroup eligibility criteria, and bootstrap procedure.
- The composite ranking remains a descriptive combination of four calibration metric ranks, not a validated fairness metric.
- Differences in subgroup sample sizes and default support may affect ranking stability.
- Better relative ranking does not necessarily imply acceptable absolute calibration performance.
- These findings do not establish causal relationships or prove algorithmic fairness.

### Audit Results

All 14 automated audit checks passed.

The audit verifies:

- Correct use of the Contribution 27 bootstrap ranking input.
- 5,500 source ranking records.
- 500 bootstrap repetitions.
- 11 eligible intersectional subgroups.
- 55 unique subgroup pairs.
- 27,500 matched pairwise observations.
- Consistency of win, loss, and tie counts.
- Valid probability ranges and probability sums.
- Correct 11-row subgroup summary.
- No access to the independent test set.

### Generated Artifacts

**Implementation:**

- `src/neural_network_intersectional_calibration_pairwise_ranking_probability.py`
- `src/neural_network_intersectional_calibration_pairwise_ranking_probability_visualization.py`

**Reports:**

- `reports/neural_network_intersectional_calibration_pairwise_probability.csv`
- `reports/neural_network_intersectional_calibration_pairwise_probability_summary.csv`
- `reports/neural_network_intersectional_calibration_pairwise_probability_audit.csv`

**Visualizations:**

- `reports/figures/neural_network_intersectional_calibration_pairwise_win_probability.png`
- `reports/figures/neural_network_intersectional_calibration_pairwise_win_heatmap.png`
- `reports/figures/neural_network_intersectional_calibration_pairwise_outcome_comparison.png`
## Contribution 29: Pairwise Intersectional Ranking Margin Distribution Analysis

### Objective

This analysis examines the magnitude and distribution of pairwise differences in bootstrap composite ranking positions across eligible intersectional demographic subgroups.

Unlike pairwise win probability analysis, this contribution quantifies the ranking margin between two subgroups and evaluates how consistently the relative ranking advantage is maintained across matched bootstrap iterations.

### Methodology

- Uses the existing Contribution 27 bootstrap composite ranking results.
- Includes 11 eligible intersectional subgroups.
- Evaluates all 55 unique subgroup pairs.
- Performs 500 matched bootstrap comparisons per pair.
- Produces 27,500 pairwise margin observations.
- Calculates mean, median, standard deviation, minimum, maximum, and quartile margins.
- Calculates positive, negative, and tied margin counts and probabilities.
- Uses validation-derived bootstrap rankings only.
- Does not access the independent test set.

### Pairwise Ranking Margin Definition

For each pair of subgroups A and B:

`Margin = Rank_B - Rank_A`

Interpretation:

- Positive margin: Group A has a better composite rank.
- Negative margin: Group B has a better composite rank.
- Zero margin: Both groups have the same composite rank.
- Larger absolute margins indicate greater separation between the two subgroup rankings.

### Mean Pairwise Ranking Margin Results

| Intersectional Group | Mean Margin |
|---|---:|
| F_55-64 | 5.0589 |
| F_65+ | 4.7762 |
| F_45-54 | 2.5575 |
| M_45-54 | 1.9173 |
| F_35-44 | 0.9713 |
| M_55-64 | 0.2926 |
| M_35-44 | -0.6556 |
| F_25-34 | -1.8381 |
| M_25-34 | -3.4848 |
| F_Under25 | -4.0964 |
| M_Under25 | -5.4989 |

These values summarize the average pairwise margin direction across each subgroup's comparisons. Positive values indicate a relative ranking advantage, while negative values indicate a relative disadvantage.

### Generated Visualizations

**1. Mean Pairwise Ranking Margin**

Displays the average ranking margin across subgroup pairs.

![Mean pairwise ranking margin](reports/figures/pairwise_ranking_margin_mean.png)

**2. Pairwise Ranking Margin Distribution**

Shows the distribution of ranking margins across the matched bootstrap comparisons.

![Pairwise ranking margin distribution](reports/figures/pairwise_ranking_margin_distribution.png)

**3. Pairwise Ranking Outcome Probabilities**

Displays the probabilities of positive, negative, and tied ranking margins.

![Pairwise ranking margin outcome probabilities](reports/figures/pairwise_ranking_margin_outcome_probabilities.png)

**4. Largest Pairwise Ranking Differences**

Highlights subgroup pairs with the largest observed ranking differences.

![Largest pairwise ranking differences](reports/figures/pairwise_ranking_margin_largest_differences.png)

### Methodological Notes and Limitations

- The analysis reuses existing bootstrap composite ranking results and does not retrain the neural network.
- All comparisons use matched bootstrap iterations.
- The analysis contains 11 eligible subgroups and 55 unique pairs.
- Each pair contains 500 bootstrap comparisons.
- The independent test set remains untouched.
- No prediction regeneration, probability recalibration, or threshold optimization is performed.
- Positive and negative margins describe relative ranking positions, not absolute model performance.
- Margin distributions depend on subgroup eligibility, validation population composition, and bootstrap sampling.
- A larger ranking margin does not establish statistical significance.
- The composite ranking is a descriptive combination of calibration metric ranks, not a validated fairness metric.
- These results do not establish causal demographic effects or prove algorithmic fairness.

### Audit Results

The analysis audit checks the expected subgroup pairs, bootstrap comparison counts, margin calculations, outcome counts, probability consistency, and validation-only data usage.

The audit output is stored in the pairwise margin audit CSV.

### Generated Artifacts

**Implementation:**

- `src/neural_network_intersectional_calibration_pairwise_ranking_margin.py`
- `src/neural_network_intersectional_calibration_pairwise_ranking_margin_visualization.py`

**Reports:**

- `reports/neural_network_intersectional_calibration_pairwise_margin.csv`
- `reports/neural_network_intersectional_calibration_pairwise_margin_summary.csv`
- `reports/neural_network_intersectional_calibration_pairwise_margin_audit.csv`

**Visualizations:**

- `reports/figures/pairwise_ranking_margin_mean.png`
- `reports/figures/pairwise_ranking_margin_distribution.png`
- `reports/figures/pairwise_ranking_margin_outcome_probabilities.png`
- `reports/figures/pairwise_ranking_margin_largest_differences.png`

## Neural Network Risk Prediction

A regularized feed-forward Neural Network was developed as an additional model experiment using the Home Credit Default Risk dataset.

The experiment used:

- L2 regularization: 0.001
- Dropout: 0.0
- Maximum epochs: 20
- Batch size: 512
- Early stopping with patience: 3
- Learning rate: 0.001
- Class weighting to address class imbalance

The model used the three-way stratified split described earlier:

- Training: 196,806 applicants
- Validation: 49,202 applicants
- Independent test: 61,503 applicants

The validation threshold was selected using validation predictions only.

### Neural Network Validation Performance

The selected validation threshold was 0.654183.

| Metric | Validation Result |
|---|---:|
| Accuracy | 84.08% |
| Precision | 23.57% |
| Recall | 43.33% |
| F1 Score | 30.53% |
| ROC-AUC | 74.84% |
| Average Precision | 22.37% |

These results represent validation performance, not independent test performance.

The threshold represents an experimental operating point. Its suitability depends on the relative costs of false-positive and false-negative predictions.

### Neural Network Probability Calibration

Probability calibration was investigated to evaluate whether predicted risk probabilities correspond to observed default frequencies.

The original validation predictions showed:

| Metric | Original Model |
|---|---:|
| Brier Score | 0.193155 |
| Log Loss | 0.566464 |
| Expected Calibration Error (ECE) | 0.323522 |
| Mean Predicted Probability | 0.404250 |
| Observed Default Rate | 0.080728 |

Platt scaling and isotonic regression were also investigated.

| Calibration Method | Brier Score |
|---|---:|
| Original | 0.193155 |
| Platt Scaling | 0.068338 |
| Isotonic Regression | 0.068239 |

The calibration experiments indicate substantial differences between the original and calibrated validation probabilities.

Calibration results must be interpreted carefully. Calibration fitted and assessed using the same validation observations does not establish independent calibration performance. Further independent evaluation is required before operational use.

### Intersectional Fairness Analysis

Intersectional evaluation examined model behavior across gender and age groups using validation predictions.

The analysis considered:

- Gender groups: Female and Male.
- Age groups: Under 25, 25–34, 35–44, 45–54, 55–64, and 65+.
- Minimum subgroup size: 100 applicants.
- Minimum class support: 20 positive and 20 negative observations.

Eleven eligible gender-age subgroups were analyzed. One subgroup was excluded because it did not meet the minimum positive-class support requirement.

The analysis explored:

- Accuracy and F1 score.
- ROC-AUC.
- Equal opportunity differences.
- Demographic parity differences.
- Probability calibration gaps.
- Brier score and calibration error.
- Bootstrap uncertainty.
- Random-seed stability.

These results are diagnostic fairness assessments, not proof that the model is fair or suitable for lending decisions. Group comparisons can be affected by sample size, class prevalence, threshold selection, and limitations in the available demographic data.

### Decile-Wise Risk Concentration

Applicants were ranked by predicted default probability and divided into ten risk deciles.

Decile 1 represents the highest predicted-risk group.

The validation analysis found:

- Top 10% highest-risk applicants contained 32.80% of all observed defaults.
- Top 20% contained 50.58% of all observed defaults.
- Top 50% contained 81.27% of all observed defaults.
- The top-decile cumulative lift was approximately 3.28.

This analysis evaluates how effectively the model concentrates observed defaults among higher-ranked applicants. It measures ranking performance rather than probability calibration or fairness.

### Applicant-Level Risk Ranking Stability

The consistency of applicant risk rankings was evaluated across five independently trained Neural Network runs using random seeds:

`[42, 21, 100, 2026, 7]`

The analysis used the same 49,202 validation applicants for all five runs.

Key results:

| Metric | Result |
|---|---:|
| Number of random seeds | 5 |
| Mean pairwise Spearman correlation | 0.989208 |
| Mean top 10% overlap | 91.94% |
| Mean top 20% overlap | 93.24% |
| Mean top 30% overlap | 94.44% |
| Mean applicant probability standard deviation | 0.017551 |
| Mean applicant rank standard deviation | 1,209.46 |

The high average Spearman correlation indicates strong overall consistency in applicant ordering across the tested random seeds.

However, individual applicants can still experience substantial changes in predicted probability or ranking position. High overall rank correlation does not imply that every applicant receives a stable ranking.

The top-K overlap and Jaccard similarity provide additional information about the consistency of the highest-risk applicant groups.

### Neural Network Analysis Outputs

The following reports and visualizations were generated:

- Applicant-level predictions across random seeds.
- Pairwise Spearman ranking correlations.
- Pairwise top-K overlap and Jaccard similarity.
- Applicant-level ranking variability.
- Ranking stability summary and audit reports.
- Spearman correlation heatmap.
- Top-K overlap comparison.
- Probability variability distribution.
- Ranking variability distribution.

The corresponding files are stored in:

- `reports/`
- `reports/figures/`
- `src/`

### Neural Network Evaluation Limitations

- The advanced applicant-level ranking stability analysis uses validation predictions only.
- The independent test set was not used in the ranking stability analysis.
- Results across five random seeds measure sensitivity to model initialization and training randomness under the tested setup.
- High ranking consistency does not establish probability calibration.
- Subgroup metrics do not establish legal or ethical fairness.
- Validation results should not be interpreted as guaranteed future performance.
- The model is an experimental research project and must not be used as an automated loan approval system.

### Neural Network Decision Curve Analysis

Decision Curve Analysis (DCA) was conducted to examine the potential decision utility of the Neural Network model using validation predictions.

The analysis compared three strategies:

- **Neural Network:** Uses predicted default probabilities to identify applicants above each decision threshold.
- **Treat All:** Treats every applicant as a positive case.
- **Treat None:** Does not flag any applicant as a positive case.

#### Evaluation Setup

- Evaluation dataset: Neural Network validation predictions.
- Number of validation applicants: 49,202.
- Observed defaults: 3,972.
- Observed non-defaults: 45,230.
- Default prevalence: 8.0728%.
- Threshold range: 0.01–0.99.
- Threshold interval: 0.01.
- Total thresholds evaluated: 99.
- Independent test set accessed: No.

#### Net Benefit Calculation

The Neural Network net benefit was calculated as:

\[
NB = \frac{TP}{N} -
\frac{FP}{N}\times\frac{p_t}{1-p_t}
\]

Where:

- \(TP\): True positives.
- \(FP\): False positives.
- \(N\): Total number of applicants.
- \(p_t\): Decision threshold probability.

The Treat-All net benefit was calculated as:

\[
NB_{all} = prevalence -
(1-prevalence)\times\frac{p_t}{1-p_t}
\]

The Treat-None strategy has a net benefit of zero.

#### Decision Curve Analysis Results

The validation analysis found that the Neural Network achieved a higher net benefit than both Treat-All and Treat-None at only six of the 99 evaluated thresholds.

| Metric | Result |
|---|---:|
| Validation applicants | 49,202 |
| Default prevalence | 8.0728% |
| Thresholds evaluated | 99 |
| Thresholds better than both strategies | 6 |
| Proportion of thresholds | 6.06% |
| Minimum qualifying threshold | 0.03 |
| Maximum qualifying threshold | 0.08 |

The model outperformed both baseline strategies only within the narrow threshold range of 0.03–0.08.

This indicates that the model's potential decision utility depends strongly on the selected threshold. Its performance does not demonstrate consistent decision-utility improvement across the full threshold range.

#### Visualizations

Two decision curve visualizations were generated:

1. Full threshold range (0.01–0.99):
   `reports/figures/neural_network_decision_curve_analysis.png`

2. Zoomed low-threshold region (0.01–0.12):
   `reports/figures/neural_network_decision_curve_analysis_zoomed.png`

The zoomed visualization provides a clearer comparison of the Neural Network and baseline strategies in the low-threshold region.

#### Generated Reports

- `reports/neural_network_decision_curve_analysis.csv`
- `reports/neural_network_decision_curve_summary.csv`
- `reports/neural_network_decision_curve_audit.csv`

Implementation:

- `src/neural_network_decision_curve_analysis.py`

#### Interpretation and Limitations

- The analysis uses validation predictions only.
- The independent test set was not accessed.
- The model outperformed both baseline strategies at only 6.06% of evaluated thresholds.
- Decision utility is sensitive to threshold selection and the relative consequences of false-positive and false-negative decisions.
- This is an illustrative adaptation of decision curve analysis, not a validated lending-policy evaluation.
- Flagging an applicant in this analysis represents a hypothetical review or intervention decision, not an automatic loan approval or rejection.
- Further independent evaluation and domain-specific validation are necessary before considering any operational application.

### Neural Network Prevalence-Shift Stress Testing

This analysis evaluates how the neural network's validation performance and predicted review workload may change under hypothetical default-prevalence scenarios.

The analysis uses validation predictions only. The independent test set was not accessed.

#### Evaluation setup

- Validation applicants: 49,202
- Validation defaults: 3,972
- Source default prevalence: 8.07284257%
- Target prevalence scenarios: 2%, 4%, 6%, source prevalence (8.07284257%), 10%, 12%, 15%, and 20%.
- Fixed classification threshold: 0.654183.
- Assumption: class-conditional score distributions remain unchanged while default prevalence changes.

Two approaches are compared:

1. **Importance-weighted evaluation:** evaluates the original model probabilities using weights that reflect the target prevalence.
2. **Prior-probability adjustment:** adjusts the original probabilities for the hypothetical target prevalence, then evaluates the adjusted probabilities using importance weights.

The importance weights are:

- Default class: target prevalence / source prevalence.
- Non-default class: (1 - target prevalence) / (1 - source prevalence).

#### Key findings

- Under the original probabilities, weighted precision increases from approximately 6.69% at 2% default prevalence to 46.74% at 20%.
- Original weighted recall remains approximately 43.33% across scenarios because the class-conditional score distributions and threshold are fixed.
- Original weighted specificity remains approximately 87.66%.
- The original predicted-positive rate changes from approximately 12.96% at 2% prevalence to 18.54% at 20%.
- Prior-adjusted weighted precision ranges from approximately 17.60% to 30.97%.
- Prior-adjusted review workload changes substantially across prevalence scenarios.
- At the source-prevalence baseline, both importance weights equal 1.0, and the original and prior-adjusted evaluation metrics are identical.

Weighted confusion-matrix counts represent expected weighted counts under the hypothetical prevalence, not actual applicant counts.

#### Generated outputs

- `reports/neural_network_prevalence_shift_stress_testing.csv`
- `reports/neural_network_prevalence_shift_stress_testing_audit.csv`
- `reports/figures/neural_network_prevalence_shift_precision.png`
- `reports/figures/neural_network_prevalence_shift_workload.png`
- `reports/figures/neural_network_prevalence_shift_probability.png`

#### Limitations and interpretation

- These are hypothetical label-shift scenarios, not evidence that future applicant populations will have these default rates.
- The analysis assumes that class-conditional score distributions remain unchanged. Real-world changes may also involve covariate shift or concept drift.
- Prior-probability adjustment assumes calibrated source probabilities. However, the model's validation calibration is poor: mean predicted probability is approximately 0.40425 compared with an observed default prevalence of 0.08073; the Brier score is 0.193155 and log loss is 0.566464.
- Therefore, prior-adjusted results are exploratory illustrations, not reliable corrected probabilities or guaranteed future performance estimates.
- The threshold remains fixed at 0.654183 across all scenarios; it is not re-optimized for each prevalence.
- This analysis uses validation data only and does not access the independent test set.
- Results are for research and stress-testing purposes, not an approved lending policy or automated credit decision system.
### Neural Network Error Consistency Across Random Seeds

This analysis investigates whether the neural network makes consistent classification errors across different random seeds. It identifies applicants who are consistently classified correctly, consistently misclassified, or classified differently across repeated seed-based predictions.

The analysis uses validation predictions only. The independent test set was not accessed.

#### Evaluation setup

- Validation applicants: 49,202
- Random seeds: 42, 21, 100, 2026, and 7.
- Classification threshold: 0.654183.
- Prediction source: `reports/neural_network_applicant_seed_predictions.csv`.
- Number of seed comparisons: 10 pairwise comparisons.

For each applicant, the analysis calculates the number of correct and incorrect predictions across all five seeds.

Applicants are categorized into:

1. **Consistently Correct:** correctly classified across all five seeds.
2. **Consistently Incorrect:** incorrectly classified across all five seeds.
3. **Mixed Across Seeds:** classification correctness changes across seeds.

Persistent errors are additionally separated into false positives and false negatives using the actual target.

#### Key findings

| Consistency category | Applicants | Percentage |
|---|---:|---:|
| Consistently Correct | 40,276 | 81.86% |
| Consistently Incorrect | 6,694 | 13.61% |
| Mixed Across Seeds | 2,232 | 4.54% |

Persistent error analysis:

- Persistent false positives: 4,594 (9.34%).
- Persistent false negatives: 2,100 (4.27%).

Seed-wise performance:

- Accuracy ranges from approximately 83.83% to 84.44%.
- F1-score ranges from approximately 0.3011 to 0.3067.
- ROC-AUC ranges from approximately 0.7483 to 0.7487.
- Total classification errors range from 7,654 to 7,958.

Pairwise error agreement:

- Error Jaccard similarity ranges from approximately 0.8630 to 0.8792.
- Cohen's kappa ranges from approximately 0.9126 to 0.9238.
- Exact error-pattern agreement ranges from approximately 97.27% to 97.99%.

These results indicate substantial agreement in applicant-level error patterns across random seeds. However, 6,694 applicants remain incorrectly classified across all five seeds, suggesting persistent classification limitations that are not resolved by changing the random seed.

#### Generated reports

- `reports/neural_network_error_consistency_applicants.csv`
- `reports/neural_network_error_consistency_summary.csv`
- `reports/neural_network_error_consistency_seed_metrics.csv`
- `reports/neural_network_error_consistency_pairwise_agreement.csv`
- `reports/neural_network_error_consistency_audit.csv`

#### Visualizations

Three visualizations were generated:

1. Error frequency across random seeds:
   `reports/figures/neural_network_error_consistency_frequency.png`
2. Seed-wise performance comparison:
   `reports/figures/neural_network_error_consistency_seed_metrics.png`
3. Pairwise error agreement:
   `reports/figures/neural_network_error_consistency_agreement.png`

Implementation:

- `src/neural_network_error_consistency_across_seeds.py`

#### Audit and limitations

- All 12 audit checks passed.
- Applicant IDs were verified as unique.
- All five probability columns were checked for finite values within [0, 1].
- Applicant-level correct and incorrect seed counts were reconciled.
- The classification threshold was fixed at 0.654183.
- The analysis uses validation predictions only; the independent test set was not accessed.
- High agreement across seeds does not establish that predictions are correct or reliable.
- Persistent errors may reflect limitations in the learned decision boundary, available features, or the selected threshold.
- The results describe model behavior across the evaluated seeds and do not establish performance on unseen populations.
- This is a research analysis, not an approved lending policy or automated credit decision system.
### Neural Network Cross-Seed Prediction Consensus Analysis

This analysis evaluates the agreement of five independently trained neural network models when classifying the same validation applicants. It investigates voting patterns, consensus strength, class-wise agreement, and the performance of majority voting compared with individual seed models.

The analysis uses validation predictions only. The independent test set was not accessed.

#### Evaluation setup

- Validation applicants: 49,202
- Random seeds: 42, 21, 100, 2026, and 7.
- Classification threshold for each seed: 0.654183.
- Majority voting rule: at least 3 out of 5 models predict default.
- Prediction source: `reports/neural_network_applicant_seed_predictions.csv`.

For each applicant, the analysis calculates:

- Number of default and non-default votes.
- Default vote proportion.
- Consensus strength, defined as the proportion of votes supporting the majority class.
- Voting pattern, such as 0–5, 3–2, or 5–0.
- Majority-vote prediction and its correctness.

The six possible voting patterns range from unanimous non-default predictions (0–5) to unanimous default predictions (5–0).

#### Key findings

Overall consensus:

| Metric | Applicants / Value |
|---|---:|
| Unanimous agreement | 46,970 (95.46%) |
| Disagreement | 2,232 (4.54%) |
| Majority-vote accuracy | 84.27% |
| Mean consensus percentage | 98.70% |

Voting patterns:

| Default votes | Non-default votes | Applicants | Percentage |
|---:|---:|---:|---:|
| 0 | 5 | 40,843 | 83.01% |
| 1 | 4 | 708 | 1.44% |
| 2 | 3 | 490 | 1.00% |
| 3 | 2 | 487 | 0.99% |
| 4 | 1 | 547 | 1.11% |
| 5 | 0 | 6,127 | 12.45% |

Class-wise consensus:

- Actual non-default applicants: 45,230. Unanimous agreement was 95.81%, and majority-vote correctness was 87.92%.
- Actual default applicants: 3,972. Unanimous agreement was 91.47%, and majority-vote correctness was 42.72%.

#### Individual models versus majority voting

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Seed 42 | 0.8408 | 0.2356 | 0.4330 | 0.3051 | 0.7484 |
| Seed 21 | 0.8444 | 0.2395 | 0.4262 | 0.3067 | 0.7483 |
| Seed 100 | 0.8383 | 0.2312 | 0.4315 | 0.3011 | 0.7487 |
| Seed 2026 | 0.8426 | 0.2353 | 0.4220 | 0.3021 | 0.7485 |
| Seed 7 | 0.8442 | 0.2385 | 0.4242 | 0.3054 | 0.7483 |
| Majority vote | 0.8427 | 0.2370 | 0.4272 | 0.3049 | 0.6677 |

Majority voting achieved an accuracy of 84.27%, which is comparable to individual seed models. However, its ROC-AUC and average precision were lower.

For majority voting, the default vote proportion was used as the ranking score for ROC-AUC and average precision. This score has only six possible values and is not a calibrated probability. Therefore, these ranking metrics should not be interpreted as directly equivalent to the individual models' continuous probability scores.

#### Generated reports

- `reports/neural_network_cross_seed_consensus_applicants.csv`
- `reports/neural_network_cross_seed_consensus_patterns.csv`
- `reports/neural_network_cross_seed_consensus_classwise.csv`
- `reports/neural_network_cross_seed_consensus_metrics.csv`
- `reports/neural_network_cross_seed_consensus_summary.csv`
- `reports/neural_network_cross_seed_consensus_audit.csv`

#### Visualizations

Three visualizations were generated:

1. Voting pattern distribution:
   `reports/figures/neural_network_cross_seed_consensus_patterns.png`
2. Consensus strength distribution:
   `reports/figures/neural_network_cross_seed_consensus_strength.png`
3. Individual seed versus majority-vote performance:
   `reports/figures/neural_network_cross_seed_consensus_performance.png`

Implementation:

- `src/neural_network_cross_seed_prediction_consensus.py`

#### Audit and limitations

- All 19 audit checks passed.
- All 49,202 applicant records were preserved.
- Applicant IDs were verified as unique.
- Five probability columns were checked for missing, non-finite, and out-of-range values.
- Every applicant was verified to have exactly five votes.
- Majority-vote decisions and consensus strength were independently checked.
- Voting-pattern and class-wise counts were reconciled.
- Performance metrics were verified as finite.
- The analysis uses validation predictions only; the independent test set was not accessed.
- Unanimous agreement does not necessarily mean a correct prediction. All five models can agree on an incorrect classification.
- Majority voting did not substantially improve accuracy or F1-score over individual seed models.
- The vote proportion is a discrete consensus score, not a calibrated default probability.
- Results describe model behavior across the evaluated seeds and do not establish performance on unseen populations.
- This is a research analysis, not an approved lending policy or automated credit decision system.

### Neural Network Consensus-Based Selective Prediction Analysis

This analysis evaluates whether prediction consensus across five neural network models can support selective prediction by accepting high-agreement predictions and abstaining on lower-agreement predictions.

#### Methodology

- Input: `reports/neural_network_cross_seed_consensus_applicants.csv`
- Five random-seed models: `[42, 21, 100, 2026, 7]`.
- Consensus strength: Maximum number of identical predictions divided by five.
- Minimum consensus thresholds: 60%, 80%, and 100%.
- Predictions below the selected consensus threshold are classified as abstentions.
- Evaluation includes coverage, selective risk, selective accuracy, precision, recall, F1-score, balanced accuracy, and class-wise coverage.
- Only validation predictions were used. The independent test set was not accessed.

#### Overall selective prediction results

| Minimum consensus | Accepted | Abstained | Coverage | Selective accuracy | Selective risk |
|---|---:|---:|---:|---:|---:|
| 60% | 49,202 | 0 | 100.00% | 84.27% | 15.73% |
| 80% | 48,225 | 977 | 98.01% | 84.95% | 15.05% |
| 100% | 46,970 | 2,232 | 95.46% | 85.75% | 14.25% |

#### Classification performance

| Minimum consensus | Precision | Recall | F1-score | Balanced accuracy |
|---|---:|---:|---:|---:|
| 60% | 0.2370 | 0.4272 | 0.3049 | 0.6532 |
| 80% | 0.2439 | 0.4237 | 0.3096 | 0.6550 |
| 100% | 0.2502 | 0.4220 | 0.3141 | 0.6580 |

At 100% consensus, the accepted predictions achieved 85.75% selective accuracy, compared with 84.27% at full coverage. Selective risk decreased from 15.73% to 14.25%.

However, higher consensus also reduced the number of accepted applicants.

#### Class-wise coverage

At the 100% consensus threshold:

- Actual non-default applicants: 43,337 of 45,230 were accepted (95.81% coverage).
- Actual default applicants: 3,633 of 3,972 were accepted (91.47% coverage).
- Default applicants had lower acceptance coverage than non-default applicants.

This difference is important because abstention does not affect both classes equally. Selective prediction should therefore be evaluated alongside class-wise coverage and fairness considerations.

#### Generated reports

- `reports/neural_network_selective_prediction_applicants.csv`
- `reports/neural_network_selective_prediction_coverage.csv`
- `reports/neural_network_selective_prediction_classwise.csv`
- `reports/neural_network_selective_prediction_risk_coverage.csv`
- `reports/neural_network_selective_prediction_summary.csv`
- `reports/neural_network_selective_prediction_audit.csv`

#### Visualizations

1. Class-wise selective prediction:
   `reports/figures/neural_network_selective_prediction_classwise.png`
2. Coverage comparison:
   `reports/figures/neural_network_selective_prediction_coverage.png`
3. Risk-coverage analysis:
   `reports/figures/neural_network_selective_prediction_risk_coverage.png`

#### Implementation

- `src/neural_network_consensus_selective_prediction.py`

#### Audit and limitations

- All 22 audit checks passed.
- All 49,202 validation applicants were preserved.
- The analysis used consensus predictions from five random-seed models.
- Coverage, accepted predictions, and abstentions were evaluated at three consensus thresholds.
- Class-wise acceptance and classification performance were examined.
- The independent test set was not accessed.
- Consensus strength measures model agreement, not prediction probability or guaranteed correctness.
- Higher consensus improved accepted-set accuracy modestly but reduced coverage.
- Default applicants had lower acceptance coverage than non-default applicants.
- These findings are exploratory and do not establish generalization to unseen populations.
- This analysis is not an approved lending policy or automated credit decision system.
### Neural Network Consensus-Based Selective Prediction Fairness Analysis

This analysis evaluates whether consensus-based selective prediction affects demographic groups differently. It examines prediction coverage, selective risk, and class-wise acceptance across gender and age intersections.

#### Methodology

- Input predictions: `reports/neural_network_selective_prediction_applicants.csv`
- Demographic source: `data/raw/application_train.csv`
- Applicant matching: `SK_ID_CURR`
- Target consistency was verified after merging prediction and demographic records.
- Gender categories: Female (F) and Male (M).
- Age groups: Under 25, 25–34, 35–44, 45–54, 55–64, and 65+.
- Intersectional groups: Gender × Age.
- Consensus thresholds: 60%, 80%, and 100%.
- Minimum group size: 100 applicants.
- Minimum class support: 20 defaults and 20 non-defaults.
- XNA gender was audited separately and excluded from the primary F/M comparison.
- Groups failing minimum support requirements were excluded from eligible-group disparity summaries.
- Only validation predictions were used. The independent test set was not accessed.

#### Population and group eligibility

- Expected validation applicants: 49,202.
- Matched demographic applicants: 49,202.
- Female applicants: 32,464.
- Male applicants: 16,737.
- XNA applicants: 1.
- Observed intersectional groups: 12.
- Eligible intersectional groups: 11.
- `M_65+` was excluded because it contained fewer than 20 actual defaults.

#### Overall fairness results

| Consensus threshold | Coverage disparity | Coverage ratio | Default coverage disparity | Non-default coverage disparity | Selective risk disparity |
|---|---:|---:|---:|---:|---:|
| 60% | 0.000000 | 1.000000 | 0.000000 | 0.000000 | 0.350346 |
| 80% | 0.041060 | 0.958858 | 0.068702 | 0.040290 | 0.342450 |
| 100% | 0.098716 | 0.900593 | 0.145631 | 0.092821 | 0.341641 |

Disparities represent the maximum difference between eligible intersectional groups.

#### Key findings

- At 60% consensus, every eligible group had full prediction coverage, but selective risk disparity remained substantial.
- At 80% consensus, coverage disparity increased to approximately 4.11 percentage points.
- At 100% consensus, coverage disparity increased to approximately 9.87 percentage points.
- Default-class coverage disparity reached approximately 14.56 percentage points at 100% consensus.
- Selective risk disparity remained approximately 34.16 percentage points at 100% consensus.
- `M_Under25` had the highest selective risk, while `F_65+` had the lowest among eligible groups.
#### Generated reports

- `reports/neural_network_selective_prediction_fairness_applicants.csv`
- `reports/neural_network_selective_prediction_fairness_groups.csv`
- `reports/neural_network_selective_prediction_fairness_classwise.csv`
- `reports/neural_network_selective_prediction_fairness_summary.csv`
- `reports/neural_network_selective_prediction_fairness_population_audit.csv`
- `reports/neural_network_selective_prediction_fairness_audit.csv`

#### Visualizations

1. Group coverage comparison:
   `reports/figures/neural_network_selective_prediction_fairness_coverage.png`
2. Group selective risk comparison:
   `reports/figures/neural_network_selective_prediction_fairness_risk.png`
3. Class-wise fairness comparison:
   `reports/figures/neural_network_selective_prediction_fairness_classwise.png`

#### Implementation

- `src/neural_network_consensus_selective_prediction_fairness.py`

#### Audit and limitations

- All 18 audit checks passed.
- All 49,202 validation applicants were matched with demographic records.
- Applicant ID uniqueness and target consistency were verified.
- Intersectional group eligibility was checked using minimum group size and class support.
- Coverage, selective risk, and class-wise metrics were checked for valid values.
- The independent test set was not accessed.
- `M_65+` was excluded from eligible-group disparity summaries because it did not meet minimum default-class support.
- Higher consensus thresholds increased demographic differences in coverage.
- Consensus agreement does not guarantee prediction correctness or fairness.
- These findings describe validation-set behavior and do not establish generalization to unseen populations.
- This analysis is exploratory, not an approved lending policy or automated credit decision system.

### Neural Network Split Conformal Prediction Analysis

#### Overview

This contribution implements validation-based split conformal prediction for the Home Credit neural network model.

The analysis compares:

1. Standard split conformal prediction.
2. Class-conditional Mondrian conformal prediction.

The objective is to evaluate prediction-set coverage, prediction-set size, and class-wise coverage at target coverage levels of 90% and 95%.

#### Data and experimental setup

- Input: `reports/neural_network_individual_predictions.csv`
- Original validation applicants: 49,202.
- Calibration applicants: 24,601.
- Evaluation applicants: 24,601.
- Calibration/evaluation split: Stratified 50/50.
- Random state: 42.
- Target coverage levels: 90% and 95%.
- Independent test set: Not used.

The calibration and evaluation subsets contain no overlapping applicants.

#### Overall conformal prediction results

| Method | Target Coverage | Empirical Coverage | Average Set Size | Singleton Rate |
|---|---:|---:|---:|---:|
| Standard | 90% | 90.2280% | 1.479655 | 52.0345% |
| Standard | 95% | 95.0287% | 1.640706 | 35.9294% |
| Mondrian | 90% | 90.2240% | 1.537498 | 46.2502% |
| Mondrian | 95% | 95.0734% | 1.738425 | 26.1575% |

#### Class-wise coverage

| Method | Target Coverage | Class 0 Coverage | Class 1 Coverage |
|---|---:|---:|---:|
| Standard | 90% | 90.5019% | 87.1098% |
| Standard | 95% | 95.2377% | 92.6485% |
| Mondrian | 90% | 90.2233% | 90.2316% |
| Mondrian | 95% | 95.0077% | 95.8207% |

#### Key findings

- Both methods achieved empirical overall coverage close to their target coverage levels.
- Standard conformal prediction produced smaller average prediction sets.
- Mondrian conformal prediction provided more balanced class-wise coverage.
- At 90% target coverage, Mondrian class-wise coverage was approximately 90.22% for both classes.
- At 95% target coverage, Mondrian class-wise coverage was approximately 95.01% for class 0 and 95.82% for class 1.
- The trade-off for more balanced class-wise coverage was a larger average prediction-set size.
- Higher target coverage resulted in larger prediction sets and lower singleton rates.

#### Generated reports

- `reports/neural_network_conformal_prediction_applicants.csv`
- `reports/neural_network_conformal_prediction_metrics.csv`
- `reports/neural_network_conformal_prediction_classwise.csv`
- `reports/neural_network_conformal_prediction_summary.csv`
- `reports/neural_network_conformal_prediction_quantiles.csv`
- `reports/neural_network_conformal_prediction_audit.csv`

#### Visualizations

1. Overall empirical coverage:
   `reports/figures/neural_network_conformal_prediction_coverage.png`
2. Prediction-set size:
   `reports/figures/neural_network_conformal_prediction_set_size.png`
3. Class-wise coverage:
   `reports/figures/neural_network_conformal_prediction_classwise.png`

#### Implementation

- `src/neural_network_conformal_prediction.py`

#### Audit and methodological limitations

- All 21 audit checks passed.
- All 49,202 original validation applicant IDs were verified as unique.
- Calibration and evaluation applicant IDs were verified to have no overlap.
- Both classes were confirmed in calibration and evaluation subsets.
- Prediction-set labels and sizes were validated.
- Empirical coverage, average set sizes, and class-wise coverage were checked for valid values.
- The independent test set was not accessed.
- One prediction consistency mismatch was attributed to probability rounding in the input CSV.
- Formal split-conformal coverage guarantees require exchangeability and a predictor fixed independently of calibration and evaluation labels.
- Previous adaptive use of validation data for model selection or tuning may weaken the formal coverage guarantee.
- Therefore, these results should be interpreted as a validation-derived conformal prediction analysis rather than proof of an unconditional distribution-free guarantee.
- This analysis is exploratory and is not an approved lending policy or automated credit decision system.
---

### Neural Network Conformal Prediction Fairness Analysis

This contribution evaluates intersectional fairness in the empirical coverage and prediction-set behavior of the neural network split conformal prediction analysis.

#### Analysis design

- Uses the conformal evaluation applicant predictions from the previous contribution.
- Evaluation applicants: 24,601.
- Evaluates gender × age intersectional groups.
- Gender categories: F and M.
- Age groups: Under25, 25–34, 35–44, 45–54, 55–64, and 65+.
- Evaluates Standard and Mondrian conformal prediction at 90% and 95% target coverage.
- Minimum group size: 100 applicants.
- Minimum class support: 20 applicants per class.
- XNA gender records are identified in the evaluation data and excluded from the primary F/M comparison.
- The independent test set was not accessed.

#### Group eligibility

- 12 expected gender × age groups were evaluated.
- 11 groups met the eligibility requirements.
- M_65+ was excluded because it contained zero default cases, below the minimum class support of 20.
- The exclusion was determined from the evaluation data rather than hardcoded.

#### Coverage disparity results

| Configuration | Eligible Groups | Coverage Disparity |
|---|---:|---:|
| Standard 90% | 11 | 0.295884 |
| Standard 95% | 11 | 0.170631 |
| Mondrian 90% | 11 | 0.298003 |
| Mondrian 95% | 11 | 0.187327 |

Coverage disparity is the difference between the maximum and minimum empirical group coverage.

#### Class-wise coverage disparity

| Configuration | Class 0 Disparity | Class 1 Disparity |
|---|---:|---:|
| Standard 90% | 0.353488 | 0.400000 |
| Standard 95% | 0.211355 | 0.400000 |
| Mondrian 90% | 0.355886 | 0.400000 |
| Mondrian 95% | 0.225743 | 0.300000 |

#### Key observations

- The 95% target configurations showed lower overall group coverage disparity than their 90% counterparts.
- Mondrian conformal prediction did not eliminate intersectional coverage differences.
- Class-wise coverage varied across gender × age groups.
- Small default-class samples can produce uncertain group-level coverage estimates.
- Empirical subgroup coverage does not establish formal subgroup coverage guarantees.
- Coverage fairness is distinct from fairness in lending decisions.

#### Generated reports

1. Group eligibility:
   `reports/neural_network_conformal_prediction_fairness_eligibility.csv`
2. Group metrics:
   `reports/neural_network_conformal_prediction_fairness_groups.csv`
3. Coverage disparity:
   `reports/neural_network_conformal_prediction_fairness_disparity.csv`
4. Class-wise metrics:
   `reports/neural_network_conformal_prediction_fairness_classwise.csv`
5. Class-wise disparity:
   `reports/neural_network_conformal_prediction_fairness_classwise_disparity.csv`
6. Audit:
   `reports/neural_network_conformal_prediction_fairness_audit.csv`

#### Visualizations

1. Group coverage:
   `reports/figures/neural_network_conformal_prediction_fairness_coverage.png`
2. Class-wise coverage:
   `reports/figures/neural_network_conformal_prediction_fairness_classwise.png`
3. Prediction-set size:
   `reports/figures/neural_network_conformal_prediction_fairness_set_size.png`

#### Implementation

- `src/neural_network_conformal_prediction_fairness.py`

#### Audit and methodological limitations

- All 17 audit checks passed.
- All 24,601 evaluation applicant IDs were verified as unique.
- All prediction applicants were matched to demographic records.
- Prediction targets were checked against the demographic source.
- Group eligibility and minimum class support were validated.
- Coverage, class-wise coverage, prediction-set sizes, and metric row counts were checked.
- The independent test set was not accessed.
- Previous adaptive use of validation data for model selection or tuning may weaken formal conformal guarantees.
- These results are exploratory validation-derived empirical fairness measurements, not proof of distribution-free subgroup coverage.
- This analysis is not an approved lending policy or automated credit decision system.

---

### Neural Network Conformal Prediction Fairness Bootstrap Analysis

This contribution applies bootstrap resampling to estimate uncertainty in intersectional group coverage and coverage disparity from the neural network split conformal prediction analysis.

#### Analysis design

- Uses the conformal evaluation applicant predictions from the previous contribution.
- Evaluation applicants: 24,601.
- Evaluates gender × age intersectional groups.
- Gender categories: F and M.
- Age groups: Under25, 25–34, 35–44, 45–54, 55–64, and 65+.
- Evaluates Standard and Mondrian conformal prediction at 90% and 95% target coverage.
- Minimum group size: 100 applicants.
- Minimum class support: 20 applicants per class.
- Bootstrap repetitions: 500.
- Confidence level: 95%.
- Percentile confidence intervals use the 2.5th and 97.5th percentiles.
- XNA gender records are excluded from the primary F/M comparison.
- The independent test set was not accessed.

#### Group eligibility

- 12 expected gender × age groups were evaluated.
- 11 groups met the eligibility requirements.
- M_65+ was excluded because it contained zero default cases, below the minimum class support of 20.
- Eligibility was determined dynamically from the evaluation data.

#### Coverage disparity and bootstrap confidence intervals

| Configuration | Observed Disparity | 95% Bootstrap CI |
|---|---:|---:|
| Standard 90% | 0.295884 | [0.255524, 0.342368] |
| Standard 95% | 0.170631 | [0.140168, 0.210699] |
| Mondrian 90% | 0.298003 | [0.257682, 0.343214] |
| Mondrian 95% | 0.187327 | [0.153109, 0.227888] |

Coverage disparity is the difference between the maximum and minimum empirical group coverage in each bootstrap repetition.

#### Class-wise disparity confidence intervals

| Configuration | Class 0 Disparity CI | Class 1 Disparity CI |
|---|---:|---:|
| Standard 90% | [0.304421, 0.402693] | [0.275862, 0.600000] |
| Standard 95% | [0.171726, 0.247172] | [0.200000, 0.600000] |
| Mondrian 90% | [0.315596, 0.398341] | [0.250000, 0.600000] |
| Mondrian 95% | [0.187511, 0.264791] | [0.101638, 0.500000] |

#### Key observations

- The 95% target configurations showed lower observed overall group coverage disparity than their 90% counterparts.
- Mondrian conformal prediction did not eliminate intersectional coverage differences.
- Class-wise disparity estimates, particularly for the default class, had relatively wide confidence intervals.
- Bootstrap confidence intervals describe sampling uncertainty in the observed group coverage and disparity estimates.
- These intervals do not establish formal subgroup conformal coverage guarantees.
- Coverage fairness is distinct from fairness in lending decisions.

#### Generated reports

1. Bootstrap results:
   `reports/neural_network_conformal_prediction_fairness_bootstrap_bootstrap_results.csv`
2. Group coverage confidence intervals:
   `reports/neural_network_conformal_prediction_fairness_bootstrap_coverage_intervals.csv`
3. Disparity confidence intervals:
   `reports/neural_network_conformal_prediction_fairness_bootstrap_disparity_intervals.csv`
4. Group eligibility:
   `reports/neural_network_conformal_prediction_fairness_bootstrap_eligibility.csv`
5. Audit:
   `reports/neural_network_conformal_prediction_fairness_bootstrap_audit.csv`

#### Visualizations

1. Group coverage confidence intervals:
   `reports/figures/neural_network_conformal_prediction_fairness_bootstrap_coverage_ci.png`
2. Coverage disparity confidence intervals:
   `reports/figures/neural_network_conformal_prediction_fairness_bootstrap_disparity_ci.png`

#### Implementation

- `src/neural_network_conformal_prediction_fairness_bootstrap.py`

#### Audit and methodological limitations

- All 12 audit checks passed.
- Expected bootstrap repetitions, configurations, groups, and aggregate records were verified.
- Bootstrap coverage and disparity values were validated.
- Group coverage and disparity confidence intervals were checked.
- Expected interval row counts were verified.
- The independent test set was not accessed.
- Bootstrap confidence intervals quantify empirical sampling uncertainty; they do not prove distribution-free subgroup coverage.
- Formal conformal guarantees require exchangeability and a predictor fixed independently of calibration and evaluation labels.
- Previous adaptive use of validation data for model selection or tuning may weaken formal conformal guarantees.
- These results are exploratory validation-derived empirical fairness measurements, not an approved lending policy or automated credit decision system.

---

### Neural Network Conformal Prediction Efficiency Analysis

This contribution evaluates the efficiency of Standard and Mondrian split conformal prediction by measuring prediction-set coverage, average set size, singleton rate, full-set rate, and class-wise efficiency. Bootstrap confidence intervals are used to quantify empirical sampling uncertainty.

#### Analysis design

- Uses the 24,601 evaluation applicants from the previous conformal prediction contribution.
- Evaluates Standard and Mondrian conformal prediction at 90% and 95% target coverage.
- Measures empirical coverage, average prediction-set size, singleton rate, full-set rate, and empty-set rate.
- Includes class-wise efficiency metrics for non-default (Class 0) and default (Class 1).
- Evaluates gender × age intersectional groups.
- Gender categories: F and M.
- Age groups: Under25, 25–34, 35–44, 45–54, 55–64, and 65+.
- Minimum group size: 100 applicants.
- Minimum class support: 20 applicants per class.
- Bootstrap repetitions: 500.
- Confidence level: 95%.
- Percentile confidence intervals use the 2.5th and 97.5th percentiles.
- XNA gender records are excluded from the primary F/M comparison.
- The independent test set was not accessed.

#### Overall efficiency results

| Configuration | Target Coverage | Empirical Coverage | Average Set Size | Singleton Rate | Full Set Rate |
|---|---:|---:|---:|---:|---:|
| Standard 90% | 90% | 90.2280% | 1.479655 | 52.0345% | 47.9655% |
| Standard 95% | 95% | 95.0287% | 1.640706 | 35.9294% | 64.0706% |
| Mondrian 90% | 90% | 90.2240% | 1.537498 | 46.2502% | 53.7498% |
| Mondrian 95% | 95% | 95.0734% | 1.738425 | 26.1575% | 73.8425% |

No empty prediction sets were observed in these evaluation results.

#### Overall bootstrap confidence intervals

The following table reports 95% percentile bootstrap confidence intervals for selected Standard 90% efficiency metrics.

| Metric | Point Estimate | Lower 95% CI | Upper 95% CI |
|---|---:|---:|---:|
| Empirical Coverage | 0.902280 | 0.898639 | 0.905451 |
| Average Set Size | 1.479655 | 1.472720 | 1.484862 |
| Singleton Rate | 0.520345 | 0.515138 | 0.527280 |
| Full Set Rate | 0.479655 | 0.472720 | 0.484862 |
| Class 1 Coverage | 0.871098 | 0.856094 | 0.886339 |

Each reported interval is based on 500 bootstrap repetitions.

#### Group eligibility

- 12 expected gender × age groups were evaluated.
- 11 groups met the eligibility requirements.
- M_65+ was excluded because it contained zero default cases, below the minimum class support of 20.
- Group eligibility was determined dynamically from the evaluation data.

#### Intersectional efficiency observations

- Overall empirical coverage was close to the corresponding 90% and 95% target levels.
- Standard conformal prediction produced smaller average prediction sets than Mondrian conformal prediction at both target coverage levels.
- The 90% configurations produced higher singleton rates and lower full-set rates than the 95% configurations.
- Group-level coverage and class-wise coverage varied across gender × age intersections.
- For Standard 90%, M_Under25 had observed coverage of approximately 68.22%, while F_65+ had approximately 97.81%.
- These differences show that satisfactory overall coverage does not imply uniform subgroup coverage.
- Class-wise efficiency results should be interpreted alongside class support and bootstrap confidence intervals.
- No empty prediction sets were observed across the evaluated configurations.

#### Generated reports

1. Overall and intersectional efficiency metrics:
   `reports/neural_network_conformal_prediction_efficiency_metrics.csv`
2. Bootstrap results:
   `reports/neural_network_conformal_prediction_efficiency_bootstrap_results.csv`
3. Bootstrap confidence intervals:
   `reports/neural_network_conformal_prediction_efficiency_confidence_intervals.csv`
4. Group eligibility:
   `reports/neural_network_conformal_prediction_efficiency_eligibility.csv`
5. Audit:
   `reports/neural_network_conformal_prediction_efficiency_audit.csv`

#### Visualizations

1. Coverage and prediction-set efficiency:
   `reports/figures/neural_network_conformal_prediction_efficiency_coverage_efficiency.png`
2. Singleton prediction rates:
   `reports/figures/neural_network_conformal_prediction_efficiency_singleton_rate.png`
3. Intersectional average prediction-set sizes:
   `reports/figures/neural_network_conformal_prediction_efficiency_subgroup_set_size.png`

#### Implementation

- `src/neural_network_conformal_prediction_efficiency.py`

#### Audit and methodological limitations

- All 15 audit checks passed.
- Evaluation applicant count and unique applicant IDs were verified.
- Demographic matching and target consistency were checked.
- Prediction-set validity and set-size consistency were verified.
- All 12 expected intersectional groups were evaluated for eligibility.
- All 11 eligible groups were included in the efficiency analysis.
- The expected 24,000 bootstrap records were generated.
- Bootstrap metric bounds and confidence interval ordering were validated.
- All 720 expected confidence interval records were verified.
- The independent test set was not accessed.
- Bootstrap confidence intervals quantify empirical sampling uncertainty; they do not establish formal subgroup conformal coverage guarantees.
- Formal conformal guarantees require exchangeability and a predictor fixed independently of calibration and evaluation labels.
- Previous adaptive use of validation data for model selection or tuning may weaken formal conformal guarantees.
- These results are exploratory validation-derived empirical efficiency measurements, not an approved lending policy or automated credit decision system.

---

### Neural Network Conformal Prediction Stability Analysis

This contribution evaluates the sensitivity and stability of neural network split conformal prediction results across multiple stratified calibration/evaluation splits.

#### Experimental design

- Input: `reports/neural_network_individual_predictions.csv`.
- Validation applicants: 49,202.
- Calibration/evaluation split: 50% / 50%.
- Random seeds: 7, 21, 42, 100, and 2026.
- Calibration and evaluation samples are disjoint within each split.
- Methods: Standard and class-conditional Mondrian conformal prediction.
- Target coverage levels: 90% and 95%.
- Evaluates overall prediction coverage and prediction-set efficiency.
- Measures conformal quantile variability across random seeds.
- Evaluates gender × age intersectional subgroup coverage.
- Gender categories: F and M for primary comparisons.
- Age groups: Under25, 25–34, 35–44, 45–54, 55–64, and 65+.
- Minimum group size: 100 applicants.
- Minimum class support: 20 applicants per class.
- Group eligibility is recalculated independently for each split.
- XNA gender records are excluded from primary F/M comparisons.
- The independent test set was not accessed.

#### Across-seed overall results

The following results report the mean empirical coverage and average prediction-set size across five calibration/evaluation splits.

| Configuration | Target Coverage | Mean Empirical Coverage | Coverage SD | Mean Average Set Size | Set-Size SD |
|---|---:|---:|---:|---:|---:|
| Standard 90% | 90% | 89.8923% | 0.003266 | 1.472517 | 0.006308 |
| Standard 95% | 95% | 95.0035% | 0.001959 | 1.639933 | 0.004749 |
| Mondrian 90% | 90% | 89.9199% | 0.002670 | 1.532783 | 0.011405 |
| Mondrian 95% | 95% | 94.9929% | 0.002420 | 1.727840 | 0.022801 |

#### Quantile stability

| Configuration | Quantile Type | Mean Quantile | Standard Deviation | Minimum | Maximum |
|---|---|---:|---:|---:|---:|
| Standard 90% | Overall | 0.680357 | 0.001675 | 0.678590 | 0.682107 |
| Standard 95% | Overall | 0.745314 | 0.001451 | 0.743696 | 0.747091 |
| Mondrian 90% | Class 0 | 0.677642 | 0.001153 | 0.676396 | 0.679208 |
| Mondrian 90% | Class 1 | 0.717792 | 0.005946 | 0.708432 | 0.724953 |
| Mondrian 95% | Class 0 | 0.741285 | 0.001438 | 0.739778 | 0.743472 |
| Mondrian 95% | Class 1 | 0.795318 | 0.010329 | 0.782619 | 0.804548 |

#### Stability observations

- Mean empirical coverage remained close to the requested 90% and 95% target levels across the five splits.
- Standard conformal prediction produced smaller average prediction sets than Mondrian conformal prediction at both target levels.
- Standard 90% average set size ranged from 1.466160 to 1.479655.
- Standard 95% average set size ranged from 1.634527 to 1.645177.
- Mondrian class-conditional quantiles showed different levels of variability across classes.
- Class 1 Mondrian quantiles varied more across seeds than Class 0 quantiles.
- Standard 90% class 1 coverage had a mean of 86.7472%, demonstrating that overall coverage near the target does not imply equal class-wise coverage.
- Subgroup eligibility varied across splits: 10 or 11 of the 12 expected F/M gender × age groups were eligible.
- Subgroup coverage also varied across splits, so group-level results should be interpreted alongside group sizes and class support.

#### Cross-seed split overlap

- Ten pairwise comparisons were performed across the five random seeds.
- Evaluation-set overlap ranged approximately from 49.51% to 50.32%.
- Calibration-set overlap ranged approximately from 49.51% to 50.32%.
- Applicants can appear in evaluation sets for multiple seeds.
- Therefore, these repeated splits are sensitivity analyses, not independent replications.

#### Generated reports

1. Overall metrics by seed:
   `reports/neural_network_conformal_prediction_stability_overall_metrics.csv`
2. Calibration quantiles:
   `reports/neural_network_conformal_prediction_stability_quantiles.csv`
3. Across-seed performance summary:
   `reports/neural_network_conformal_prediction_stability_summary.csv`
4. Quantile stability summary:
   `reports/neural_network_conformal_prediction_stability_quantile_summary.csv`
5. Subgroup metrics:
   `reports/neural_network_conformal_prediction_stability_subgroup_metrics.csv`
6. Subgroup stability summary:
   `reports/neural_network_conformal_prediction_stability_subgroup_summary.csv`
7. Group eligibility:
   `reports/neural_network_conformal_prediction_stability_eligibility.csv`
8. Cross-seed overlap:
   `reports/neural_network_conformal_prediction_stability_split_overlap.csv`
9. Seed-level audit:
   `reports/neural_network_conformal_prediction_stability_seed_audit.csv`
10. Final audit:
    `reports/neural_network_conformal_prediction_stability_audit.csv`

#### Visualizations

1. Overall coverage across random seeds:
   `reports/figures/neural_network_conformal_prediction_stability_coverage_by_seed.png`
2. Quantile variability:
   `reports/figures/neural_network_conformal_prediction_stability_quantile_variability.png`
3. Intersectional subgroup coverage stability:
   `reports/figures/neural_network_conformal_prediction_stability_subgroup_coverage_stability.png`

#### Implementation

- `src/neural_network_conformal_prediction_stability.py`

#### Audit and methodological limitations

- All 11 final audit checks passed.
- All five expected random seeds were executed.
- All four method and target-coverage configurations were evaluated for every seed.
- Calibration and evaluation applicant IDs were verified to be disjoint within each split.
- Demographic matching and target consistency were checked.
- Subgroup eligibility was recalculated for each split.
- Prediction-set sizes and metric bounds were validated.
- Cross-seed evaluation and calibration overlap were explicitly measured.
- The independent test set was not accessed.
- This analysis repeats calibration/evaluation splits; it does not retrain the neural network or measure model-training seed stability.
- Overlapping evaluation samples mean the five results are not independent replications.
- Empirical stability across these splits does not establish formal subgroup coverage guarantees.
- Formal conformal guarantees require exchangeability and a predictor fixed independently of calibration and evaluation labels.
- Previous adaptive use of validation data for model selection or tuning may weaken formal conformal guarantees.
- These results are exploratory validation-derived sensitivity measurements, not an approved lending policy or automated credit decision system.

---

### Neural Network Conformal Prediction Size–Error Trade-off Analysis

This contribution investigates the relationship between conformal prediction-set size, empirical coverage, and point-prediction errors. It evaluates whether smaller prediction sets are associated with higher uncertainty and how Standard and Mondrian conformal prediction differ across target coverage levels.

#### Experimental design

- Input: `reports/neural_network_conformal_prediction_applicants.csv`.
- Evaluation applicants: 24,601.
- Four configurations:
  - Standard conformal prediction at 90% and 95%.
  - Mondrian conformal prediction at 90% and 95%.
- Prediction-set sizes: 0 (empty), 1 (singleton), and 2 (full binary set).
- Actual classes: Non-Default (0) and Default (1).
- Point-prediction correctness is evaluated separately from conformal set coverage.
- The independent test set was not accessed.

#### Evaluation metrics

The analysis distinguishes two different types of prediction errors:

1. **Conformal coverage miss:** The actual class is not included in the prediction set.
2. **Point-prediction error:** The predicted class differs from the actual class.

The reports include:

- Applicant count and proportion by prediction-set size.
- Empirical coverage and uncovered rate by set size.
- Point-prediction error count and rate.
- Default and non-default applicant counts.
- Classwise coverage and point-prediction errors.
- Cases where conformal coverage misses and point-prediction errors occur together.
- Cases where a full prediction set covers the actual class despite an incorrect point prediction.

#### Prediction-set size distribution

| Configuration | Set Size 0 | Set Size 1 | Set Size 2 |
|---|---:|---:|---:|
| Standard 90% | 0 (0.00%) | 12,801 (52.03%) | 11,800 (47.97%) |
| Standard 95% | 0 (0.00%) | 8,839 (35.93%) | 15,762 (64.07%) |
| Mondrian 90% | 0 (0.00%) | 11,378 (46.25%) | 13,223 (53.75%) |
| Mondrian 95% | 0 (0.00%) | 6,435 (26.16%) | 18,166 (73.84%) |

No empty prediction sets were observed in the evaluation data.

#### Singleton prediction-set results

| Configuration | Singleton Applicants | Empirical Coverage | Uncovered Rate | Point-Prediction Error Rate |
|---|---:|---:|---:|---:|
| Standard 90% | 12,801 | 81.22% | 18.78% | 18.78% |
| Standard 95% | 8,839 | 86.16% | 13.84% | 13.84% |
| Mondrian 90% | 11,378 | 78.86% | 21.14% | 21.14% |
| Mondrian 95% | 6,435 | 81.17% | 18.83% | 18.83% |

#### Full prediction-set results

- Full prediction sets contain both possible binary classes.
- All full prediction sets covered the actual class, producing 100% empirical coverage within this group.
- Full-set point-prediction error rates were:
  - Standard 90%: 12.51%.
  - Standard 95%: 16.86%.
  - Mondrian 90%: 11.15%.
  - Mondrian 95%: 14.69%.
- A full conformal prediction set can cover the actual class even when the separate point prediction is incorrect.

#### Classwise observations

- Singleton uncovered rates differed between non-default and default applicants.
- Standard 90% singleton coverage was 81.78% for class 0 and 74.68% for class 1.
- Standard 95% singleton coverage was 86.88% for class 0 and 76.94% for class 1.
- Mondrian 90% singleton coverage was 78.78% for class 0 and 79.77% for class 1.
- Mondrian 95% singleton coverage was 80.68% for class 0 and 85.96% for class 1.
- Classwise results are conditional on prediction-set size and should not be interpreted as unconditional classwise conformal coverage guarantees.

#### Main observations

- Increasing the target coverage from 90% to 95% increased the proportion of full prediction sets and reduced the proportion of singleton sets for both methods.
- Standard 95% had the lowest observed singleton uncovered rate (13.84%) among the four configurations.
- Mondrian 95% produced the largest full-set proportion (73.84%).
- Singleton point-prediction errors and conformal coverage misses coincided in all four configurations in this evaluation dataset.
- Full prediction sets had zero conformal misses but still contained point-prediction errors.
- These findings demonstrate why conformal coverage and point-classification accuracy must be reported separately.

#### Generated reports

1. Applicant-level prediction-set and correctness analysis:
   `reports/neural_network_conformal_prediction_size_error_tradeoff_applicants.csv`
2. Set-size trade-off summary:
   `reports/neural_network_conformal_prediction_size_error_tradeoff_summary.csv`
3. Classwise analysis:
   `reports/neural_network_conformal_prediction_size_error_tradeoff_classwise.csv`
4. Conformal miss and point-error analysis:
   `reports/neural_network_conformal_prediction_size_error_tradeoff_error_analysis.csv`
5. Final audit:
   `reports/neural_network_conformal_prediction_size_error_tradeoff_audit.csv`

#### Visualizations

1. Conformal miss rate and point-prediction error rate by set size:
   `reports/figures/neural_network_conformal_prediction_size_error_tradeoff_error_rate.png`
2. Prediction-set size distribution:
   `reports/figures/neural_network_conformal_prediction_size_error_tradeoff_set_size_distribution.png`
3. Classwise point-prediction error rate by set size:
   `reports/figures/neural_network_conformal_prediction_size_error_tradeoff_classwise_error_rate.png`

#### Implementation

- `src/neural_network_conformal_prediction_size_error_tradeoff.py`

#### Audit and methodological limitations

- All 17 final audit checks passed.
- All 24,601 evaluation applicants were included.
- Applicant IDs were verified to be unique.
- Actual labels and predicted classes were checked for binary validity.
- Prediction-set sizes were independently recalculated from the stored prediction sets.
- Reported coverage indicators were checked against actual-label membership.
- Summary, classwise, and error-analysis row counts were verified.
- Prediction-set size counts reconciled with the total applicant count for all four configurations.
- Empty sets were verified to be uncovered, and full binary sets were verified to cover the actual class.
- The independent test set was not accessed.
- The observed relationship between singleton uncovered rates and point-prediction error rates is specific to this evaluation dataset and is not a general mathematical equivalence.
- Empty-set metrics have no observations in this dataset and are therefore undefined.
- These results are conditional empirical measurements, not formal subgroup coverage guarantees.
- Formal conformal guarantees require exchangeability and a predictor fixed independently of calibration and evaluation labels.
- Previous adaptive use of validation data for model selection or tuning may weaken formal conformal guarantees.
- These findings are exploratory validation-derived analyses, not an approved lending policy or automated credit decision system.

---

### Neural Network Conformal Prediction Set Nestedness and Coverage-Level Transition Analysis

This analysis examines how prediction sets change when the nominal target coverage increases from 90% to 95%. It evaluates whether the 90% prediction sets are nested within their corresponding 95% prediction sets and measures the transitions for Standard and Mondrian conformal prediction.

#### Experimental design

- Input: `reports/neural_network_conformal_prediction_applicants.csv`.
- Evaluation applicants: 24,601.
- Compared Standard and class-conditional Mondrian conformal prediction.
- Compared 90% and 95% target coverage.
- Evaluated applicant-level set transitions and classwise transitions.
- Checked nestedness using the actual stored prediction-set labels.
- The independent test set was not accessed.

#### Overall transition results

| Method | Unchanged Singleton | Unchanged Full | Singleton to Full | Nested Applicants |
|---|---:|---:|---:|---:|
| Standard | 8,839 (35.93%) | 11,800 (47.97%) | 3,962 (16.11%) | 24,601 (100%) |
| Mondrian | 6,435 (26.16%) | 13,223 (53.75%) | 4,943 (20.09%) | 24,601 (100%) |

- All 90% prediction sets were subsets of their corresponding 95% prediction sets.
- No non-nested transitions or prediction-set contractions were observed.
- Standard prediction sets expanded for 16.11% of applicants.
- Mondrian prediction sets expanded for 20.09% of applicants.
- Every observed expansion was from a singleton set to a full binary set.
- No empty prediction sets were observed.

#### Classwise transition observations

For Standard conformal prediction:

- Non-default applicants: 15.85% transitioned from singleton to full.
- Default applicants: 19.03% transitioned from singleton to full.
- Both classes had 100% observed nestedness.

For Mondrian conformal prediction:

- Non-default applicants: 20.23% transitioned from singleton to full.
- Default applicants: 18.53% transitioned from singleton to full.
- Both classes had 100% observed nestedness.

#### Main observations

- Increasing the target coverage from 90% to 95% did not remove any labels from the observed prediction sets.
- Mondrian produced more singleton-to-full transitions than Standard in the overall evaluation sample.
- Transition patterns differed between default and non-default applicants.
- Nestedness is a structural property of prediction sets and does not itself establish that every prediction set contains the true label.
- These results are empirical observations from the validation evaluation sample, not formal subgroup coverage guarantees.

#### Generated reports

1. Applicant-level nestedness and transition analysis:
   `reports/neural_network_conformal_prediction_nestedness_applicants.csv`
2. Overall transition summary:
   `reports/neural_network_conformal_prediction_nestedness_summary.csv`
3. Classwise transition analysis:
   `reports/neural_network_conformal_prediction_nestedness_classwise.csv`
4. Final audit:
   `reports/neural_network_conformal_prediction_nestedness_audit.csv`

#### Visualizations

1. Overall prediction-set transitions:
   `reports/figures/neural_network_conformal_prediction_nestedness_transitions.png`
2. Classwise prediction-set transitions:
   `reports/figures/neural_network_conformal_prediction_nestedness_classwise.png`

#### Implementation

- `src/neural_network_conformal_prediction_nestedness.py`

#### Audit and methodological limitations

- All 22 final audit checks passed.
- All 24,601 evaluation applicants were included.
- Applicant IDs were verified to be unique.
- Binary actual labels and predicted classes were checked.
- Prediction-set transitions were checked for both methods.
- Nestedness and absence of prediction-set contraction were verified.
- Overall and classwise transition counts were reconciled.
- The independent test set was not accessed.
- Observed nestedness does not imply perfect empirical coverage or guarantee uniform subgroup coverage.
- Formal conformal guarantees require exchangeability and a predictor fixed independently of calibration and evaluation labels.
- Previous adaptive use of validation data for model selection or tuning may weaken formal conformal guarantees.

---

### Neural Network Conformal Prediction Risk-Decile Uncertainty Analysis

This analysis investigates how conformal prediction coverage and prediction-set uncertainty vary across applicant risk deciles. Applicants are ranked by predicted default probability and divided into ten approximately equal-sized groups, with Decile 1 representing the highest predicted risk and Decile 10 the lowest.

#### Experimental design

- Input: `reports/neural_network_conformal_prediction_applicants.csv`.
- Evaluation applicants: 24,601.
- Risk deciles are assigned using descending predicted default probability.
- Applicant ID is used as a deterministic tie-breaker.
- Decile 1 represents the highest-risk applicants; Decile 10 represents the lowest-risk applicants.
- Compared Standard and class-conditional Mondrian conformal prediction.
- Evaluated 90% and 95% target coverage configurations.
- Calculated empirical coverage, average prediction-set size, singleton rate, full-set rate, and empty-set rate.
- Evaluated classwise metrics within each risk decile.
- Estimated 95% percentile bootstrap confidence intervals using 500 repetitions.
- The independent test set was not accessed.

#### Key results

| Risk Decile | Interpretation | Standard 90% Coverage | Standard 90% Average Set Size |
|---|---|---:|---:|
| 1 | Highest risk | 27.15% | 1.0000 |
| 2 | High risk | 85.53% | 1.8199 |
| 3 | Upper-middle risk | 100.00% | 2.0000 |
| 4 | Middle risk | 100.00% | 2.0000 |
| 5 | Lower-middle risk | 100.00% | 2.0000 |
| 6 | Lower risk | 99.96% | 1.9768 |
| 7 | Low risk | 95.69% | 1.0000 |
| 8 | Very low risk | 97.40% | 1.0000 |
| 9 | Very low risk | 98.05% | 1.0000 |
| 10 | Lowest risk | 98.50% | 1.0000 |

#### Main observations

- The highest-risk decile had an observed default rate of 27.15%. Standard 90% and Mondrian 90% both had 27.15% empirical coverage in this decile, with all prediction sets being singletons.
- Standard 95% and Mondrian 95% increased coverage in the highest-risk decile to 56.22% and 54.11%, respectively.
- Decile 2 showed lower coverage for both 90% configurations: 85.53% for Standard and 82.97% for Mondrian.
- Deciles 3–5 had full binary prediction sets for all four configurations. Their observed coverage was 100%, but the full sets did not distinguish between the two possible classes.
- Deciles 7–10 generally showed high empirical coverage and predominantly singleton prediction sets.
- Coverage and prediction-set informativeness varied substantially across risk deciles.
- Overall coverage can therefore conceal important differences in uncertainty across predicted-risk levels.

#### Generated reports

1. Applicant-level risk-decile assignments and prediction-set measurements:
   `reports/neural_network_conformal_prediction_risk_decile_uncertainty_applicants.csv`
2. Overall risk-decile uncertainty metrics:
   `reports/neural_network_conformal_prediction_risk_decile_uncertainty_metrics.csv`
3. Classwise risk-decile metrics:
   `reports/neural_network_conformal_prediction_risk_decile_uncertainty_classwise.csv`
4. Bootstrap confidence intervals:
   `reports/neural_network_conformal_prediction_risk_decile_uncertainty_bootstrap_intervals.csv`
5. Final audit:
   `reports/neural_network_conformal_prediction_risk_decile_uncertainty_audit.csv`

#### Visualizations

1. Empirical coverage by risk decile:
   `reports/figures/neural_network_conformal_prediction_risk_decile_uncertainty_coverage.png`
2. Average prediction-set size by risk decile:
   `reports/figures/neural_network_conformal_prediction_risk_decile_uncertainty_set_size.png`
3. Prediction-set distribution by risk decile:
   `reports/figures/neural_network_conformal_prediction_risk_decile_uncertainty_set_distribution.png`

#### Implementation

- `src/neural_network_conformal_prediction_risk_decile_uncertainty.py`

#### Audit and methodological limitations

- All 22 final audit checks passed.
- All 24,601 validation evaluation applicants were included.
- Risk-decile assignments and applicant counts were verified.
- Prediction-set metrics and classwise summaries were checked.
- Bootstrap confidence intervals were generated using 500 repetitions.
- The independent test set was not accessed.
- Risk-decile coverage is an empirical conditional measurement, not a formal conditional coverage guarantee.
- High empirical coverage from full prediction sets does not necessarily indicate useful or informative predictions.
- Formal conformal guarantees require exchangeability and a predictor fixed independently of calibration and evaluation labels.
- Previous adaptive use of validation data for model selection or tuning may weaken formal conformal guarantees.
- These findings are exploratory validation-derived analyses, not an approved lending policy or automated credit decision system.

---

### Neural Network Conformal Calibration Score Distribution and Classwise Separation Analysis

This analysis investigates whether calibration nonconformity score distributions differ between default and non-default applicants. It examines classwise score distributions, statistical differences, effect size, bootstrap confidence intervals, and distribution overlap.

#### Experimental design

- Input: `reports/neural_network_individual_predictions.csv`.
- Total validation applicants: 49,202.
- Calibration applicants: 24,601.
- Evaluation applicants: 24,601.
- Stratified calibration/evaluation split with random state 42.
- Nonconformity score: `1 - P(true class | X)`.
- Class 0 represents non-default applicants; Class 1 represents default applicants.
- Distribution analysis uses calibration applicants only.
- Calculated classwise mean, median, standard deviation, range, IQR, and skewness.
- Evaluated the 5th, 10th, 25th, 50th, 75th, 90th, 95th, and 99th score quantiles.
- Applied Mann–Whitney U and two-sample Kolmogorov–Smirnov tests.
- Calculated Cliff's delta as an effect-size measure.
- Estimated 95% percentile bootstrap confidence intervals using 500 repetitions.
- Evaluated distribution overlap using a 100-bin histogram overlap coefficient.
- The independent test set was not accessed.

#### Classwise distribution results

| Metric | Non-default (Class 0) | Default (Class 1) |
|---|---:|---:|
| Sample size | 22,615 | 1,986 |
| Mean score | 0.38873 | 0.42612 |
| Median score | 0.35798 | 0.39193 |
| Standard deviation | 0.19966 | 0.19777 |
| Interquartile range | 0.32745 | 0.30520 |
| Skewness | 0.39497 | 0.49303 |

#### Statistical test results

| Test or metric | Result |
|---|---:|
| Mann–Whitney U statistic | 19,992,444.5 |
| Mann–Whitney p-value | 4.63 × 10⁻¹⁶ |
| Kolmogorov–Smirnov statistic | 0.10170 |
| Kolmogorov–Smirnov p-value | 6.77 × 10⁻¹⁷ |
| Cliff's delta (Class 0 vs Class 1) | -0.10973 |

Both statistical tests indicate a difference between the two calibration score distributions. The negative Cliff's delta indicates that default applicants tend to have higher nonconformity scores than non-default applicants, although the effect size is relatively small.

#### Bootstrap confidence intervals

The following intervals use 500 bootstrap repetitions and a 95% confidence level.

| Metric | Lower CI | Upper CI |
|---|---:|---:|
| Mean difference (Class 0 − Class 1) | -0.04630 | -0.02894 |
| Median difference (Class 0 − Class 1) | -0.04738 | -0.02169 |
| Cliff's delta | -0.13419 | -0.08630 |
| KS statistic | 0.09127 | 0.12248 |

#### Distribution overlap and observations

- All eight reported score quantiles were higher for default applicants than for non-default applicants.
- The histogram overlap coefficient was 0.8634, indicating substantial overlap between the two score distributions.
- The common observed score range had a width of 0.8822.
- The KS statistic was 0.1017, indicating a measurable difference between the empirical cumulative distributions.
- Statistical significance does not imply strong class separation. The observed effect size is relatively small, and substantial distribution overlap remains.
- These findings describe calibration nonconformity scores and do not establish conditional conformal coverage guarantees.

#### Generated reports

1. Applicant-level calibration scores:
   `reports/neural_network_conformal_calibration_score_distribution_applicants.csv`
2. Classwise distribution summary:
   `reports/neural_network_conformal_calibration_score_distribution_summary.csv`
3. Classwise score quantiles:
   `reports/neural_network_conformal_calibration_score_distribution_quantiles.csv`
4. Statistical tests and effect size:
   `reports/neural_network_conformal_calibration_score_distribution_statistical_tests.csv`
5. Bootstrap confidence intervals:
   `reports/neural_network_conformal_calibration_score_distribution_bootstrap_intervals.csv`
6. Distribution overlap metrics:
   `reports/neural_network_conformal_calibration_score_distribution_overlap.csv`
7. Final audit:
   `reports/neural_network_conformal_calibration_score_distribution_audit.csv`

#### Visualizations

1. Calibration score distribution:
   `reports/figures/neural_network_conformal_calibration_score_distribution_distribution.png`
2. Classwise score boxplot:
   `reports/figures/neural_network_conformal_calibration_score_distribution_boxplot.png`
3. Empirical cumulative distribution:
   `reports/figures/neural_network_conformal_calibration_score_distribution_ecdf.png`

#### Implementation

- `src/neural_network_conformal_calibration_score_distribution.py`

#### Audit and methodological limitations

- All 21 final audit checks passed.
- All 24,601 calibration applicants were included.
- Calibration and evaluation applicant IDs were verified to have no overlap.
- Both target classes were verified in calibration and evaluation subsets.
- Nonconformity scores were checked for valid values and correct class mapping.
- Statistical tests, effect sizes, bootstrap intervals, and overlap metrics were validated.
- Bootstrap confidence intervals were generated using 500 repetitions.
- The independent test set was not accessed.
- Statistical differences do not imply strong predictive separation or practical significance.
- The histogram overlap coefficient is an empirical estimate dependent on the selected bin count.
- Formal conformal guarantees require exchangeability and a predictor fixed independently of calibration and evaluation labels.
- Previous adaptive use of validation data for model selection or tuning may weaken formal conformal guarantees.
---

##  Neural Network Conformal Calibration Sample-Size Sensitivity Analysis

### Objective

This analysis investigates how calibration sample size affects the empirical coverage, prediction-set efficiency, and calibration-quantile variability of Standard and Mondrian conformal prediction.

The experiment uses validation predictions only. The independent test set was not accessed.

### Experimental design

- Input: `reports/neural_network_individual_predictions.csv`.
- Total validation applicants: 49,202.
- Calibration pool: 24,601 applicants.
- Fixed evaluation set: 24,601 applicants.
- Calibration/evaluation split: stratified 50/50 split with random state 42.
- Calibration sample fractions: 10%, 25%, 50%, 75%, and 100%.
- Calibration sample sizes: 2,460, 6,150, 12,300, 18,450, and 24,601.
- Repetitions: 30 per calibration fraction, using random seeds 42–71.
- Methods: Standard and Mondrian conformal prediction.
- Target coverage levels: 90% and 95%.
- Nonconformity score: `1 - P(true class | X)`.
- Finite-sample quantile rank: `ceil((n + 1) * target coverage)`.
- Evaluation applicants remain fixed across all repetitions.
- Prediction-set size, empirical coverage, singleton rate, empty-set rate, and full-set rate were evaluated.
- Classwise coverage and calibration-quantile variability were also examined.

For the 100% calibration fraction, every repetition uses the same complete calibration pool. Consequently, the quantile and coverage standard deviations are zero; these repetitions do not represent independent calibration samples.

### Overall coverage and prediction-set efficiency

The following table reports mean empirical coverage, coverage standard deviation, mean prediction-set size, and singleton rate across 30 repetitions.

| Calibration | Method | Target | Mean coverage | Coverage SD | Mean set size | Singleton rate |
|---:|---|---:|---:|---:|---:|---:|
| 10% | Mondrian | 90% | 0.90284 | 0.00602 | 1.53583 | 0.46417 |
| 10% | Mondrian | 95% | 0.95122 | 0.00333 | 1.73481 | 0.26519 |
| 10% | Standard | 90% | 0.90295 | 0.00571 | 1.48223 | 0.51777 |
| 10% | Standard | 95% | 0.95129 | 0.00395 | 1.64411 | 0.35589 |
| 25% | Mondrian | 90% | 0.90254 | 0.00355 | 1.54007 | 0.45993 |
| 25% | Mondrian | 95% | 0.95141 | 0.00228 | 1.73845 | 0.26155 |
| 25% | Standard | 90% | 0.90228 | 0.00320 | 1.48010 | 0.51990 |
| 25% | Standard | 95% | 0.95107 | 0.00244 | 1.64365 | 0.35635 |
| 50% | Mondrian | 90% | 0.90253 | 0.00175 | 1.53947 | 0.46053 |
| 50% | Mondrian | 95% | 0.95092 | 0.00093 | 1.72915 | 0.27085 |
| 50% | Standard | 90% | 0.90226 | 0.00171 | 1.47990 | 0.52010 |
| 50% | Standard | 95% | 0.95057 | 0.00113 | 1.64182 | 0.35818 |
| 75% | Mondrian | 90% | 0.90223 | 0.00095 | 1.53993 | 0.46007 |
| 75% | Mondrian | 95% | 0.95066 | 0.00054 | 1.73470 | 0.26530 |
| 75% | Standard | 90% | 0.90222 | 0.00110 | 1.47965 | 0.52035 |
| 75% | Standard | 95% | 0.95039 | 0.00057 | 1.64109 | 0.35891 |
| 100% | Mondrian | 90% | 0.90224 | 0.00000 | 1.53750 | 0.46250 |
| 100% | Mondrian | 95% | 0.95073 | 0.00000 | 1.73843 | 0.26157 |
| 100% | Standard | 90% | 0.90228 | 0.00000 | 1.47966 | 0.52034 |
| 100% | Standard | 95% | 0.95029 | 0.00000 | 1.64071 | 0.35929 |

### Classwise coverage analysis

At the full calibration sample size, the classwise empirical coverage results were:

| Method | Target coverage | Class 0 coverage | Class 1 coverage |
|---|---:|---:|---:|
| Mondrian | 90% | 0.90223 | 0.90232 |
| Mondrian | 95% | 0.95008 | 0.95821 |
| Standard | 90% | 0.90502 | 0.87110 |
| Standard | 95% | 0.95238 | 0.92649 |

Standard conformal prediction achieved overall coverage close to the target, but default applicants (Class 1) had lower empirical coverage than the target. Mondrian conformal prediction produced more closely aligned classwise coverage because calibration quantiles were estimated separately for each class.

These are empirical results on the fixed evaluation subset and do not establish formal conditional coverage guarantees.

### Calibration-quantile variability

Calibration-quantile variability generally decreased as the calibration sample size increased.

At 10% calibration size, selected quantile standard deviations were:

| Method | Target | Class | Quantile SD |
|---|---:|---:|---:|
| Mondrian | 90% | Class 0 | 0.00711 |
| Mondrian | 90% | Class 1 | 0.02898 |
| Mondrian | 95% | Class 0 | 0.00552 |
| Mondrian | 95% | Class 1 | 0.02650 |
| Standard | 90% | Overall | 0.00621 |
| Standard | 95% | Overall | 0.00608 |

At 100% calibration size, the quantile standard deviations were zero because each repetition used the same complete calibration pool.

The larger variability for Mondrian Class 1 quantiles at smaller sample sizes is consistent with the smaller number of default applicants available for class-specific calibration.

### Main observations

- All configurations achieved mean overall empirical coverage close to their respective 90% or 95% target.
- Increasing calibration sample size generally reduced coverage and quantile variability across repeated subsamples.
- Standard conformal prediction produced smaller average prediction sets and higher singleton rates than Mondrian conformal prediction in this experiment.
- Standard conformal prediction showed a classwise coverage gap, particularly for default applicants.
- Mondrian conformal prediction provided more balanced classwise empirical coverage, with somewhat larger prediction sets.
- The 100% calibration results have zero repetition variability because the calibration pool is unchanged across repetitions.
- Calibration subsamples overlap, so the repetition ranges describe resampling variability rather than independent-sample confidence intervals.

### Generated reports

1. Repetition-level results:
   `reports/neural_network_conformal_prediction_sample_size_sensitivity_replicates.csv`
2. Overall summary:
   `reports/neural_network_conformal_prediction_sample_size_sensitivity_summary.csv`
3. Classwise coverage:
   `reports/neural_network_conformal_prediction_sample_size_sensitivity_classwise.csv`
4. Calibration quantiles:
   `reports/neural_network_conformal_prediction_sample_size_sensitivity_quantiles.csv`
5. Calibration experiment design:
   `reports/neural_network_conformal_prediction_sample_size_sensitivity_calibration_design.csv`
6. Final audit:
   `reports/neural_network_conformal_prediction_sample_size_sensitivity_audit.csv`

### Visualizations

1. Empirical coverage sensitivity:
   `reports/figures/neural_network_conformal_prediction_sample_size_sensitivity_coverage.png`
2. Prediction-set size sensitivity:
   `reports/figures/neural_network_conformal_prediction_sample_size_sensitivity_set_size.png`
3. Calibration-quantile variability:
   `reports/figures/neural_network_conformal_prediction_sample_size_sensitivity_quantile_variability.png`

### Implementation

- `src/neural_network_conformal_prediction_sample_size_sensitivity.py`

### Audit and methodological limitations

- All 18 final audit checks passed.
- Calibration and evaluation subsets each contained 24,601 applicants.
- Calibration and evaluation applicant IDs were verified to have no overlap.
- The evaluation subset remained fixed across calibration sample sizes and repetitions.
- All five calibration fractions and 30 repetitions per fraction were evaluated.
- Both Standard and Mondrian methods were evaluated at 90% and 95% target coverage.
- Prediction-set metrics and classwise coverage were validated.
- Calibration quantile variability was evaluated across repetitions.
- The independent test set was not accessed.
- Repeated calibration subsamples overlap and should not be interpreted as independent observations.
- The 100% calibration repetitions use identical data and therefore have zero resampling variability.
- Empirical coverage on this evaluation subset does not prove conditional or subgroup coverage guarantees.
- Formal conformal guarantees require exchangeability and a predictor fixed independently of calibration and evaluation labels. Previous adaptive use of validation data for model selection or tuning may weaken formal conformal guarantees.

---

## Neural Network Conformal Prediction Socioeconomic Subgroup Coverage Analysis

### Objective

This analysis evaluates the empirical coverage, prediction-set size, classwise coverage, and coverage disparities of Standard and Mondrian conformal prediction across socioeconomic subgroups.

The analysis examines six demographic and socioeconomic dimensions:

1. Income quartiles
2. Education type
3. Family status
4. Housing type
5. Number of children
6. Occupation type

### Experimental setup

- Prediction source: `reports/neural_network_conformal_prediction_applicants.csv`
- Demographic source: `data/raw/application_train.csv`
- Evaluation applicants: 24,601
- Conformal methods: Standard and Mondrian
- Target coverage levels: 90% and 95%
- Minimum group size: 100
- Minimum class support: 20 applicants per class
- Applicant records were joined using `Applicant_ID` and `SK_ID_CURR`.
- Actual default labels were checked against the original `TARGET` column.
- Missing occupation information was represented as `Unknown`.
- Income quartiles were constructed using the evaluation cohort's income distribution.

### Group eligibility

| Metric | Result |
|---|---:|
| Socioeconomic dimensions | 6 |
| Candidate groups | 42 |
| Eligible groups | 33 |
| Excluded groups | 9 |
| Group metric records | 132 |
| Classwise metric records | 264 |
| Disparity records | 24 |
| Audit checks passed | 25/25 |

Groups failing the minimum sample-size or class-support requirements were excluded from subgroup comparisons.

### Coverage disparity analysis

At the 90% target coverage level, the observed subgroup coverage ranges were:

| Dimension | Standard range | Mondrian range |
|---|---:|---:|
| Occupation | 17.10 pp | 17.35 pp |
| Housing type | 11.13 pp | 11.96 pp |
| Education | 8.48 pp | 9.19 pp |
| Family status | 8.77 pp | 9.10 pp |
| Income | 3.76 pp | 3.92 pp |
| Children | 3.72 pp | 3.91 pp |

At the 95% target coverage level, the ranges generally decreased:

| Dimension | Standard range | Mondrian range |
|---|---:|---:|
| Occupation | 10.07 pp | 10.32 pp |
| Housing type | 8.88 pp | 9.22 pp |
| Education | 4.96 pp | 4.16 pp |
| Family status | 3.90 pp | 4.50 pp |
| Income | 2.18 pp | 2.10 pp |
| Children | 2.23 pp | 2.20 pp |

Here, percentage-point ranges represent the difference between the maximum and minimum empirical subgroup coverage within each dimension.

### Main observations

- Occupation showed the largest empirical subgroup coverage variation at both target levels.
- Housing type showed the second-largest variation, particularly at 90% target coverage.
- Income and number of children showed comparatively smaller coverage ranges.
- Some smaller eligible groups showed substantial deviations from nominal coverage.
- Mondrian conformal prediction did not consistently reduce overall subgroup coverage disparity compared with Standard conformal prediction.
- Higher target coverage generally corresponded to smaller observed subgroup coverage ranges.
- Classwise coverage differences remained present in several socioeconomic groups.
- Subgroup coverage variation should be considered when interpreting prediction-set reliability across different applicant populations.

### Generated reports

1. Group eligibility:
   `reports/neural_network_conformal_prediction_socioeconomic_subgroups_eligibility.csv`
2. Overall subgroup metrics:
   `reports/neural_network_conformal_prediction_socioeconomic_subgroups_groups.csv`
3. Classwise subgroup metrics:
   `reports/neural_network_conformal_prediction_socioeconomic_subgroups_classwise.csv`
4. Coverage disparity:
   `reports/neural_network_conformal_prediction_socioeconomic_subgroups_disparity.csv`
5. Audit results:
   `reports/neural_network_conformal_prediction_socioeconomic_subgroups_audit.csv`

### Visualizations

1. Socioeconomic subgroup coverage:
   `reports/figures/neural_network_conformal_prediction_socioeconomic_coverage.png`
2. Class 0 coverage:
   `reports/figures/neural_network_conformal_prediction_socioeconomic_class_0_coverage.png`
3. Class 1 coverage:
   `reports/figures/neural_network_conformal_prediction_socioeconomic_class_1_coverage.png`
4. Prediction-set size:
   `reports/figures/neural_network_conformal_prediction_socioeconomic_set_size.png`

### Implementation

`src/neural_network_conformal_prediction_socioeconomic_subgroups.py`

### Audit and methodological limitations

- All 25 audit checks passed.
- All 24,601 evaluation applicants were matched with their demographic records.
- Actual default labels were verified against the original dataset.
- Minimum group-size and class-support requirements were applied.
- The independent test set was not accessed.
- Income quartiles were defined using the evaluation cohort's income distribution.
- The analysis reports empirical subgroup behavior and does not establish formal conditional or subgroup coverage guarantees.
- Mondrian calibration does not guarantee nominal coverage for every socioeconomic subgroup.
- Previous adaptive use of validation data for model selection or tuning may weaken formal conformal guarantees.
- Small subgroup sample sizes can produce unstable empirical coverage estimates.
## Contribution 53 — Synthetic Income Covariate-Shift Sensitivity Analysis

### Objective

This analysis evaluates the sensitivity of existing neural network conformal prediction sets to synthetic changes in the income distribution of the evaluation population.

It uses exponential tilting of standardized log-income to simulate lower-income and higher-income population compositions. The analysis reuses existing conformal prediction sets and keeps the original calibration quantiles unchanged.

### Dataset and Evaluation Design

- Evaluation applicants: 24,601
- Income feature: `AMT_INCOME_TOTAL`
- Income transformation: Natural logarithm followed by standardization.
- Evaluation scenarios: Seven synthetic income-shift scenarios.
- Shift strengths: -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5.
- Conformal configurations:
  - Standard 90%
  - Standard 95%
  - Mondrian 90%
  - Mondrian 95%

Negative shift strengths increase the relative representation of lower-income applicants. Positive strengths increase the relative representation of higher-income applicants. A zero shift strength represents the original evaluation population with equal weights.

### Methodology

For each applicant, an importance weight is calculated using exponential tilting:

\[
w_i \propto \exp(\lambda z_i)
\]

where:

- \(z_i\) is standardized log-income.
- \(\lambda\) is the synthetic shift-strength parameter.
- Weights are normalized to have a mean of one.

The analysis calculates weighted empirical coverage, weighted average prediction-set size, effective sample size (ESS), ESS ratio, maximum importance weight, weight coefficient of variation, and weighted income statistics.

Classwise coverage and prediction-set size are also evaluated for both outcome classes.

The original conformal prediction sets and calibration quantiles are not recalculated or modified.

### Main Results

At baseline, all four configurations remain close to their nominal coverage targets.

| Configuration | Baseline coverage | Target coverage |
|---|---:|---:|
| Standard 90% | 90.23% | 90% |
| Standard 95% | 95.03% | 95% |
| Mondrian 90% | 90.22% | 90% |
| Mondrian 95% | 95.07% | 95% |

Under stronger lower-income weighting (\(\lambda=-1.5\)):

- Standard 90% coverage: 89.63%.
- Standard 95% coverage: 95.17%.
- Mondrian 90% coverage: 89.66%.
- Mondrian 95% coverage: 95.24%.
- Effective sample size: approximately 3,102.

Under stronger higher-income weighting (\(\lambda=1.5\)):

- Standard 90% coverage: 93.50%.
- Standard 95% coverage: 96.78%.
- Mondrian 90% coverage: 93.53%.
- Mondrian 95% coverage: 96.80%.
- Effective sample size: approximately 194.5, or 0.79% of the evaluation sample.

The strongest higher-income scenario produces highly concentrated importance weights. Its results should therefore be interpreted cautiously because the effective sample size is extremely small.

### Generated Outputs

**CSV reports**

- `reports/neural_network_conformal_covariate_shift_sensitivity_summary.csv`
- `reports/neural_network_conformal_covariate_shift_sensitivity_classwise.csv`
- `reports/neural_network_conformal_covariate_shift_sensitivity_applicants.csv`
- `reports/neural_network_conformal_covariate_shift_sensitivity_audit.csv`

**Figures**

- `reports/figures/neural_network_conformal_covariate_shift_coverage.png`
- `reports/figures/neural_network_conformal_covariate_shift_set_size.png`
- `reports/figures/neural_network_conformal_covariate_shift_ess.png`
- `reports/figures/neural_network_conformal_covariate_shift_income.png`

**Implementation**

- `src/neural_network_conformal_covariate_shift_sensitivity.py`

### Audit and Reproducibility

All 53 audit checks passed.

The audit verifies applicant matching, target consistency, income validity, prediction-set integrity, weight validity, scenario completeness, metric ranges, baseline weighting, unchanged calibration quantiles, label-independent importance weights, and independent test-set isolation.

- Evaluation applicants: 24,601.
- Overall summary rows: 28.
- Classwise summary rows: 56.
- Applicant-scenario rows: 172,207.
- Generated figures: 4.
- Independent test set accessed: No.
- Original conformal quantiles changed: No.
- Importance weights use target labels: No.

### Limitations and Interpretation

This is a synthetic income-reweighting sensitivity experiment, not an estimate of an observed real-world population shift.

The experiment reweights the existing evaluation population while keeping the original conformal prediction sets and calibration quantiles fixed. It does not implement weighted conformal recalibration.

Consequently, the results describe empirical sensitivity under the specified synthetic weighting scenarios. They do not establish formal coverage guarantees under covariate shift, conditional coverage guarantees, or that the relationship between income and default risk remains unchanged in a real target population.

Extreme importance weights can substantially reduce effective sample size and make weighted estimates unstable.

### Conclusion

The analysis demonstrates that empirical conformal coverage and prediction-set efficiency can vary under synthetic changes in income composition. It also highlights the importance of monitoring importance-weight concentration and effective sample size when evaluating prediction uncertainty under potential population shifts.

The results provide an additional validation-only robustness analysis without accessing the independent test set or changing the original conformal calibration.

## Contribution 54: Synthetic Calibration Label-Noise Sensitivity Analysis

### Objective

This experiment evaluates how synthetic calibration-label corruption affects the empirical coverage and efficiency of Standard and Mondrian conformal prediction.

Only calibration labels were corrupted. Evaluation labels remained unchanged throughout the experiments.

### Experimental configuration

| Setting | Configuration |
|---|---:|
| Validation applicants | 49,202 |
| Calibration applicants | 24,601 |
| Evaluation applicants | 24,601 |
| Noise mechanisms | 3 |
| Noise rates | 0%, 1%, 2%, 5%, 10% |
| Replicates per scenario | 100 |
| Total simulation replicates | 1,500 |
| Conformal methods | Standard, Mondrian |
| Target coverage levels | 90%, 95% |
| Independent test set | Not accessed |

### Label-noise mechanisms

1. **Symmetric noise:** Calibration labels are randomly flipped in both directions.
2. **Asymmetric 0-to-1 noise:** Selected class 0 labels are changed to class 1.
3. **Asymmetric 1-to-0 noise:** Selected class 1 labels are changed to class 0.

Calibration nonconformity scores and quantiles were recomputed for every replicate.

### Baseline results

At zero label noise, the empirical results were:

| Method | Target coverage | Empirical coverage | Average set size |
|---|---:|---:|---:|
| Standard | 90% | 90.2280% | 1.4797 |
| Standard | 95% | 95.0287% | 1.6407 |
| Mondrian | 90% | 90.2240% | 1.5375 |
| Mondrian | 95% | 95.0734% | 1.7384 |

### Main observations

- All 1,500 simulation replicates completed successfully.
- Under symmetric 10% label noise, Standard empirical coverage increased to approximately 93.08% at the 90% target and 97.13% at the 95% target.
- Under symmetric noise, average prediction-set size also increased, reaching approximately 1.57 at the 90% target and 1.73 at the 95% target.
- Asymmetric 0-to-1 noise produced a noticeable increase in empirical coverage and prediction-set size.
- Asymmetric 1-to-0 noise produced smaller changes because the original default class represented a relatively small proportion of the calibration population.
- Mondrian and Standard conformal prediction responded differently to the noise mechanisms, particularly in classwise coverage.
- Higher empirical coverage under label noise should not automatically be interpreted as improved prediction quality because larger prediction sets can contribute to higher coverage.
- Observed results depend on the synthetic corruption mechanism and should not be interpreted as evidence of actual label-error rates in the original dataset.

### Generated reports

1. Overall replicate metrics:
   `reports/neural_network_conformal_label_noise_sensitivity_replicates.csv`
2. Classwise replicate metrics:
   `reports/neural_network_conformal_label_noise_sensitivity_classwise_replicates.csv`
3. Calibration quantiles:
   `reports/neural_network_conformal_label_noise_sensitivity_quantiles.csv`
4. Experiment-level audit:
   `reports/neural_network_conformal_label_noise_sensitivity_experiment_audit.csv`
5. Overall summary:
   `reports/neural_network_conformal_label_noise_sensitivity_summary.csv`
6. Classwise summary:
   `reports/neural_network_conformal_label_noise_sensitivity_classwise_summary.csv`
7. Quantile summary:
   `reports/neural_network_conformal_label_noise_sensitivity_quantile_summary.csv`
8. Audit results:
   `reports/neural_network_conformal_label_noise_sensitivity_audit.csv`

### Visualizations

1. Standard conformal coverage:
   `reports/figures/neural_network_conformal_label_noise_sensitivity_standard_coverage.png`
2. Standard prediction-set size:
   `reports/figures/neural_network_conformal_label_noise_sensitivity_standard_set_size.png`
3. Mondrian conformal coverage:
   `reports/figures/neural_network_conformal_label_noise_sensitivity_mondrian_coverage.png`
4. Mondrian prediction-set size:
   `reports/figures/neural_network_conformal_label_noise_sensitivity_mondrian_set_size.png`

### Implementation

`src/neural_network_conformal_label_noise_sensitivity.py`

### Audit and methodological limitations

- All 21 audit checks passed.
- Calibration and evaluation subsets contained 24,601 applicants each.
- No applicant overlap occurred between the calibration and evaluation subsets.
- Evaluation labels remained unchanged across all experiments.
- Calibration sample size remained constant.
- Conformal quantiles were recalculated for every noisy calibration replicate.
- The independent test set was not accessed.
- Reported percentile ranges describe simulation-replicate variability and are not confidence intervals for population coverage.
- Synthetic label corruption does not establish formal conformal coverage guarantees under noisy calibration labels.
- Previous adaptive use of validation data for model selection or tuning may weaken formal conformal guarantees.

---

## Contribution 55: Probability Calibration Transformations in Conformal Prediction

### Objective

This experiment investigates how post-hoc probability calibration transformations affect conformal prediction coverage, prediction-set efficiency, and classwise uncertainty behaviour.

Three probability methods were compared:

1. Original (uncalibrated probabilities)
2. Platt Scaling
3. Isotonic Regression

Each probability method was evaluated using:

- Standard Conformal Prediction
- Mondrian (class-conditional) Conformal Prediction

Target coverage levels were 90% and 95%, resulting in 12 experimental configurations.

### Experimental methodology

The original validation prediction dataset contained 49,202 applicants.

A stratified three-way split was used:

| Subset | Applicants | Purpose |
|---|---:|---|
| Calibration-fit | 19,680 | Fit Platt and Isotonic transformations |
| Conformal calibration | 14,761 | Calculate conformal nonconformity quantiles |
| Evaluation | 14,761 | Evaluate prediction sets |

All three subsets were disjoint.

Platt Scaling was fitted using logistic regression on the logit-transformed original probabilities. Isotonic Regression was fitted using original probabilities and observed validation labels.

Both transformations were fitted exclusively on the calibration-fit subset. The resulting transformations were applied separately to the conformal calibration and evaluation probabilities.

For each probability method, conformal quantiles were recalculated using the transformed probabilities.

Standard conformal prediction used a pooled calibration quantile, whereas Mondrian conformal prediction used separate class-specific quantiles.

### Evaluation metrics

The experiment evaluated:

- Empirical marginal coverage
- Average prediction-set size
- Singleton prediction-set rate
- Empty prediction-set rate
- Full prediction-set rate
- Classwise coverage
- Conformal calibration quantiles
- Applicant-level prediction-set membership

### Overall results

| Probability Method | Conformal Method | Target | Empirical Coverage | Average Set Size |
|---|---|---:|---:|---:|
| Original | Standard | 90% | 90.27% | 1.4730 |
| Original | Standard | 95% | 95.29% | 1.6416 |
| Original | Mondrian | 90% | 90.31% | 1.5361 |
| Original | Mondrian | 95% | 95.36% | 1.7330 |
| Platt Scaling | Standard | 90% | 90.32% | 0.9748 |
| Platt Scaling | Standard | 95% | 94.84% | 1.1138 |
| Platt Scaling | Mondrian | 90% | 90.31% | 1.5361 |
| Platt Scaling | Mondrian | 95% | 95.36% | 1.7330 |
| Isotonic Regression | Standard | 90% | 90.33% | 0.9749 |
| Isotonic Regression | Standard | 95% | 95.15% | 1.1317 |
| Isotonic Regression | Mondrian | 90% | 91.32% | 1.5903 |
| Isotonic Regression | Mondrian | 95% | 95.95% | 1.8127 |

### Classwise coverage findings

A substantial difference was observed between majority-class and minority-class coverage under Standard conformal prediction after probability calibration.

At the 90% target:

| Probability Method | Conformal Method | Class 0 Coverage | Class 1 Coverage |
|---|---|---:|---:|
| Original | Standard | 90.52% | 87.41% |
| Platt Scaling | Standard | 98.25% | 0.00% |
| Isotonic Regression | Standard | 98.25% | 0.17% |
| Original | Mondrian | 90.29% | 90.51% |
| Platt Scaling | Mondrian | 90.29% | 90.51% |
| Isotonic Regression | Mondrian | 91.18% | 92.86% |

The calibrated Standard methods produced much higher coverage for class 0 but extremely low coverage for class 1.

This demonstrates that marginal coverage and classwise coverage describe different properties of prediction-set reliability.

Mondrian conformal prediction substantially reduced this classwise imbalance by using separate calibration quantiles for each class.

### Quantile analysis

At the 90% target, the Standard calibration quantiles were:

| Probability Method | Standard Quantile |
|---|---:|
| Original | 0.681001 |
| Platt Scaling | 0.266592 |
| Isotonic Regression | 0.276471 |

For Platt Scaling, the corresponding Mondrian quantiles were:

- Class 0: 0.163676
- Class 1: 0.962742

The large difference between the class-specific quantiles explains why pooled Standard calibration can behave very differently across the two classes.

### Key research observations

1. Probability calibration transformations can substantially change conformal prediction-set behaviour.
2. Improved probability calibration does not automatically imply better classwise conformal coverage.
3. Standard conformal prediction can exhibit severe minority-class coverage imbalance even when marginal coverage is close to its target.
4. Mondrian conformal prediction addresses this issue by estimating class-specific quantiles.
5. Platt Scaling is strictly increasing in the original probability. Consequently, within each class, its nonconformity-score ordering is preserved. This explains why its Mondrian prediction sets match the Original method in this experiment.
6. Isotonic Regression is non-decreasing rather than necessarily strictly increasing. Tied transformed probabilities can therefore change finite-sample quantiles and prediction-set membership.
7. Smaller average prediction sets are not necessarily evidence of better uncertainty quality. Empty sets and classwise coverage must also be examined.

### Generated outputs

#### CSV reports

1. Overall experiment summary:
   `reports/neural_network_conformal_calibration_transformation_summary.csv`
2. Classwise coverage:
   `reports/neural_network_conformal_calibration_transformation_classwise.csv`
3. Conformal quantiles:
   `reports/neural_network_conformal_calibration_transformation_quantiles.csv`
4. Applicant-level prediction sets:
   `reports/neural_network_conformal_calibration_transformation_applicants.csv`
5. Audit results:
   `reports/neural_network_conformal_calibration_transformation_audit.csv`

#### Visualizations

1. Standard conformal coverage:
   `reports/figures/neural_network_conformal_calibration_transformation_standard_coverage.png`
2. Standard prediction-set size:
   `reports/figures/neural_network_conformal_calibration_transformation_standard_set_size.png`
3. Standard classwise coverage:
   `reports/figures/neural_network_conformal_calibration_transformation_standard_classwise_coverage.png`
4. Standard 90% prediction-set distribution:
   `reports/figures/neural_network_conformal_calibration_transformation_standard_90_distribution.png`
5. Standard 95% prediction-set distribution:
   `reports/figures/neural_network_conformal_calibration_transformation_standard_95_distribution.png`
6. Mondrian conformal coverage:
   `reports/figures/neural_network_conformal_calibration_transformation_mondrian_coverage.png`
7. Mondrian prediction-set size:
   `reports/figures/neural_network_conformal_calibration_transformation_mondrian_set_size.png`
8. Mondrian classwise coverage:
   `reports/figures/neural_network_conformal_calibration_transformation_mondrian_classwise_coverage.png`
9. Mondrian 90% prediction-set distribution:
   `reports/figures/neural_network_conformal_calibration_transformation_mondrian_90_distribution.png`
10. Mondrian 95% prediction-set distribution:
    `reports/figures/neural_network_conformal_calibration_transformation_mondrian_95_distribution.png`

### Implementation

`src/neural_network_conformal_calibration_transformation.py`

### Audit and methodological limitations

- All 21 audit checks passed.
- The three subsets were disjoint and contained both target classes.
- All 12 experimental configurations completed successfully.
- 24 classwise result rows and 18 quantile result rows were generated.
- Applicant-level output contained 177,132 records.
- No duplicate applicant configurations were detected.
- The independent test set was not accessed.
- The experiment evaluates empirical behaviour on held-out portions of the existing validation predictions; it does not establish performance on an independent test population.
- Previous adaptive use of validation data for model selection or tuning may weaken formal conformal guarantees.
- Marginal conformal coverage does not guarantee class-conditional coverage for Standard conformal prediction.
- The observed results should not be interpreted as proof of formal subgroup coverage guarantees.
- Calibration transformations were fitted using a separate subset from the conformal calibration and evaluation subsets.

---

## Contribution 56: Repeated-Split Stability of Probability Calibration Transformations in Conformal Prediction

### Objective

This experiment investigates whether probability calibration transformations produce stable conformal prediction behaviour across repeated stratified data splits.

Three probability methods were compared:

1. Original probabilities
2. Platt Scaling
3. Isotonic Regression

Two conformal approaches were evaluated:

- Standard Conformal Prediction
- Mondrian Conformal Prediction

Target coverage levels were 90% and 95%.

### Experimental design

- Input: `reports/neural_network_individual_predictions.csv`
- Total validation applicants: 49,202
- Random seeds: 7, 21, 42, 100, 2026
- Fit subset: 40%
- Conformal calibration subset: 30%
- Evaluation subset: 30%
- Split strategy: Stratified sampling
- Probability transformations were fitted using the fit subset.
- Conformal quantiles were estimated using the separate calibration subset.
- Prediction sets were evaluated on the evaluation subset.
- All three subsets were disjoint within each random seed.

The experiment produced 60 overall configurations:

5 seeds × 3 probability methods × 2 conformal methods × 2 coverage levels.

The independent test set was not accessed.

### Overall stability results

The following table presents mean empirical coverage and average prediction-set size across the five random seeds.

| Probability Method | Conformal Method | Target | Mean Coverage | Mean Set Size |
|---|---|---:|---:|---:|
| Original | Standard | 90% | 90.03% | 1.474 |
| Original | Standard | 95% | 95.06% | 1.639 |
| Original | Mondrian | 90% | 90.00% | 1.522 |
| Original | Mondrian | 95% | 95.09% | 1.708 |
| Platt Scaling | Standard | 90% | 90.02% | 0.971 |
| Platt Scaling | Standard | 95% | 95.00% | 1.124 |
| Platt Scaling | Mondrian | 90% | 90.00% | 1.522 |
| Platt Scaling | Mondrian | 95% | 95.09% | 1.708 |
| Isotonic Regression | Standard | 90% | 91.06% | 0.986 |
| Isotonic Regression | Standard | 95% | 95.24% | 1.139 |
| Isotonic Regression | Mondrian | 90% | 91.99% | 1.586 |
| Isotonic Regression | Mondrian | 95% | 96.15% | 1.815 |

### Classwise coverage stability

At the 90% target coverage level, mean classwise coverage across five seeds was:

| Probability Method | Conformal Method | Class 0 | Class 1 |
|---|---|---:|---:|
| Original | Standard | 90.34% | 86.46% |
| Platt Scaling | Standard | 97.93% | 0.00% |
| Isotonic Regression | Standard | 99.03% | 0.29% |
| Original | Mondrian | 90.06% | 89.26% |
| Platt Scaling | Mondrian | 90.06% | 89.26% |
| Isotonic Regression | Mondrian | 92.05% | 91.41% |

Standard conformal prediction with Platt Scaling and Isotonic Regression showed severe classwise coverage imbalance despite marginal coverage remaining close to the target.

Mondrian conformal prediction produced substantially more balanced classwise coverage.

### Stability observations

**1. Original probability stability**

Original Standard conformal prediction maintained mean coverage close to both nominal targets across five random splits.

Its 90% coverage ranged from 88.95% to 90.42%, while its 95% coverage ranged from 94.41% to 95.29%.

**2. Platt Scaling behaviour**

Platt Scaling with Standard conformal prediction maintained marginal coverage close to the nominal targets but showed severe classwise imbalance.

Platt Scaling with Mondrian conformal prediction produced the same results as the Original Mondrian method in this experiment.

This is consistent with strictly increasing Platt transformations preserving within-class nonconformity-score ordering.

**3. Isotonic Regression behaviour**

Isotonic Regression produced higher mean coverage and larger average prediction sets in several configurations.

Its Standard conformal method continued to show severe minority-class coverage imbalance.

Because isotonic transformations are non-decreasing rather than necessarily strictly increasing, tied probabilities can affect finite-sample score ordering and prediction-set membership.

**4. Prediction-set size stability**

For Original Standard conformal prediction:

- 90% target: mean set size 1.474, standard deviation 0.0074.
- 95% target: mean set size 1.639, standard deviation 0.0054.

For Original Mondrian conformal prediction:

- 90% target: mean set size 1.522, standard deviation 0.0111.
- 95% target: mean set size 1.708, standard deviation 0.0270.

**5. Important research finding**

Stable marginal coverage does not necessarily imply stable or balanced classwise coverage.

Probability calibration transformations should therefore be evaluated using marginal coverage, classwise coverage, prediction-set size, and variation across repeated splits.

Smaller prediction sets should not automatically be interpreted as better uncertainty estimates.

### Generated outputs

#### CSV reports

1. Overall experiment results:
   `reports/neural_network_conformal_calibration_transformation_stability_summary.csv`
2. Classwise results:
   `reports/neural_network_conformal_calibration_transformation_stability_classwise.csv`
3. Calibration quantiles:
   `reports/neural_network_conformal_calibration_transformation_stability_quantiles.csv`
4. Applicant-level prediction sets:
   `reports/neural_network_conformal_calibration_transformation_stability_applicants.csv`
5. Overall stability summary:
   `reports/neural_network_conformal_calibration_transformation_stability_stability_summary.csv`
6. Classwise stability summary:
   `reports/neural_network_conformal_calibration_transformation_stability_classwise_stability.csv`
7. Quantile stability summary:
   `reports/neural_network_conformal_calibration_transformation_stability_quantile_stability.csv`
8. Repeated split information:
   `reports/neural_network_conformal_calibration_transformation_stability_splits.csv`
9. Audit results:
   `reports/neural_network_conformal_calibration_transformation_stability_audit.csv`

#### Visualizations

1. Standard coverage stability:
   `reports/figures/neural_network_conformal_calibration_transformation_stability_standard_coverage_stability.png`
2. Mondrian coverage stability:
   `reports/figures/neural_network_conformal_calibration_transformation_stability_mondrian_coverage_stability.png`
3. Standard set-size stability:
   `reports/figures/neural_network_conformal_calibration_transformation_stability_standard_set_size_stability.png`
4. Mondrian set-size stability:
   `reports/figures/neural_network_conformal_calibration_transformation_stability_mondrian_set_size_stability.png`
5. Standard classwise stability:
   `reports/figures/neural_network_conformal_calibration_transformation_stability_standard_classwise_stability.png`
6. Mondrian classwise stability:
   `reports/figures/neural_network_conformal_calibration_transformation_stability_mondrian_classwise_stability.png`
7. Standard quantile stability:
   `reports/figures/neural_network_conformal_calibration_transformation_stability_standard_quantile_stability.png`
8. Mondrian quantile stability:
   `reports/figures/neural_network_conformal_calibration_transformation_stability_mondrian_quantile_stability.png`

### Implementation

`src/neural_network_conformal_calibration_transformation_stability.py`

### Audit and methodological limitations

- All 20 audit checks passed.
- Five random seeds were evaluated.
- All 60 experimental configurations completed successfully.
- 120 classwise result rows were generated.
- 90 calibration quantile rows were generated.
- 885,660 applicant-level configuration records were generated.
- All repeated-split subsets were disjoint within each seed.
- No duplicate experiment configurations or applicant configurations were detected.
- The independent test set was not accessed.
- Applicants may appear in evaluation subsets across different random seeds; therefore, repeated splits should not be treated as independent experiments.
- The results describe empirical stability on repeated splits of the existing validation predictions, not independent test-population performance.
- Previous adaptive use of validation data for model selection or tuning may weaken formal conformal guarantees.
- Empirical marginal coverage does not establish formal class-conditional coverage guarantees.
- The observed results should not be interpreted as proof of population-level subgroup coverage.
