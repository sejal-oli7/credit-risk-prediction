# Credit Risk Prediction System

An end-to-end Machine Learning project that predicts the likelihood of loan repayment difficulties using the **Home Credit Default Risk** dataset.

## Project Overview

The goal of this project is to analyze financial applicant data and develop machine learning models that can identify applicants who may experience difficulties repaying loans.

The project covers the complete machine learning workflow, including exploratory data analysis, data quality validation, preprocessing, feature engineering, class imbalance handling, model training, hyperparameter tuning, cross-validation, threshold optimization, model calibration, error analysis, and explainability.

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
- Explore model explainability using SHAP.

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
- Stratified train-validation splitting.
- Feature engineering.

The dataset is divided into 80% training data and 20% validation data using stratification and random state 42.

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

Feature selection was fitted using the training data to avoid using validation labels during selection.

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

### Final Model Comparison

The following results are from the reported validation experiments.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression (Balanced) | 66.37% | 15.27% | 69.61% | 25.05% | 74.28% |
| Decision Tree | 66.57% | 14.58% | 64.65% | 23.79% | 70.63% |
| Random Forest | 70.62% | 16.34% | 64.09% | 26.05% | 73.77% |
| SMOTE Logistic Regression | 84.41% | 23.04% | 39.82% | 29.19% | 74.20% |
| Gradient Boosting (Balanced) | 69.98% | 16.68% | 68.06% | 26.80% | **75.82%** |

Among these reported configurations, **Gradient Boosting with Balanced Class Weights achieved the highest ROC-AUC of 75.82%**.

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

## Hyperparameter Tuning

Random Forest experiments compared different configurations of:

- Number of estimators
- Maximum tree depth
- Minimum samples per leaf

Among the three tested configurations, the model with 100 estimators, maximum depth 12, and minimum samples per leaf 50 achieved the highest ROC-AUC.

This is the best configuration among those tested, not necessarily the globally optimal configuration.

## Decision Threshold Analysis

The default classification threshold of 0.50 was compared with thresholds ranging from 0.10 to 0.90.

| Metric | Threshold 0.50 | Threshold 0.65 |
|---|---:|---:|
| Accuracy | 69.98% | 83.90% |
| Precision | 16.68% | 23.69% |
| Recall | 68.06% | 44.75% |
| F1 Score | 26.80% | **30.98%** |

Threshold 0.65 achieved the highest F1 score among the tested thresholds.

However, recall decreased from 68.06% to 44.75%. This means the higher threshold identifies fewer actual applicants with payment difficulties.

The threshold of 0.65 is a validation-selected candidate, not a confirmed production threshold.

## Model Calibration

The balanced Gradient Boosting model was evaluated using a calibration curve.

- Brier Score: 0.196006
- Number of probability bins: 10

The predicted probabilities were generally higher than the observed positive frequencies across the bins. For example, one bin had a mean predicted probability of approximately 0.909 and an observed positive frequency of approximately 0.649.

This suggests that the model may overestimate default risk. Further calibration work is needed before treating its probabilities as reliable real-world risk estimates.

## Prediction Error Analysis

At the default threshold of 0.50, the validation confusion matrix was:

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
| `gradient_boosting_thresholds.csv` | Threshold comparison results |
| `gradient_boosting_threshold_performance.png` | Threshold performance visualization |
| `model_calibration.csv` | Calibration results |
| `model_calibration.png` | Calibration curve |
| `error_analysis.csv` | Prediction error metrics |
| `fp_fn_profile_comparison.csv` | False positive and false negative profile comparison |
| `shap_feature_importance.csv` | SHAP feature importance |
| `shap_feature_importance.png` | SHAP feature importance visualization |
| `final_evaluation_report.md` | Complete final model evaluation report |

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
│   ├── feature_engineering.py
│   ├── feature_selection.py
│   ├── gradient_boosting.py
│   ├── random_forest.py
│   ├── model_comparison.py
│   ├── model_calibration_analysis.py
│   ├── error_analysis.py
│   ├── shap_explainability.py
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

Individual scripts may require the dataset and dependencies to be available.

## Limitations and Future Improvements

- The dataset is imbalanced, with approximately 8.07% positive cases.
- The validation dataset was reused for several model comparisons and threshold experiments.
- Selecting a threshold using the same validation data can lead to optimistic performance estimates.
- Independent test-set evaluation is still required.
- Probability calibration needs further improvement.
- SHAP analysis needs a larger and more representative sample with better categorical handling.
- IQR-based outlier detection can flag legitimate binary and ordinal values.
- The models have not been tested in a real lending environment.

Future work:

- Perform independent test-set evaluation.
- Explore calibration techniques.
- Investigate cost-sensitive threshold selection.
- Experiment with XGBoost and LightGBM.
- Improve explainability methodology.
- Explore neural networks for credit-risk prediction.
- Build a prediction API and user interface.

## Disclaimer

This project is developed for educational and research purposes. Predictions are experimental and should not be used as the sole basis for real-world loan approval or financial decisions.

## Author

**Sejal Oli**

- GitHub: [sejal-oli7](https://github.com/sejal-oli7)
- LinkedIn: [Sejal Oli](https://www.linkedin.com/in/sejal-oli-56bab932a/)
