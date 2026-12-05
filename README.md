
# Credit Risk Prediction System

An end-to-end Machine Learning project that predicts the likelihood of loan repayment difficulties using the Home Credit Default Risk dataset.

## Project Overview

The goal of this project is to analyze financial applicant data and develop machine learning models that can identify applicants who may experience difficulties repaying loans.

The project covers data exploration, preprocessing, feature engineering, handling class imbalance, model training, evaluation, cross-validation, and performance comparison.

## Objectives

- Perform Exploratory Data Analysis (EDA).
- Analyze numerical and categorical features.
- Handle missing values and preprocess data.
- Perform feature engineering.
- Address class imbalance using SMOTE and class weighting.
- Train and evaluate multiple machine learning models.
- Compare models using classification metrics.
- Perform hyperparameter tuning.
- Evaluate model stability using cross-validation.
- Analyze feature importance and classification thresholds.

## Dataset

**Home Credit Default Risk Dataset**

- Source: [Kaggle - Home Credit Default Risk](https://www.kaggle.com/competitions/home-credit-default-risk/data)
- Training dataset: `application_train.csv`
- Dataset shape: 307,511 rows and 122 columns.
- Target column: `TARGET`

### Target Distribution

- `0`: No payment difficulties (91.93%)
- `1`: Payment difficulties (8.07%)

The dataset is highly imbalanced, so accuracy alone is not sufficient for evaluating model performance.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Imbalanced-learn
- Jupyter Notebook
- uv

## Machine Learning Models

The following models have been explored:

1. Logistic Regression
2. Decision Tree
3. Random Forest
4. SMOTE Logistic Regression
5. SMOTENC Logistic Regression
6. Gradient Boosting
7. Gradient Boosting with Balanced Class Weights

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
- Cross-Validation

### Model Comparison Results

The following table shows results from previous model evaluation runs.

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting | 91.97% | 60.00% | 1.51% | 2.95% | 75.78% |
| Logistic Regression | 68.93% | 16.08% | 67.55% | 25.98% | 74.59% |
| SMOTE Logistic Regression | 84.00% | 22.77% | 41.05% | 29.29% | 74.32% |
| Random Forest | 70.62% | 16.34% | 64.09% | 26.05% | 73.77% |
| Decision Tree | 66.57% | 14.58% | 64.65% | 23.79% | 70.63% |

**Note:** These are exploratory results from previous model evaluation runs. They are reported separately from the cross-validation results below because model configurations and evaluation runs may differ.

### Key Observations

- Gradient Boosting achieved the highest ROC-AUC score (75.78%) in the earlier comparison, but its recall was very low.
- SMOTE Logistic Regression achieved the highest F1 score (29.29%) in that comparison.
- Logistic Regression achieved the highest recall (67.55%) in that comparison.
- Class imbalance makes precision, recall, and F1 score particularly important.
- No single model is best for every evaluation metric.

## Cross-Validation Results

Stratified 5-Fold Cross-Validation was performed to evaluate model stability and consistency.

Three models were evaluated:

- Logistic Regression
- Random Forest
- Gradient Boosting with Balanced Class Weights

### 5-Fold Cross-Validation Comparison

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting (Balanced) | 69.83% | 16.54% | 67.66% | 26.58% | **75.45%** |
| Logistic Regression | 68.03% | 15.64% | 67.27% | 25.37% | 73.98% |
| Random Forest | **70.32%** | 16.10% | 63.55% | 25.69% | 73.44% |

### Cross-Validation Findings

- Gradient Boosting (Balanced) achieved the highest ROC-AUC (75.45%).
- Gradient Boosting (Balanced) achieved the highest F1 Score (26.58%).
- Gradient Boosting (Balanced) also achieved the highest recall (67.66%).
- Random Forest achieved the highest average accuracy (70.32%).
- Logistic Regression achieved a recall of 67.27%, close to Gradient Boosting.
- All three models showed relatively consistent performance across the five folds.

### Cross-Validation Methodology

- Validation strategy: Stratified 5-Fold Cross-Validation.
- Number of folds: 5.
- Shuffling: Enabled.
- Random state: 42.
- Evaluation metrics: Accuracy, Precision, Recall, F1 Score, and ROC-AUC.
- Cross-validation was performed on the training portion of the dataset.
- The separate validation set was not used during cross-validation.


### Additional Experiment: SMOTE Cross-Validation

SMOTE Logistic Regression was previously evaluated using a separate training-validation experiment.

A 5-Fold Cross-Validation experiment was also attempted to investigate model stability. However, due to the computational cost of repeatedly applying SMOTE to the large training dataset, the experiment was discontinued.

Therefore, SMOTE Cross-Validation results are not included in the final cross-validation comparison.


**Note:** Model-specific hyperparameters and preprocessing pipelines differ. Therefore, this comparison provides a practical evaluation rather than a perfectly controlled hyperparameter comparison.

## Class Imbalance Analysis

The target variable is highly imbalanced, with approximately 91.93% negative cases and 8.07% positive cases.

Experiments were performed using:

- Class weighting (`class_weight="balanced"`)
- SMOTE (Synthetic Minority Over-sampling Technique)
- SMOTENC (SMOTE for mixed numerical and categorical data)

These experiments help evaluate how different imbalance-handling techniques affect model performance, especially recall and F1 score.

## Hyperparameter Tuning

Random Forest hyperparameter experiments were performed using different configurations of:

- Number of estimators
- Maximum tree depth
- Minimum samples split
- Minimum samples leaf

The experiments compared model performance using accuracy, precision, recall, F1 score, and ROC-AUC.

## Feature Engineering

Additional financial ratio features were created to capture relationships between applicant income, credit amount, and payment obligations.

These engineered features aim to provide additional information about an applicant's financial capacity.

## Project Structure

```text
credit-risk-prediction/
│
├── data/
│   └── raw/
│
├── models/
│
├── notebooks/
│
├── reports/
│   ├── class_imbalance_distribution.png
│   ├── class_weight_comparison.csv
│   ├── random_forest_tuning.csv
│   ├── smotenc_results.csv
│   ├── final_model_comparison.csv
│   ├── logistic_regression_cross_validation.csv
│   ├── random_forest_cross_validation.csv
│   ├── gradient_boosting_cross_validation.csv
│   └── cross_validation_comparison.csv
│
├── src/
│   ├── __init__.py
│   ├── categorical_encoding.py
│   ├── data_split.py
│   ├── decision_tree.py
│   ├── feature_engineering.py
│   ├── feature_importance.py
│   ├── gradient_boosting.py
│   ├── gradient_boosting_experiment.py
│   ├── gradient_boosting_cross_validation.py
│   ├── missing_value_preprocessing.py
│   ├── model_comparison.py
│   ├── model_training.py
│   ├── random_forest.py
│   ├── random_forest_tuning.py
│   ├── random_forest_cross_validation.py
│   ├── smote_model.py
│   ├── smotenc_model.py
│   ├── smotenc_experiment.py
│   ├── class_imbalance_analysis.py
│   ├── class_weight_experiment.py
│   ├── cross_validation.py
│   └── cross_validation_comparison.py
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

### 4. Run the project

Run scripts from the project root directory.

For example:

```bash
uv run python train_baseline.py
```

Run modules inside `src/` using Python module syntax:

```bash
uv run python -m src.feature_importance
uv run python -m src.feature_engineering
uv run python -m src.train_gradient_boosting
uv run python -m src.model_comparison
uv run python -m src.cross_validation
uv run python -m src.random_forest_cross_validation
uv run python -m src.gradient_boosting_cross_validation
uv run python -m src.cross_validation_comparison
```

## Future Improvements

- Perform consistent model evaluation using a fixed train-validation-test split.
- Experiment with advanced imbalanced-learning techniques.
- Tune classification thresholds based on business requirements.
- Explore XGBoost, LightGBM, and other boosting algorithms.
- Improve model interpretability using SHAP.
- Explore neural networks for credit risk prediction.
- Build a prediction API and user interface.
- Deploy the model as a web application.

## Disclaimer

This project is developed for educational and research purposes. Predictions are experimental and should not be used as the sole basis for real-world loan approval or financial decisions.

## Author

**Sejal Oli**

- GitHub: [sejal-oli7](https://github.com/sejal-oli7)
- LinkedIn: [Sejal Oli](https://www.linkedin.com/in/sejal-oli-56bab932a/)
