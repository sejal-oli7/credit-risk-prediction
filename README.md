# Credit Risk Prediction System

An end-to-end Machine Learning project that predicts the likelihood of loan repayment difficulties using the Home Credit Default Risk dataset.

## Project Overview

The goal of this project is to analyze financial applicant data and develop machine learning models that can identify applicants who may experience difficulties repaying loans.

The project covers data exploration, preprocessing, feature engineering, handling class imbalance, model training, evaluation, and performance comparison.

## Objectives

- Perform Exploratory Data Analysis (EDA).
- Analyze numerical and categorical features.
- Handle missing values and preprocess data.
- Perform feature engineering.
- Address class imbalance using SMOTE.
- Train and evaluate multiple machine learning models.
- Compare models using classification metrics.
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
5. Gradient Boosting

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

### Model Comparison Results

| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Gradient Boosting | 91.97% | 60.00% | 1.51% | 2.95% | 75.78% |
| Logistic Regression | 68.93% | 16.08% | 67.55% | 25.98% | 74.59% |
| SMOTE Logistic Regression | 84.00% | 22.77% | 41.05% | 29.29% | 74.32% |
| Random Forest | 70.62% | 16.34% | 64.09% | 26.05% | 73.77% |
| Decision Tree | 66.57% | 14.58% | 64.65% | 23.79% | 70.63% |

*Note: These are exploratory results collected from previous model evaluation runs. They should be re-evaluated using the same data split and preprocessing pipeline before making a final model selection.*

### Key Observations

- Gradient Boosting achieved the highest ROC-AUC score (75.78%), but its recall was very low.
- SMOTE Logistic Regression achieved the highest F1 score (29.29%) among the compared models.
- Logistic Regression achieved the highest recall (67.55%) in this comparison.
- The dataset's class imbalance makes recall, precision, and F1 score particularly important.
- No single model is best for every evaluation metric.

## Project Structure
```
credit-risk-prediction/
│
├── data/
├── models/
│   ├── decision_tree_pipeline.joblib
│   ├── logistic_regression_pipeline.joblib
│   ├── random_forest_pipeline.joblib
│   ├── smote_logistic_regression.joblib
│   └── tuned_logistic_regression.joblib
│
├── notebooks/
├── reports/
│
├── src/
│   ├── __init__.py
│   ├── categorical_encoding.py
│   ├── data_split.py
│   ├── decision_tree.py
│   ├── feature_engineering.py
│   ├── feature_importance.py
│   ├── gradient_boosting.py
│   ├── missing_value_preprocessing.py
│   ├── model_comparison.py
│   ├── model_training.py
│   ├── random_forest.py
│   ├── smote_model.py
│   └── train_gradient_boosting.py
│
├── categorical_analysis.py
├── categorical_visualization.py
├── check_dataset.py
├── confusion_matrix.py
├── correlation_analysis.py
├── evaluate_smote.py
├── main.py
├── missing_values.py
├── numerical_analysis.py
├── precision_recall_curve.py
├── roc_curve.py
├── target_analysis.py
├── threshold_analysis.py
├── train_baseline.py
├── train_decision_tree.py
├── train_random_forest.py
├── train_smote.py
├── tune_logistic_regression.py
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
```

## Future Improvements

- Perform consistent model evaluation using a fixed train-validation-test split.
- Experiment with advanced imbalanced-learning techniques.
- Tune classification thresholds based on business requirements.
- Explore XGBoost, LightGBM, and other boosting algorithms.
- Improve model interpretability using SHAP.
- Build a prediction API and user interface.
- Deploy the model as a web application.

## Disclaimer

This project is developed for educational and research purposes. Predictions are experimental and should not be used as the sole basis for real-world loan approval or financial decisions.

## Author

**Sejal Oli**

- GitHub: [sejal-oli7](https://github.com/sejal-oli7)
- LinkedIn: [Sejal Oli](https://www.linkedin.com/in/sejal-oli-56bab932a/)
