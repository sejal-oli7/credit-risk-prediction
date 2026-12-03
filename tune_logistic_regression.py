
"""
Logistic Regression Hyperparameter Tuning
Home Credit Default Risk Prediction
"""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.model_selection import GridSearchCV
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.data_split import split_data
from src.model_training import create_logistic_regression_pipeline


print("Loading dataset...")

df = pd.read_csv("data/raw/application_train.csv")

X_train, X_val, y_train, y_val = split_data(df)

# Use a smaller stratified training sample for initial tuning
X_tune = X_train.sample(
    n=60000,
    random_state=42
)
y_tune = y_train.loc[X_tune.index]

print("Tuning samples:", len(X_tune))
print("Validation samples:", len(X_val))

pipeline = create_logistic_regression_pipeline(X_tune)

param_grid = {
    "classifier__C": [0.01, 0.1, 1.0],
    "classifier__class_weight": ["balanced", None],
    "classifier__max_iter": [500]
}

search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    scoring="roc_auc",
    cv=3,
    n_jobs=1,
    verbose=2
)

print("\nStarting hyperparameter tuning...")

search.fit(X_tune, y_tune)

print("\nBest parameters:")
print(search.best_params_)

print("\nBest cross-validation ROC-AUC:")
print(search.best_score_)

best_model = search.best_estimator_

print("\nEvaluating on validation data...")

predictions = best_model.predict(X_val)
probabilities = best_model.predict_proba(X_val)[:, 1]

print("\n========== TUNED MODEL EVALUATION ==========")

print("Accuracy:", accuracy_score(y_val, predictions))
print("Precision:", precision_score(y_val, predictions, zero_division=0))
print("Recall:", recall_score(y_val, predictions, zero_division=0))
print("F1 Score:", f1_score(y_val, predictions, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_val, probabilities))

Path("models").mkdir(exist_ok=True)

model_path = Path("models/tuned_logistic_regression.joblib")
joblib.dump(best_model, model_path)

print("\nTuned model saved at:", model_path)
print("\nHyperparameter tuning completed!")
