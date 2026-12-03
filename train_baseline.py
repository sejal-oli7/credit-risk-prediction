
"""
Train Logistic Regression Baseline Model
Home Credit Default Risk Prediction
"""

from pathlib import Path

import joblib
import pandas as pd

from src.data_split import split_data
from src.model_training import train_logistic_regression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

# 1. Load dataset
print("Loading dataset...")

df = pd.read_csv("data/raw/application_train.csv")

print("Dataset shape:", df.shape)


# 2. Split features and target
print("\nSplitting dataset...")

X_train, X_val, y_train, y_val = split_data(df)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))


# 3. Train Logistic Regression
print("\nTraining Logistic Regression model...")

model = train_logistic_regression(
    X_train,
    y_train
)


# 4. Generate validation predictions
print("\nGenerating validation predictions...")

y_predictions = model.predict(X_val)

print("Prediction samples:", len(y_predictions))
y_probabilities = model.predict_proba(X_val)[:, 1]

print("\n========== MODEL EVALUATION ==========")

print("Accuracy:", accuracy_score(y_val, y_predictions))
print("Precision:", precision_score(y_val, y_predictions))
print("Recall:", recall_score(y_val, y_predictions))
print("F1 Score:", f1_score(y_val, y_predictions))
print("ROC-AUC:", roc_auc_score(y_val, y_probabilities))

print("\nClassification Report:")
print(classification_report(y_val, y_predictions))


# 5. Save trained model
Path("models").mkdir(exist_ok=True)

model_path = Path("models/logistic_regression_pipeline.joblib")

joblib.dump(model, model_path)


# 6. Display results
print("\n========== BASELINE MODEL RESULTS ==========")

print("Model: Logistic Regression")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Predictions generated:", len(y_predictions))
print("Model saved at:", model_path)

print("\nLogistic Regression training completed successfully!")
