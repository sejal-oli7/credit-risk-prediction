
"""
Train SMOTE Logistic Regression Model
Home Credit Default Risk Prediction
"""

from pathlib import Path

import joblib
import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    classification_report
)

from src.data_split import split_data
from src.smote_model import train_smote_model


print("Loading dataset...")

df = pd.read_csv("data/raw/application_train.csv")

X_train, X_val, y_train, y_val = split_data(df)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

print("\nOriginal training class distribution:")
print(y_train.value_counts())

print("\nTraining SMOTE Logistic Regression...")

model = train_smote_model(X_train, y_train)

print("\nGenerating predictions...")

predictions = model.predict(X_val)
probabilities = model.predict_proba(X_val)[:, 1]

print("\n========== SMOTE MODEL EVALUATION ==========")

print("Accuracy:", accuracy_score(y_val, predictions))
print("Precision:", precision_score(y_val, predictions, zero_division=0))
print("Recall:", recall_score(y_val, predictions, zero_division=0))
print("F1 Score:", f1_score(y_val, predictions, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_val, probabilities))

print("\nClassification Report:")
print(classification_report(
    y_val,
    predictions,
    zero_division=0
))

Path("models").mkdir(exist_ok=True)

model_path = Path("models/smote_logistic_regression.joblib")
joblib.dump(model, model_path)

print("\nModel saved at:", model_path)
print("\nSMOTE training completed!")
