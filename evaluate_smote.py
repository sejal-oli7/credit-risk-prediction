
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

print("Loading dataset...")

df = pd.read_csv("data/raw/application_train.csv")

X_train, X_val, y_train, y_val = split_data(df)

print("Loading saved SMOTE model...")

model = joblib.load("models/smote_logistic_regression.joblib")

print("Generating predictions...")

predictions = model.predict(X_val)
probabilities = model.predict_proba(X_val)[:, 1]

print("\n========== SMOTE MODEL EVALUATION ==========")

print("Accuracy:", accuracy_score(y_val, predictions))
print("Precision:", precision_score(y_val, predictions, zero_division=0))
print("Recall:", recall_score(y_val, predictions, zero_division=0))
print("F1 Score:", f1_score(y_val, predictions, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_val, probabilities))

print("\nClassification Report:")
print(classification_report(y_val, predictions, zero_division=0))
