"""
Train Decision Tree Model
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
from src.decision_tree import train_decision_tree


print("Loading dataset...")

df = pd.read_csv("data/raw/application_train.csv")

print("Dataset shape:", df.shape)


print("\nSplitting dataset...")

X_train, X_val, y_train, y_val = split_data(df)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))


print("\nTraining Decision Tree model...")

model = train_decision_tree(
    X_train,
    y_train
)


print("\nGenerating predictions...")

y_predictions = model.predict(X_val)
y_probabilities = model.predict_proba(X_val)[:, 1]


print("\n========== DECISION TREE EVALUATION ==========")

print("Accuracy:", accuracy_score(y_val, y_predictions))
print("Precision:", precision_score(y_val, y_predictions, zero_division=0))
print("Recall:", recall_score(y_val, y_predictions, zero_division=0))
print("F1 Score:", f1_score(y_val, y_predictions, zero_division=0))
print("ROC-AUC:", roc_auc_score(y_val, y_probabilities))

print("\nClassification Report:")
print(
    classification_report(
        y_val,
        y_predictions,
        zero_division=0
    )
)


Path("models").mkdir(exist_ok=True)

model_path = Path("models/decision_tree_pipeline.joblib")

joblib.dump(model, model_path)


print("\n========== DECISION TREE RESULTS ==========")

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Model saved at:", model_path)

print("\nDecision Tree training completed successfully!")