
"""
Classification Threshold Analysis
Home Credit Default Risk Prediction
"""

from pathlib import Path

import pandas as pd

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score
)

from src.data_split import split_data
from src.model_training import train_logistic_regression
print("Loading dataset...")

df = pd.read_csv("data/raw/application_train.csv")

X_train, X_val, y_train, y_val = split_data(df)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

print("\nTraining Logistic Regression model...")

model = train_logistic_regression(X_train, y_train)

print("\nGenerating prediction probabilities...")

probabilities = model.predict_proba(X_val)[:, 1]

thresholds = [0.2, 0.3, 0.4, 0.5, 0.6]

results = []

print("\n========== THRESHOLD ANALYSIS ==========")

for threshold in thresholds:

    predictions = (probabilities >= threshold).astype(int)

    accuracy = accuracy_score(y_val, predictions)
    precision = precision_score(
        y_val, predictions, zero_division=0
    )
    recall = recall_score(
        y_val, predictions, zero_division=0
    )
    f1 = f1_score(
        y_val, predictions, zero_division=0
    )

    results.append({
        "Threshold": threshold,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print(f"\nThreshold: {threshold}")
    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

print("\nROC-AUC:", roc_auc_score(y_val, probabilities))

results_df = pd.DataFrame(results)

Path("reports").mkdir(exist_ok=True)

results_df.to_csv(
    "reports/threshold_comparison.csv",
    index=False
)

print("\n========== THRESHOLD COMPARISON ==========")
print(results_df.to_string(index=False))

print("\nResults saved to reports/threshold_comparison.csv")
print("\nThreshold analysis completed!")
