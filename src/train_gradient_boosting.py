
from pathlib import Path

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
from src.gradient_boosting import train_gradient_boosting


print("Loading dataset...")

df = pd.read_csv("data/raw/application_train.csv")

print("Dataset shape:", df.shape)

print("\nSplitting dataset...")

X_train, X_val, y_train, y_val = split_data(df)

print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))

print("\nTraining Gradient Boosting model...")

model = train_gradient_boosting(X_train, y_train)

print("\nGenerating predictions...")

predictions = model.predict(X_val)
probabilities = model.predict_proba(X_val)[:, 1]

accuracy = accuracy_score(y_val, predictions)
precision = precision_score(y_val, predictions, zero_division=0)
recall = recall_score(y_val, predictions, zero_division=0)
f1 = f1_score(y_val, predictions, zero_division=0)
roc_auc = roc_auc_score(y_val, probabilities)

print("\n========== GRADIENT BOOSTING RESULTS ==========")

print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")
print(f"ROC-AUC:   {roc_auc:.4f}")

print("\nClassification Report:")
print(classification_report(y_val, predictions, zero_division=0))

Path("reports").mkdir(exist_ok=True)

results = pd.DataFrame([{
    "Model": "HistGradientBoosting",
    "Accuracy": accuracy,
    "Precision": precision,
    "Recall": recall,
    "F1 Score": f1,
    "ROC-AUC": roc_auc
}])

results.to_csv(
    "reports/gradient_boosting_metrics.csv",
    index=False
)

print("\nMetrics saved to reports/gradient_boosting_metrics.csv")
print("Gradient Boosting evaluation completed!")
