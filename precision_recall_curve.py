
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    precision_recall_curve,
    average_precision_score,
    classification_report
)

from src.data_split import split_data
from src.model_training import train_logistic_regression


print("Loading dataset...")

df = pd.read_csv("data/raw/application_train.csv")

X_train, X_val, y_train, y_val = split_data(df)

print("Training Logistic Regression model...")

model = train_logistic_regression(X_train, y_train)

print("Generating probability predictions...")

y_prob = model.predict_proba(X_val)[:, 1]

# Calculate Precision-Recall values
precision, recall, thresholds = precision_recall_curve(
    y_val,
    y_prob
)

# Calculate Average Precision Score
average_precision = average_precision_score(y_val, y_prob)

print("\n========== PRECISION-RECALL RESULTS ==========")

print(f"Average Precision Score: {average_precision:.4f}")
print(f"Total thresholds: {len(thresholds)}")
print(f"Initial Precision: {precision[0]:.4f}")
print(f"Initial Recall: {recall[0]:.4f}")

print("\nClassification Report:")

predictions = model.predict(X_val)

print(
    classification_report(
        y_val,
        predictions,
        zero_division=0
    )
)

# Save Precision-Recall curve
Path("reports").mkdir(exist_ok=True)

plt.figure(figsize=(8, 6))

plt.plot(
    recall,
    precision,
    label=f"Logistic Regression (AP = {average_precision:.4f})"
)

# Baseline: proportion of positive samples
baseline = y_val.mean()

plt.axhline(
    y=baseline,
    linestyle="--",
    label=f"Baseline (Default Rate = {baseline:.4f})"
)

plt.xlabel("Recall")
plt.ylabel("Precision")
plt.title("Precision-Recall Curve - Logistic Regression")
plt.legend(loc="best")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/precision_recall_curve.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nPrecision-Recall curve saved to reports/precision_recall_curve.png")
