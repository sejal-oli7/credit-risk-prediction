
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

from sklearn.metrics import (
    roc_curve,
    roc_auc_score,
    auc
)

from src.data_split import split_data
from src.model_training import train_logistic_regression


print("Loading dataset...")

df = pd.read_csv("data/raw/application_train.csv")

X_train, X_val, y_train, y_val = split_data(df)

print("Training Logistic Regression model...")

model = train_logistic_regression(X_train, y_train)

print("Generating probability predictions...")

# Probability of class 1 (payment difficulties)
y_prob = model.predict_proba(X_val)[:, 1]

# Calculate ROC curve values
fpr, tpr, thresholds = roc_curve(y_val, y_prob)

# Calculate ROC-AUC score
roc_auc = roc_auc_score(y_val, y_prob)

print("\n========== ROC CURVE RESULTS ==========")
print(f"ROC-AUC Score: {roc_auc:.4f}")

print(f"Total thresholds: {len(thresholds)}")
print(f"False Positive Rate at first threshold: {fpr[0]:.4f}")
print(f"True Positive Rate at first threshold: {tpr[0]:.4f}")

print("\nROC Curve Analysis:")

# Save ROC curve
Path("reports").mkdir(exist_ok=True)

plt.figure(figsize=(8, 6))

plt.plot(
    fpr,
    tpr,
    label=f"Logistic Regression (AUC = {roc_auc:.4f})"
)

# Random classifier reference line
plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--",
    label="Random Classifier"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve - Logistic Regression")
plt.legend(loc="lower right")
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "reports/roc_curve.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nROC curve saved to reports/roc_curve.png")
