
"""
Confusion Matrix Analysis
Home Credit Default Risk Prediction
"""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    confusion_matrix,
    classification_report
)

from src.data_split import split_data
from src.model_training import train_logistic_regression


print("Loading dataset...")

df = pd.read_csv("data/raw/application_train.csv")

X_train, X_val, y_train, y_val = split_data(df)

print("Training Logistic Regression model...")

model = train_logistic_regression(X_train, y_train)

print("Generating predictions...")

predictions = model.predict(X_val)

cm = confusion_matrix(y_val, predictions)

print("\n========== CONFUSION MATRIX ==========")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_val,
    predictions,
    zero_division=0
))

print("\nTrue Negative:", cm[0, 0])
print("False Positive:", cm[0, 1])
print("False Negative:", cm[1, 0])
print("True Positive:", cm[1, 1])

Path("reports").mkdir(exist_ok=True)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=["No Default", "Default"]
)

display.plot(cmap="Blues", values_format="d")

plt.title("Logistic Regression - Confusion Matrix")
plt.tight_layout()

plt.savefig(
    "reports/confusion_matrix.png",
    dpi=300,
    bbox_inches="tight"
)

print("\nConfusion matrix saved to reports/confusion_matrix.png")

plt.show()
