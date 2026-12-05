
"""
Cross-Validation Results Visualization
Compares Logistic Regression, Random Forest,
and Gradient Boosting using 5-Fold CV metrics.
"""

import pandas as pd
import matplotlib.pyplot as plt
from pathlib import Path

# Load cross-validation comparison results
input_path = Path("reports/cross_validation_comparison.csv")
output_path = Path("reports/cross_validation_comparison.png")

df = pd.read_csv(input_path)

# Metrics to visualize
metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

# Create visualization
ax = df.set_index("Model")[metrics].plot(
    kind="bar",
    figsize=(12, 7),
    width=0.8
)

plt.title("5-Fold Cross-Validation Model Comparison")
plt.xlabel("Machine Learning Models")
plt.ylabel("Average Score")
plt.ylim(0, 1)
plt.xticks(rotation=15, ha="right")
plt.legend(title="Evaluation Metrics")
plt.grid(axis="y", linestyle="--", alpha=0.5)
plt.tight_layout()

# Save chart
output_path.parent.mkdir(exist_ok=True)
plt.savefig(output_path, dpi=300, bbox_inches="tight")

print("Cross-validation visualization saved:", output_path)

