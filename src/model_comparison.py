
"""
Model Comparison
Home Credit Default Risk Prediction

Compares five trained classification models.
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


print("Loading existing model comparison results...")

comparison_path = Path("reports/model_comparison.csv")

# Load previously evaluated models
existing_results = pd.read_csv(comparison_path)

# Results from SMOTE Logistic Regression and Gradient Boosting
new_results = pd.DataFrame([
    {
        "Model": "SMOTE Logistic Regression",
        "Accuracy": 0.840024,
        "Precision": 0.227709,
        "Recall": 0.410473,
        "F1 Score": 0.292921,
        "ROC-AUC": 0.743190
    },
    {
        "Model": "Gradient Boosting",
        "Accuracy": 0.9197,
        "Precision": 0.6000,
        "Recall": 0.0151,
        "F1 Score": 0.0295,
        "ROC-AUC": 0.7578
    }
])

# Remove old copies if the script is run again
existing_results = existing_results[
    ~existing_results["Model"].isin(
        new_results["Model"]
    )
]

# Combine all model results
comparison = pd.concat(
    [existing_results, new_results],
    ignore_index=True
)

# Sort by ROC-AUC
comparison = comparison.sort_values(
    by="ROC-AUC",
    ascending=False
).reset_index(drop=True)

# Display comparison
print("\n========== COMPLETE MODEL COMPARISON ==========")

print(
    comparison.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

# Save updated comparison
comparison.to_csv(
    comparison_path,
    index=False
)

print("\nComparison saved to reports/model_comparison.csv")

# Visualize ROC-AUC comparison
plt.figure(figsize=(10, 6))

plt.barh(
    comparison["Model"],
    comparison["ROC-AUC"]
)

plt.xlabel("ROC-AUC Score")
plt.ylabel("Machine Learning Models")
plt.title("Model Performance Comparison - ROC-AUC")
plt.xlim(0, 1)
plt.gca().invert_yaxis()

plt.tight_layout()

plt.savefig(
    "reports/model_comparison.png",
    dpi=300,
    bbox_inches="tight"
)

print("Graph saved to reports/model_comparison.png")

print("\nModel comparison completed successfully!")
