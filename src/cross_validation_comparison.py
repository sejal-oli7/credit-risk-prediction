
"""
Cross-Validation Comparison
Logistic Regression vs Random Forest vs Gradient Boosting
"""

import pandas as pd
from pathlib import Path


# 1. Define CV result files
files = {
    "Logistic Regression": "reports/logistic_regression_cross_validation.csv",
    "Random Forest": "reports/random_forest_cross_validation.csv",
    "Gradient Boosting Balanced": "reports/gradient_boosting_cross_validation.csv"
}


# 2. Load and calculate average metrics
comparison = []

for model_name, file_path in files.items():

    df = pd.read_csv(file_path)

    comparison.append({
        "Model": model_name,
        "Accuracy": df["Accuracy"].mean(),
        "Precision": df["Precision"].mean(),
        "Recall": df["Recall"].mean(),
        "F1 Score": df["F1 Score"].mean(),
        "ROC-AUC": df["ROC-AUC"].mean()
    })


# 3. Create comparison DataFrame
comparison_df = pd.DataFrame(comparison)


# 4. Sort by ROC-AUC
comparison_df = comparison_df.sort_values(
    by="ROC-AUC",
    ascending=False
)


# 5. Display results
print("\n========== CROSS-VALIDATION MODEL COMPARISON ==========")

print(
    comparison_df.to_string(
        index=False,
        formatters={
            "Accuracy": "{:.4f}".format,
            "Precision": "{:.4f}".format,
            "Recall": "{:.4f}".format,
            "F1 Score": "{:.4f}".format,
            "ROC-AUC": "{:.4f}".format
        }
    )
)


# 6. Identify best models
print("\n========== BEST MODEL BY METRIC ==========")

for metric in ["Accuracy", "Precision", "Recall", "F1 Score", "ROC-AUC"]:

    best_index = comparison_df[metric].idxmax()
    best_model = comparison_df.loc[best_index, "Model"]

    print(f"{metric:12}: {best_model}")


# 7. Save comparison
Path("reports").mkdir(exist_ok=True)

output_path = "reports/cross_validation_comparison.csv"

comparison_df.to_csv(output_path, index=False)

print("\nComparison saved:", output_path)
