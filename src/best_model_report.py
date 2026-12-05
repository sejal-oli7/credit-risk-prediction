
"""
Best Model Evaluation Report
Home Credit Default Risk Prediction
"""

from pathlib import Path
import pandas as pd


# Load cross-validation results
input_path = Path("reports/cross_validation_comparison.csv")
output_path = Path("reports/best_model_evaluation.md")

df = pd.read_csv(input_path)

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

# Find best model for each metric
best_models = {}

for metric in metrics:
    best_row = df.loc[df[metric].idxmax()]

    best_models[metric] = {
        "model": best_row["Model"],
        "score": best_row[metric]
    }

# Identify best overall model using ROC-AUC
best_overall = df.loc[df["ROC-AUC"].idxmax()]

# Build Markdown report
report = [
    "# Best Model Evaluation Report",
    "",
    "## Project: Home Credit Default Risk Prediction",
    "",
    "## Cross-Validation Summary",
    "",
    "This report summarizes the 5-Fold Stratified Cross-Validation "
    "results of three classification models.",
    "",
    "## Model Performance",
    "",
    "| Model | Accuracy | Precision | Recall | F1 Score | ROC-AUC |",
    "|---|---:|---:|---:|---:|---:|"
]

for _, row in df.iterrows():
    report.append(
        f"| {row['Model']} | "
        f"{row['Accuracy']:.4f} | "
        f"{row['Precision']:.4f} | "
        f"{row['Recall']:.4f} | "
        f"{row['F1 Score']:.4f} | "
        f"{row['ROC-AUC']:.4f} |"
    )

report.extend([
    "",
    "## Best Model by Metric",
    ""
])

for metric, result in best_models.items():
    report.append(
        f"- **{metric}:** {result['model']} "
        f"({result['score']:.4f})"
    )

report.extend([
    "",
    "## Overall Best Model",
    "",
    f"**{best_overall['Model']}** achieved the highest "
    f"ROC-AUC score of **{best_overall['ROC-AUC']:.4f}**.",
    "",
    "## Interpretation",
    "",
    "- Accuracy measures the proportion of correct predictions.",
    "- Precision measures how many predicted defaults were actual defaults.",
    "- Recall measures how many actual defaults were detected.",
    "- F1 Score balances precision and recall.",
    "- ROC-AUC measures the model's ability to distinguish between classes.",
    "",
    "Gradient Boosting Balanced achieved the strongest overall "
    "cross-validation performance based on ROC-AUC, precision, "
    "recall, and F1 Score. Random Forest achieved the highest accuracy.",
    "",
    "## Important Limitation",
    "",
    "The models use different algorithms and model-specific settings. "
    "Cross-validation results provide a more reliable estimate of "
    "performance, but do not guarantee identical performance on unseen data.",
    "",
    "This project is an educational machine learning project and "
    "should not be used as a real-world credit approval system."
])

output_path.parent.mkdir(exist_ok=True)
output_path.write_text("\n".join(report), encoding="utf-8")

print("Best model evaluation report generated:", output_path)
print("\nBest model by metric:")

for metric, result in best_models.items():
    print(
        f"{metric}: {result['model']} "
        f"({result['score']:.4f})"
    )

print("\nOverall best model:", best_overall["Model"])
