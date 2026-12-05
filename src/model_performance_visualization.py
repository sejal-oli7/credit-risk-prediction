
"""
Final Model Performance Visualization
Home Credit Default Risk Prediction
"""

from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


# Load final model comparison results
input_path = Path("reports/final_model_comparison.csv")
output_path = Path("reports/final_model_performance.png")

print("Loading final model comparison results...")

df = pd.read_csv(input_path)

metrics = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1 Score",
    "ROC-AUC"
]

# Create separate subplot for each metric
fig, axes = plt.subplots(
    nrows=1,
    ncols=5,
    figsize=(22, 7)
)

for ax, metric in zip(axes, metrics):

    sorted_df = df.sort_values(
        by=metric,
        ascending=True
    )

    ax.barh(
        sorted_df["Model"],
        sorted_df[metric]
    )

    ax.set_title(metric)
    ax.set_xlim(0, 1)
    ax.set_xlabel("Score")
    ax.tick_params(axis="y", labelsize=8)
    ax.grid(axis="x", linestyle="--", alpha=0.4)

fig.suptitle(
    "Final Model Performance Comparison",
    fontsize=16
)

plt.tight_layout()

# Save visualization
output_path.parent.mkdir(exist_ok=True)

plt.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight"
)

plt.close()

print("\nVisualization saved:", output_path)
