
"""
Random Forest Hyperparameter Tuning Analysis
Home Credit Default Risk Prediction
"""

import pandas as pd


def analyze_tuning_results():

    input_file = "reports/random_forest_tuning.csv"
    output_file = "reports/random_forest_tuning_analysis.md"

    df = pd.read_csv(input_file)

    # Rank configurations by ROC-AUC
    ranked = df.sort_values(
        by="ROC-AUC",
        ascending=False
    ).reset_index(drop=True)

    best = ranked.iloc[0]

    metrics = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1 Score",
        "ROC-AUC"
    ]

    report = [
        "# Random Forest Hyperparameter Tuning Analysis",
        "",
        "## Objective",
        "Analyze the performance of different Random Forest "
        "hyperparameter configurations.",
        "",
        "## Evaluation Method",
        "- Dataset: Home Credit Default Risk",
        "- Validation: Stratified 80/20 train-validation split",
        "- Ranking metric: ROC-AUC",
        "",
        "## Configuration Comparison",
        "",
        "| Rank | Configuration | Trees | Max Depth | Min Samples Leaf | "
        "Accuracy | Precision | Recall | F1 Score | ROC-AUC |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
    ]

    for rank, row in ranked.iterrows():

        report.append(
            f"| {rank + 1} | {int(row['Configuration'])} "
            f"| {int(row['n_estimators'])} "
            f"| {int(row['max_depth'])} "
            f"| {int(row['min_samples_leaf'])} "
            f"| {row['Accuracy']:.4f} "
            f"| {row['Precision']:.4f} "
            f"| {row['Recall']:.4f} "
            f"| {row['F1 Score']:.4f} "
            f"| {row['ROC-AUC']:.4f} |"
        )

    report.extend([
        "",
        "## Best Configuration",
        f"- Configuration: {int(best['Configuration'])}",
        f"- Number of trees: {int(best['n_estimators'])}",
        f"- Maximum depth: {int(best['max_depth'])}",
        f"- Minimum samples per leaf: {int(best['min_samples_leaf'])}",
        f"- ROC-AUC: {best['ROC-AUC']:.4f}",
        f"- F1 Score: {best['F1 Score']:.4f}",
        "",
        "## Findings",
        "- Configuration 3 achieved the highest ROC-AUC and F1-score.",
        "- Increasing the number of trees from 50 to 100 "
        "improved ROC-AUC in the tested configurations.",
        "- Recall decreased slightly between configurations 2 and 3.",
        "- Accuracy alone is not sufficient for evaluating this "
        "imbalanced classification problem.",
        "",
        "## Conclusion",
        "Configuration 3 performed best among the tested "
        "configurations based on ROC-AUC. However, its recall "
        "and precision indicate that further improvements are needed. "
        "This result does not establish it as the best possible "
        "Random Forest configuration.",
        "",
        "Only three configurations were evaluated; broader tuning "
        "may identify better hyperparameters."
    ])

    with open(output_file, "w", encoding="utf-8") as file:
        file.write("\n".join(report))

    print("========== TUNING ANALYSIS ==========")
    print(ranked[["Configuration"] + metrics].to_string(index=False))
    print("\nBest configuration:")
    print(best.to_string())
    print(f"\nReport saved: {output_file}")


if __name__ == "__main__":
    analyze_tuning_results()
