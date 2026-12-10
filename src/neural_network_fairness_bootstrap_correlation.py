
"""
Neural Network Fairness Bootstrap Correlation Analysis

Analyzes Pearson and Spearman correlations between demographic
fairness metrics using paired bootstrap estimates.

Data source: Validation-set bootstrap samples only.
No model retraining or independent test-set evaluation.
"""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path(
    "reports/neural_network_fairness_bootstrap_distribution_samples.csv"
)

OUTPUT_PATH = Path(
    "reports/neural_network_fairness_bootstrap_correlation.csv"
)

METRICS = [
    "Demographic_Parity_Difference",
    "Equal_Opportunity_Difference",
    "False_Positive_Rate_Difference",
    "Equalized_Odds_Difference",
]

EXPECTED_GROUPS = ["Gender", "Age"]
EXPECTED_ITERATIONS = 1000


def validate_data(df):
    """Validate bootstrap sample structure and values."""

    required_columns = ["Group_Type", "Bootstrap_Iteration"] + METRICS

    missing_columns = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )

    if df[required_columns].isna().any().any():
        raise ValueError("Missing values detected.")

    if not set(df["Group_Type"].unique()).issubset(EXPECTED_GROUPS):
        raise ValueError("Unexpected demographic group found.")

    for group in EXPECTED_GROUPS:
        group_df = df[df["Group_Type"] == group]

        if len(group_df) != EXPECTED_ITERATIONS:
            raise ValueError(
                f"{group} has {len(group_df)} samples; "
                f"expected {EXPECTED_ITERATIONS}."
            )

        if group_df["Bootstrap_Iteration"].nunique() != EXPECTED_ITERATIONS:
            raise ValueError(
                f"{group} does not have 1000 unique iterations."
            )

    if not np.isfinite(df[METRICS].to_numpy()).all():
        raise ValueError("Non-finite metric values detected.")

    print("Data validation passed.")
    print(f"Total records: {len(df):,}")


def calculate_correlations(df):
    """Calculate pairwise Pearson and Spearman correlations."""

    results = []

    for group in EXPECTED_GROUPS:
        group_df = df[df["Group_Type"] == group]

        print(f"\nAnalyzing {group}...")
        print(f"Bootstrap samples: {len(group_df):,}")

        for metric_1, metric_2 in combinations(METRICS, 2):
            pearson = group_df[metric_1].corr(
                group_df[metric_2],
                method="pearson"
            )

            spearman = group_df[metric_1].corr(
                group_df[metric_2],
                method="spearman"
            )

            results.append({
                "Group_Type": group,
                "Metric_1": metric_1,
                "Metric_2": metric_2,
                "Pearson_Correlation": pearson,
                "Spearman_Correlation": spearman,
                "Bootstrap_Samples": len(group_df),
            })

    return pd.DataFrame(results)


def print_interpretation(results):
    """Display correlation strengths descriptively."""

    print("\n" + "=" * 75)
    print("FAIRNESS BOOTSTRAP CORRELATION RESULTS")
    print("=" * 75)

    for group in EXPECTED_GROUPS:
        group_results = results[
            results["Group_Type"] == group
        ]

        print(f"\n{group.upper()} CORRELATIONS")
        print("-" * 75)

        for _, row in group_results.iterrows():
            print(
                f"\n{row['Metric_1']} vs {row['Metric_2']}"
            )
            print(
                f"  Pearson:  "
                f"{row['Pearson_Correlation']:.4f}"
            )
            print(
                f"  Spearman: "
                f"{row['Spearman_Correlation']:.4f}"
            )

    print("\n" + "=" * 75)
    print("Analysis completed successfully.")


def main():
    print("=" * 75)
    print("NEURAL NETWORK FAIRNESS BOOTSTRAP CORRELATION ANALYSIS")
    print("=" * 75)

    print("\nLoading bootstrap samples...")

    df = pd.read_csv(INPUT_PATH)

    validate_data(df)

    results = calculate_correlations(df)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False
    )

    print_interpretation(results)

    print(f"\nSaved correlation report: {OUTPUT_PATH}")
    print(f"Correlation comparisons: {len(results)}")


if __name__ == "__main__":
    main()
