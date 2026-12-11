
"""Identify Pareto-optimal thresholds for validation fairness and performance."""

from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path(
    "reports/neural_network_fairness_performance_tradeoff.csv"
)

OUTPUT_PATH = Path(
    "reports/neural_network_fairness_pareto_frontier.csv"
)

GROUP_TYPES = ["Gender", "Age"]

EXPECTED_THRESHOLDS = [
    0.30,
    0.40,
    0.50,
    0.60,
    0.654183,
    0.70,
    0.80,
]

# Maximize performance objectives and minimize fairness gaps.
MAXIMIZE_OBJECTIVES = [
    "F1_Score",
    "Recall",
]

MINIMIZE_OBJECTIVES = [
    "Demographic_Parity_Difference",
    "Equal_Opportunity_Difference",
    "False_Positive_Rate_Difference",
]

OBJECTIVES = MAXIMIZE_OBJECTIVES + MINIMIZE_OBJECTIVES

TOLERANCE = 1e-12


def load_and_validate_data():
    """Load and validate the existing trade-off report."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(
            f"Required input file not found: {INPUT_PATH}"
        )

    df = pd.read_csv(INPUT_PATH)

    required_columns = {
        "Group_Type",
        "Threshold",
        "Selected_Threshold",
        "Applicant_Count",
        "F1_Score",
        "Recall",
        "Demographic_Parity_Difference",
        "Equal_Opportunity_Difference",
        "False_Positive_Rate_Difference",
    }

    missing_columns = required_columns - set(df.columns)

    if missing_columns:
        raise ValueError(
            f"Missing columns: {sorted(missing_columns)}"
        )

    if df[list(required_columns)].isna().any().any():
        raise ValueError(
            "Missing values found in required input columns."
        )

    if df.duplicated(
        subset=["Group_Type", "Threshold"]
    ).any():
        raise ValueError(
            "Duplicate group-threshold records found."
        )

    if set(df["Group_Type"].unique()) != set(GROUP_TYPES):
        raise ValueError(
            "Unexpected demographic group types."
        )

    actual_thresholds = sorted(df["Threshold"].unique())

    if not np.allclose(
        actual_thresholds,
        EXPECTED_THRESHOLDS,
        atol=1e-6,
    ):
        raise ValueError(
            f"Unexpected thresholds: {actual_thresholds}"
        )

    for group_type in GROUP_TYPES:
        group = df[df["Group_Type"] == group_type]

        if len(group) != len(EXPECTED_THRESHOLDS):
            raise ValueError(
                f"Expected {len(EXPECTED_THRESHOLDS)} records "
                f"for {group_type}, found {len(group)}."
            )

    for column in OBJECTIVES:
        if not np.isfinite(df[column]).all():
            raise ValueError(
                f"Non-finite values found in {column}."
            )

        if not df[column].between(0, 1).all():
            raise ValueError(
                f"Values outside [0, 1] in {column}."
            )

    if df["Selected_Threshold"].sum() != 2:
        raise ValueError(
            "Expected exactly two selected-threshold records."
        )

    return df


def transform_objectives(group):
    """Convert all objectives into maximization directions."""

    values = group[OBJECTIVES].to_numpy(dtype=float)

    # Negate fairness gaps so larger transformed values are better.
    values[:, len(MAXIMIZE_OBJECTIVES):] *= -1

    return values


def identify_pareto_frontier(group):
    """Identify non-dominated thresholds within one demographic type."""

    objective_values = transform_objectives(group)

    n_records = len(group)
    dominated_by_count = np.zeros(n_records, dtype=int)

    for candidate in range(n_records):
        for alternative in range(n_records):
            if candidate == alternative:
                continue

            alternative_values = objective_values[alternative]
            candidate_values = objective_values[candidate]

            at_least_as_good = np.all(
                alternative_values >= candidate_values - TOLERANCE
            )

            strictly_better = np.any(
                alternative_values > candidate_values + TOLERANCE
            )

            if at_least_as_good and strictly_better:
                dominated_by_count[candidate] += 1

    result = group.copy()

    result["Dominated_By_Count"] = dominated_by_count
    result["Is_Pareto_Optimal"] = dominated_by_count == 0

    return result


def main():
    print("=" * 85)
    print("FAIRNESS-PERFORMANCE PARETO FRONTIER ANALYSIS")
    print("=" * 85)

    df = load_and_validate_data()

    print("Input validation passed.")
    print(f"Input records: {len(df)}")
    print(f"Demographic groups: {GROUP_TYPES}")
    print(f"Thresholds: {EXPECTED_THRESHOLDS}")

    print("\nObjectives:")
    print(f"Maximize: {MAXIMIZE_OBJECTIVES}")
    print(f"Minimize: {MINIMIZE_OBJECTIVES}")

    results = []

    for group_type in GROUP_TYPES:
        group = (
            df[df["Group_Type"] == group_type]
            .sort_values("Threshold")
            .reset_index(drop=True)
        )

        analyzed = identify_pareto_frontier(group)
        results.append(analyzed)

    result_df = pd.concat(
        results,
        ignore_index=True,
    )

    result_df = result_df.sort_values(
        ["Group_Type", "Threshold"]
    ).reset_index(drop=True)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    print("\n" + "=" * 85)
    print("PARETO FRONTIER RESULTS")
    print("=" * 85)

    for group_type in GROUP_TYPES:
        subset = result_df[
            result_df["Group_Type"] == group_type
        ]

        frontier = subset[
            subset["Is_Pareto_Optimal"]
        ]

        print(f"\n{group_type}")
        print(
            subset[
                [
                    "Threshold",
                    "F1_Score",
                    "Recall",
                    "Demographic_Parity_Difference",
                    "Equal_Opportunity_Difference",
                    "False_Positive_Rate_Difference",
                    "Dominated_By_Count",
                    "Is_Pareto_Optimal",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.4f}",
            )
        )

        print(
            f"\nPareto-optimal thresholds: "
            f"{frontier['Threshold'].tolist()}"
        )

        print(
            f"Pareto-optimal count: {len(frontier)} "
            f"/ {len(subset)}"
        )

    print("\n" + "=" * 85)
    print("ANALYSIS COMPLETED")
    print("=" * 85)
    print(f"Saved report: {OUTPUT_PATH}")
    print(f"Output records: {len(result_df)}")
    print("Independent test set: Not used")


if __name__ == "__main__":
    main()
