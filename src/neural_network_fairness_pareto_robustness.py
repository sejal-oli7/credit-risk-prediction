
"""Evaluate Pareto frontier robustness across objective combinations."""

from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd


INPUT_PATH = Path(
    "reports/neural_network_fairness_performance_tradeoff.csv"
)

OUTPUT_PATH = Path(
    "reports/neural_network_fairness_pareto_robustness.csv"
)

SUMMARY_PATH = Path(
    "reports/neural_network_fairness_pareto_robustness_summary.csv"
)

GROUP_TYPES = ["Gender", "Age"]

EXPECTED_THRESHOLDS = [
    0.30, 0.40, 0.50, 0.60, 0.654183, 0.70, 0.80
]

SELECTED_THRESHOLD = 0.654183
TOLERANCE = 1e-12

OBJECTIVE_DIRECTIONS = {
    "F1_Score": "maximize",
    "Recall": "maximize",
    "Demographic_Parity_Difference": "minimize",
    "Equal_Opportunity_Difference": "minimize",
    "False_Positive_Rate_Difference": "minimize",
}

OBJECTIVES = list(OBJECTIVE_DIRECTIONS)


def load_and_validate_data():
    """Load and validate the validation-only trade-off report."""

    if not INPUT_PATH.exists():
        raise FileNotFoundError(INPUT_PATH)

    df = pd.read_csv(INPUT_PATH)

    required = {
        "Group_Type",
        "Threshold",
        "Selected_Threshold",
        *OBJECTIVES,
    }

    missing = required - set(df.columns)

    if missing:
        raise ValueError(
            f"Missing columns: {sorted(missing)}"
        )

    if df[list(required)].isna().any().any():
        raise ValueError("Missing values in required columns.")

    if df.duplicated(
        subset=["Group_Type", "Threshold"]
    ).any():
        raise ValueError("Duplicate group-threshold records.")

    if set(df["Group_Type"].unique()) != set(GROUP_TYPES):
        raise ValueError("Unexpected demographic groups.")

    if not np.allclose(
        sorted(df["Threshold"].unique()),
        EXPECTED_THRESHOLDS,
        atol=1e-6,
    ):
        raise ValueError("Unexpected threshold configuration.")

    for group_type in GROUP_TYPES:
        subset = df[df["Group_Type"] == group_type]

        if len(subset) != len(EXPECTED_THRESHOLDS):
            raise ValueError(
                f"Unexpected record count for {group_type}."
            )

    for column in OBJECTIVES:
        values = df[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values in {column}."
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


def generate_objective_combinations():
    """Generate all 31 non-empty objective combinations."""

    combinations_list = []

    for size in range(1, len(OBJECTIVES) + 1):
        combinations_list.extend(
            combinations(OBJECTIVES, size)
        )

    return combinations_list

def transform_objectives(group, selected_objectives):
    """Convert minimization objectives into maximization."""

    values = group[
        list(selected_objectives)
    ].to_numpy(dtype=float, copy=True)

    for index, objective in enumerate(selected_objectives):
        if OBJECTIVE_DIRECTIONS[objective] == "minimize":
            values[:, index] *= -1

    return values

def identify_frontier(group, selected_objectives):
    """Return Pareto status and dominance counts."""

    values = transform_objectives(
        group,
        selected_objectives,
    )

    n_records = len(group)
    dominated_counts = np.zeros(n_records, dtype=int)

    for candidate in range(n_records):
        for alternative in range(n_records):
            if candidate == alternative:
                continue

            alternative_values = values[alternative]
            candidate_values = values[candidate]

            at_least_as_good = np.all(
                alternative_values >= (
                    candidate_values - TOLERANCE
                )
            )

            strictly_better = np.any(
                alternative_values > (
                    candidate_values + TOLERANCE
                )
            )

            if at_least_as_good and strictly_better:
                dominated_counts[candidate] += 1

    return dominated_counts == 0, dominated_counts


def analyze_robustness(df):
    """Evaluate every objective combination for each group."""

    combinations_list = generate_objective_combinations()

    detail_records = []
    summary_records = []

    for group_type in GROUP_TYPES:

        group = (
            df[df["Group_Type"] == group_type]
            .sort_values("Threshold")
            .reset_index(drop=True)
        )

        threshold_frontier_counts = {
            threshold: 0
            for threshold in EXPECTED_THRESHOLDS
        }

        frontier_sets = {}

        for combination_id, objectives in enumerate(
            combinations_list,
            start=1,
        ):

            is_frontier, dominated_counts = identify_frontier(
                group,
                objectives,
            )

            combination_name = " + ".join(objectives)

            frontier_thresholds = group.loc[
                is_frontier, "Threshold"
            ].tolist()

            frontier_sets[combination_id] = set(
                np.round(frontier_thresholds, 6)
            )

            selected_is_frontier = bool(
                is_frontier[
                    np.isclose(
                        group["Threshold"],
                        SELECTED_THRESHOLD,
                        atol=1e-6,
                    )
                ][0]
            )

            for index, row in group.iterrows():

                threshold = float(row["Threshold"])

                if is_frontier[index]:
                    threshold_frontier_counts[
                        threshold
                    ] += 1

                detail_records.append({
                    "Group_Type": group_type,
                    "Combination_ID": combination_id,
                    "Objective_Count": len(objectives),
                    "Objectives": combination_name,
                    "Threshold": threshold,
                    "Is_Selected_Threshold": bool(
                        row["Selected_Threshold"]
                    ),
                    "Dominated_By_Count": int(
                        dominated_counts[index]
                    ),
                    "Is_Pareto_Optimal": bool(
                        is_frontier[index]
                    ),
                    "Selected_Threshold_Is_Pareto": (
                        selected_is_frontier
                    ),
                })

            summary_records.append({
                "Group_Type": group_type,
                "Combination_ID": combination_id,
                "Objective_Count": len(objectives),
                "Objectives": combination_name,
                "Pareto_Optimal_Count": int(
                    is_frontier.sum()
                ),
                "Pareto_Optimal_Thresholds": ", ".join(
                    f"{value:.6f}"
                    for value in frontier_thresholds
                ),
                "Selected_Threshold_Is_Pareto": (
                    selected_is_frontier
                ),
            })

        # Add threshold-level robustness frequency.
        for threshold, count in threshold_frontier_counts.items():
            for record in detail_records:
                if (
                    record["Group_Type"] == group_type
                    and np.isclose(
                        record["Threshold"],
                        threshold,
                        atol=1e-6,
                    )
                ):
                    record["Frontier_Frequency"] = count
                    record["Frontier_Frequency_Rate"] = (
                        count / len(combinations_list)
                    )

    return (
        pd.DataFrame(detail_records),
        pd.DataFrame(summary_records),
    )


def main():
    print("=" * 85)
    print("PARETO FRONTIER ROBUSTNESS ANALYSIS")
    print("=" * 85)

    df = load_and_validate_data()

    combinations_list = generate_objective_combinations()

    print("Input validation passed.")
    print(f"Input records: {len(df)}")
    print(f"Objectives: {len(OBJECTIVES)}")
    print(f"Objective combinations: {len(combinations_list)}")
    print(f"Demographic groups: {GROUP_TYPES}")
    print(f"Thresholds: {EXPECTED_THRESHOLDS}")

    detail_df, summary_df = analyze_robustness(df)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    detail_df.to_csv(OUTPUT_PATH, index=False)
    summary_df.to_csv(SUMMARY_PATH, index=False)

    print("\n" + "=" * 85)
    print("ROBUSTNESS SUMMARY")
    print("=" * 85)

    for group_type in GROUP_TYPES:

        group_summary = summary_df[
            summary_df["Group_Type"] == group_type
        ]

        group_detail = detail_df[
            detail_df["Group_Type"] == group_type
        ]

        selected_count = group_summary[
            "Selected_Threshold_Is_Pareto"
        ].sum()

        print(f"\n{group_type}")
        print(
            "Selected threshold Pareto frequency: "
            f"{selected_count}/{len(group_summary)}"
        )

        print("\nThreshold frontier frequencies:")

        frequency = (
            group_detail[
                [
                    "Threshold",
                    "Frontier_Frequency",
                    "Frontier_Frequency_Rate",
                ]
            ]
            .drop_duplicates()
            .sort_values("Threshold")
        )

        print(
            frequency.to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

        print("\nFrontier counts by objective count:")

        print(
            group_summary.groupby("Objective_Count")[
                "Pareto_Optimal_Count"
            ].agg(
                ["count", "mean", "min", "max"]
            ).round(4).to_string()
        )

    print("\n" + "=" * 85)
    print("ANALYSIS COMPLETED")
    print("=" * 85)

    print(f"Detailed report: {OUTPUT_PATH}")
    print(f"Summary report: {SUMMARY_PATH}")
    print(f"Detailed records: {len(detail_df)}")
    print(f"Summary records: {len(summary_df)}")
    print("Independent test set: Not used")


if __name__ == "__main__":
    main()
