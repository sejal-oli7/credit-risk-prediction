
"""
Intersectional Fairness Threshold Optimization

Compares validation thresholds using three objectives:
1. Maximize mean F1 across eligible intersectional groups.
2. Minimize Equalized Odds Difference.
3. Minimize Demographic Parity Difference.

Applies minimum subgroup accuracy constraints of 0.50, 0.60,
and 0.70, and identifies a separate Pareto frontier for each.

Uses existing validation-only reports. The independent test set
is never accessed.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

GROUP_INPUT_PATH = Path(
    "reports/neural_network_intersectional_threshold_group_metrics.csv"
)

GAP_INPUT_PATH = Path(
    "reports/neural_network_intersectional_threshold_fairness_gaps.csv"
)

OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_threshold_optimization.csv"
)

SUMMARY_OUTPUT_PATH = Path(
    "reports/neural_network_intersectional_threshold_optimization_summary.csv"
)

EXPECTED_THRESHOLDS = sorted(
    [
        0.30,
        0.35,
        0.40,
        0.45,
        0.50,
        0.55,
        0.60,
        0.65,
        0.654183,
        0.70,
        0.75,
        0.80,
    ]
)

ACCURACY_CONSTRAINTS = [0.50, 0.60, 0.70]

SELECTED_THRESHOLD = 0.654183

EXPECTED_GROUPS = 11

TOLERANCE = 1e-12
VALIDATION_TOLERANCE = 1e-9

MAXIMIZE_OBJECTIVES = [
    "Mean_Group_F1",
]

MINIMIZE_OBJECTIVES = [
    "Equalized_Odds_Difference",
    "Demographic_Parity_Difference",
]

OBJECTIVES = MAXIMIZE_OBJECTIVES + MINIMIZE_OBJECTIVES


# ============================================================
# INPUT VALIDATION
# ============================================================

def load_and_validate_data():
    """Load and validate existing intersectional reports."""

    for path in [GROUP_INPUT_PATH, GAP_INPUT_PATH]:
        if not path.exists():
            raise FileNotFoundError(
                f"Required input file not found: {path}"
            )

    group_df = pd.read_csv(GROUP_INPUT_PATH)
    gap_df = pd.read_csv(GAP_INPUT_PATH)

    required_group_columns = {
        "Threshold",
        "Intersectional_Group",
        "Applicant_Count",
        "Accuracy",
        "F1_Score",
        "True_Positive_Rate",
        "False_Positive_Rate",
    }

    required_gap_columns = {
        "Threshold",
        "Eligible_Groups",
        "Total_Applicants",
        "Demographic_Parity_Difference",
        "Equalized_Odds_Difference",
        "Mean_Group_Accuracy",
        "Minimum_Group_Accuracy",
        "Mean_Group_F1",
    }

    missing_group = (
        required_group_columns - set(group_df.columns)
    )

    missing_gap = (
        required_gap_columns - set(gap_df.columns)
    )

    if missing_group:
        raise ValueError(
            f"Missing group columns: {sorted(missing_group)}"
        )

    if missing_gap:
        raise ValueError(
            f"Missing gap columns: {sorted(missing_gap)}"
        )

    if group_df[list(required_group_columns)].isna().any().any():
        raise ValueError(
            "Missing values in required group metrics."
        )

    if gap_df[list(required_gap_columns)].isna().any().any():
        raise ValueError(
            "Missing values in required fairness metrics."
        )

    if group_df.duplicated(
        subset=["Threshold", "Intersectional_Group"]
    ).any():
        raise ValueError(
            "Duplicate threshold-intersectional group records."
        )

    if gap_df["Threshold"].duplicated().any():
        raise ValueError(
            "Duplicate threshold records in fairness-gap report."
        )

    actual_thresholds = sorted(
        group_df["Threshold"].unique()
    )

    gap_thresholds = sorted(
        gap_df["Threshold"].unique()
    )

    if not np.allclose(
        actual_thresholds,
        EXPECTED_THRESHOLDS,
        atol=VALIDATION_TOLERANCE,
    ):
        raise ValueError(
            f"Unexpected group thresholds: {actual_thresholds}"
        )

    if not np.allclose(
        gap_thresholds,
        EXPECTED_THRESHOLDS,
        atol=VALIDATION_TOLERANCE,
    ):
        raise ValueError(
            f"Unexpected fairness thresholds: {gap_thresholds}"
        )

    for threshold in EXPECTED_THRESHOLDS:
        group = group_df[
            np.isclose(
                group_df["Threshold"],
                threshold,
                atol=VALIDATION_TOLERANCE,
            )
        ]

        gap = gap_df[
            np.isclose(
                gap_df["Threshold"],
                threshold,
                atol=VALIDATION_TOLERANCE,
            )
        ]

        if len(group) != EXPECTED_GROUPS:
            raise ValueError(
                f"Threshold {threshold}: expected "
                f"{EXPECTED_GROUPS} groups, found {len(group)}."
            )

        if len(gap) != 1:
            raise ValueError(
                f"Threshold {threshold}: expected one gap record."
            )

        if group["Intersectional_Group"].nunique() != EXPECTED_GROUPS:
            raise ValueError(
                f"Unexpected group identities at threshold {threshold}."
            )

        gap_record = gap.iloc[0]

        if int(gap_record["Eligible_Groups"]) != EXPECTED_GROUPS:
            raise ValueError(
                f"Unexpected eligible group count at {threshold}."
            )

        applicant_count = int(group["Applicant_Count"].sum())

        if applicant_count != int(gap_record["Total_Applicants"]):
            raise ValueError(
                f"Applicant count mismatch at threshold {threshold}."
            )

        # Independently verify the aggregate metrics.
        calculated_metrics = {
            "Mean_Group_F1": group["F1_Score"].mean(),
            "Mean_Group_Accuracy": group["Accuracy"].mean(),
            "Minimum_Group_Accuracy": group["Accuracy"].min(),
            "Demographic_Parity_Difference": (
                group["Selection_Rate"].max()
                - group["Selection_Rate"].min()
            ),
            "Equalized_Odds_Difference": max(
                group["True_Positive_Rate"].max()
                - group["True_Positive_Rate"].min(),
                group["False_Positive_Rate"].max()
                - group["False_Positive_Rate"].min(),
            ),
        }

        for column, calculated in calculated_metrics.items():
            saved = float(gap_record[column])

            if not np.isclose(
                calculated,
                saved,
                atol=VALIDATION_TOLERANCE,
            ):
                raise ValueError(
                    f"{column} mismatch at threshold {threshold}: "
                    f"calculated={calculated}, saved={saved}"
                )

    for column in OBJECTIVES + ["Minimum_Group_Accuracy"]:
        values = gap_df[column].to_numpy(dtype=float)

        if not np.isfinite(values).all():
            raise ValueError(
                f"Non-finite values found in {column}."
            )

        if not np.all((values >= 0) & (values <= 1)):
            raise ValueError(
                f"Values outside [0, 1] in {column}."
            )

    if not np.any(
        np.isclose(
            gap_df["Threshold"],
            SELECTED_THRESHOLD,
            atol=VALIDATION_TOLERANCE,
        )
    ):
        raise ValueError(
            "Previously selected threshold is missing."
        )

    return (
        group_df,
        gap_df.sort_values("Threshold").reset_index(drop=True),
    )


# ============================================================
# PARETO FRONTIER
# ============================================================

def transform_objectives(data):
    """Convert objectives into maximization directions."""

    values = data[OBJECTIVES].to_numpy(
        dtype=float,
        copy=True,
    )

    # Lower fairness gaps are better, so negate them.
    values[:, len(MAXIMIZE_OBJECTIVES):] *= -1

    return values

def identify_pareto_frontier(data):
    """Identify non-dominated thresholds."""

    objective_values = transform_objectives(data)

    n_records = len(data)
    dominated_by_count = np.zeros(n_records, dtype=int)

    for candidate in range(n_records):
        for alternative in range(n_records):

            if candidate == alternative:
                continue

            alternative_values = objective_values[alternative]
            candidate_values = objective_values[candidate]

            at_least_as_good = np.all(
                alternative_values
                >= candidate_values - TOLERANCE
            )

            strictly_better = np.any(
                alternative_values
                > candidate_values + TOLERANCE
            )

            if at_least_as_good and strictly_better:
                dominated_by_count[candidate] += 1

    result = data.copy()

    result["Dominated_By_Count"] = dominated_by_count
    result["Is_Pareto_Optimal"] = (
        dominated_by_count == 0
    )

    return result


# ============================================================
# THRESHOLD OPTIMIZATION
# ============================================================

def optimize_thresholds(gap_df):
    """Evaluate feasibility and Pareto status per accuracy constraint."""

    all_results = []
    summary_results = []

    for accuracy_constraint in ACCURACY_CONSTRAINTS:

        feasible = gap_df[
            gap_df["Minimum_Group_Accuracy"]
            >= accuracy_constraint
        ].copy()

        feasible = feasible.sort_values(
            "Threshold"
        ).reset_index(drop=True)

        print("\n" + "=" * 85)
        print(
            f"MINIMUM GROUP ACCURACY CONSTRAINT: "
            f"{accuracy_constraint:.2f}"
        )
        print("=" * 85)

        if feasible.empty:
            print("No feasible thresholds.")

            summary_results.append({
                "Minimum_Accuracy_Constraint": accuracy_constraint,
                "Feasible_Threshold_Count": 0,
                "Pareto_Optimal_Count": 0,
                "Feasible_Thresholds": "",
                "Pareto_Optimal_Thresholds": "",
                "Highest_Mean_Group_F1_Thresholds": "",
                "Lowest_Equalized_Odds_Thresholds": "",
                "Lowest_Demographic_Parity_Thresholds": "",
            })

            continue

        analyzed = identify_pareto_frontier(feasible)

        analyzed["Minimum_Accuracy_Constraint"] = (
            accuracy_constraint
        )

        analyzed["Is_Feasible"] = True

        all_results.append(analyzed)

        frontier = analyzed[
            analyzed["Is_Pareto_Optimal"]
        ]

        best_f1 = feasible["Mean_Group_F1"].max()

        lowest_eo = feasible[
            "Equalized_Odds_Difference"
        ].min()

        lowest_dp = feasible[
            "Demographic_Parity_Difference"
        ].min()

        best_f1_thresholds = feasible.loc[
            np.isclose(
                feasible["Mean_Group_F1"],
                best_f1,
                atol=TOLERANCE,
            ),
            "Threshold",
        ].tolist()

        lowest_eo_thresholds = feasible.loc[
            np.isclose(
                feasible["Equalized_Odds_Difference"],
                lowest_eo,
                atol=TOLERANCE,
            ),
            "Threshold",
        ].tolist()

        lowest_dp_thresholds = feasible.loc[
            np.isclose(
                feasible["Demographic_Parity_Difference"],
                lowest_dp,
                atol=TOLERANCE,
            ),
            "Threshold",
        ].tolist()

        selected = feasible[
            np.isclose(
                feasible["Threshold"],
                SELECTED_THRESHOLD,
                atol=VALIDATION_TOLERANCE,
            )
        ]

        selected_is_feasible = not selected.empty

        selected_is_pareto = (
            bool(
                analyzed.loc[
                    np.isclose(
                        analyzed["Threshold"],
                        SELECTED_THRESHOLD,
                        atol=VALIDATION_TOLERANCE,
                    ),
                    "Is_Pareto_Optimal",
                ].iloc[0]
            )
            if selected_is_feasible
            else False
        )

        summary_results.append({
            "Minimum_Accuracy_Constraint": accuracy_constraint,
            "Feasible_Threshold_Count": len(feasible),
            "Pareto_Optimal_Count": len(frontier),
            "Feasible_Thresholds": ", ".join(
                f"{value:.6f}"
                for value in feasible["Threshold"]
            ),
            "Pareto_Optimal_Thresholds": ", ".join(
                f"{value:.6f}"
                for value in frontier["Threshold"]
            ),
            "Highest_Mean_Group_F1_Thresholds": ", ".join(
                f"{value:.6f}"
                for value in best_f1_thresholds
            ),
            "Lowest_Equalized_Odds_Thresholds": ", ".join(
                f"{value:.6f}"
                for value in lowest_eo_thresholds
            ),
            "Lowest_Demographic_Parity_Thresholds": ", ".join(
                f"{value:.6f}"
                for value in lowest_dp_thresholds
            ),
            "Selected_Threshold_Feasible": selected_is_feasible,
            "Selected_Threshold_Pareto_Optimal": selected_is_pareto,
        })

        print(f"Feasible thresholds: {len(feasible)}")
        print(f"Pareto-optimal thresholds: {len(frontier)}")

        print("\nPareto-optimal candidates:")
        print(
            frontier[
                [
                    "Threshold",
                    "Mean_Group_F1",
                    "Equalized_Odds_Difference",
                    "Demographic_Parity_Difference",
                    "Minimum_Group_Accuracy",
                ]
            ].to_string(
                index=False,
                float_format=lambda value: f"{value:.4f}",
            )
        )

        print(
            "\nHighest mean group F1:",
            best_f1_thresholds,
        )

        print(
            "Lowest Equalized Odds Difference:",
            lowest_eo_thresholds,
        )

        print(
            "Lowest Demographic Parity Difference:",
            lowest_dp_thresholds,
        )

        print(
            f"Previously selected threshold Pareto-optimal: "
            f"{selected_is_pareto}"
        )

    if all_results:
        result_df = pd.concat(
            all_results,
            ignore_index=True,
        )
    else:
        result_df = pd.DataFrame()

    summary_df = pd.DataFrame(summary_results)

    return result_df, summary_df


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 85)
    print("INTERSECTIONAL FAIRNESS THRESHOLD OPTIMIZATION")
    print("=" * 85)

    print("\nObjectives:")
    print(f"Maximize: {MAXIMIZE_OBJECTIVES}")
    print(f"Minimize: {MINIMIZE_OBJECTIVES}")

    print("\nMinimum accuracy constraints:")
    print(ACCURACY_CONSTRAINTS)

    print("\nLoading existing validation reports...")

    group_df, gap_df = load_and_validate_data()

    print("Input validation passed.")
    print(f"Group records: {len(group_df)}")
    print(f"Threshold records: {len(gap_df)}")
    print(f"Eligible groups per threshold: {EXPECTED_GROUPS}")
    print("Independent test set: NOT ACCESSED")

    result_df, summary_df = optimize_thresholds(gap_df)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    result_df.to_csv(
        OUTPUT_PATH,
        index=False,
    )

    summary_df.to_csv(
        SUMMARY_OUTPUT_PATH,
        index=False,
    )

    print("\n" + "=" * 85)
    print("OPTIMIZATION SUMMARY")
    print("=" * 85)

    print(
        summary_df.to_string(index=False)
    )

    print("\nSaved reports:")
    print(OUTPUT_PATH)
    print(SUMMARY_OUTPUT_PATH)

    print("\nOptimization completed successfully.")


if __name__ == "__main__":
    main()
