
"""
Neural Network Fairness Bootstrap Convergence Analysis
=======================================================

Evaluates how bootstrap iteration count affects the convergence
of fairness percentile confidence intervals.

Uses:
- Validation predictions only.
- One fixed random seed.
- Cumulative bootstrap samples.
- Five iteration checkpoints.
- Seven classification thresholds.
- Gender and age subgroup analyses.

The independent test dataset is never accessed.
"""

from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

ROOT = Path(__file__).resolve().parent.parent

PREDICTIONS_PATH = (
    ROOT / "reports" / "neural_network_individual_predictions.csv"
)

RAW_DATA_PATH = (
    ROOT / "data" / "raw" / "application_train.csv"
)

OUTPUT_PATH = (
    ROOT / "reports" / "neural_network_fairness_bootstrap_convergence.csv"
)

SUMMARY_PATH = (
    ROOT / "reports" / "neural_network_fairness_bootstrap_convergence_summary.csv"
)

RANDOM_SEED = 42

ITERATION_CHECKPOINTS = [100, 250, 500, 750, 1000]

MAX_ITERATIONS = max(ITERATION_CHECKPOINTS)

CONFIDENCE_LEVEL = 0.95

THRESHOLDS = np.array(
    [0.30, 0.40, 0.50, 0.60, 0.654183, 0.70, 0.80],
    dtype=float,
)

AGE_BINS = [0, 25, 35, 45, 55, 65, np.inf]

AGE_LABELS = [
    "Under 25",
    "25-34",
    "35-44",
    "45-54",
    "55-64",
    "65+",
]

METRICS = [
    "Demographic_Parity_Difference",
    "Equal_Opportunity_Difference",
    "False_Positive_Rate_Difference",
    "Equalized_Odds_Difference",
]


# ============================================================
# LOAD AND VALIDATE DATA
# ============================================================

def load_validation_data():
    """Load validation predictions and match demographic records."""

    print("\nLoading validation predictions...")

    predictions = pd.read_csv(PREDICTIONS_PATH)

    required_columns = [
        "Applicant_ID",
        "Actual_Default",
        "Predicted_Probability",
    ]

    missing = set(required_columns) - set(predictions.columns)

    if missing:
        raise ValueError(
            f"Missing prediction columns: {sorted(missing)}"
        )

    predictions = predictions[required_columns].copy()

    predictions["Applicant_ID"] = predictions[
        "Applicant_ID"
    ].astype(int)

    predictions["Actual_Default"] = predictions[
        "Actual_Default"
    ].astype(int)

    predictions["Predicted_Probability"] = predictions[
        "Predicted_Probability"
    ].astype(float)

    if predictions["Applicant_ID"].duplicated().any():
        raise ValueError("Duplicate applicant IDs detected.")

    if not predictions["Actual_Default"].isin([0, 1]).all():
        raise ValueError("Invalid target values.")

    if not predictions["Predicted_Probability"].between(
        0, 1
    ).all():
        raise ValueError("Invalid prediction probabilities.")

    print(f"Validation applicants: {len(predictions):,}")

    print("\nLoading demographic information...")

    demographics = pd.read_csv(
        RAW_DATA_PATH,
        usecols=[
            "SK_ID_CURR",
            "CODE_GENDER",
            "DAYS_BIRTH",
            "TARGET",
        ],
    )

    demographics = demographics.rename(
        columns={
            "SK_ID_CURR": "Applicant_ID",
            "TARGET": "Raw_Target",
        }
    )

    merged = predictions.merge(
        demographics,
        on="Applicant_ID",
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    if not (merged["_merge"] == "both").all():
        raise ValueError(
            "Some validation applicants could not be matched."
        )

    merged = merged.drop(columns="_merge")

    if not np.array_equal(
        merged["Actual_Default"].to_numpy(),
        merged["Raw_Target"].to_numpy(),
    ):
        raise ValueError("Target alignment failed.")

    merged["Age_Years"] = (
        -merged["DAYS_BIRTH"] / 365.25
    )

    merged["Age_Group"] = pd.cut(
        merged["Age_Years"],
        bins=AGE_BINS,
        labels=AGE_LABELS,
        right=False,
    )

    if merged["Age_Group"].isna().any():
        raise ValueError("Age group assignment failed.")

    print("Applicant matching and target alignment passed.")

    return merged


# ============================================================
# PREPARE DEMOGRAPHIC SUBGROUPS
# ============================================================

def prepare_groups(data):
    """Prepare gender and age arrays for bootstrap resampling."""

    groups = {}

    gender_data = data[
        data["CODE_GENDER"].isin(["F", "M"])
    ].copy()

    groups["Gender"] = []

    for gender in ["F", "M"]:

        subset = gender_data[
            gender_data["CODE_GENDER"] == gender
        ]

        groups["Gender"].append(
            (
                gender,
                subset["Actual_Default"].to_numpy(
                    dtype=np.int8
                ),
                subset["Predicted_Probability"].to_numpy(
                    dtype=np.float64
                ),
            )
        )

    age_data = data.dropna(
        subset=["Age_Group"]
    ).copy()

    groups["Age"] = []

    for age_group in AGE_LABELS:

        subset = age_data[
            age_data["Age_Group"] == age_group
        ]

        groups["Age"].append(
            (
                age_group,
                subset["Actual_Default"].to_numpy(
                    dtype=np.int8
                ),
                subset["Predicted_Probability"].to_numpy(
                    dtype=np.float64
                ),
            )
        )

    print("\nSubgroup information:")

    for group_type, subgroup_list in groups.items():

        print(f"\n{group_type}:")

        for name, y_true, probabilities in subgroup_list:

            positives = int((y_true == 1).sum())
            negatives = int((y_true == 0).sum())

            print(
                f"{name}: n={len(y_true):,}, "
                f"defaults={positives:,}, "
                f"non-defaults={negatives:,}"
            )

            if positives == 0 or negatives == 0:
                raise ValueError(
                    f"{group_type}/{name} lacks one target class."
                )

    return groups


# ============================================================
# FAIRNESS METRICS
# ============================================================

def calculate_group_rates(y_true, probabilities):
    """Calculate selection rate, TPR and FPR for all thresholds."""

    y_true = np.asarray(y_true, dtype=np.int8)

    probabilities = np.asarray(
        probabilities,
        dtype=np.float64,
    )

    positive_mask = y_true == 1
    negative_mask = y_true == 0

    if positive_mask.sum() == 0 or negative_mask.sum() == 0:
        raise ValueError(
            "Bootstrap subgroup contains one class only."
        )

    predicted_positive = (
        probabilities[None, :] >= THRESHOLDS[:, None]
    )

    selection_rate = predicted_positive.mean(axis=1)

    tpr = predicted_positive[:, positive_mask].mean(axis=1)

    fpr = predicted_positive[:, negative_mask].mean(axis=1)

    return np.column_stack(
        [
            selection_rate,
            tpr,
            fpr,
        ]
    )


def calculate_fairness_gaps(group_rates):
    """Calculate maximum-minus-minimum subgroup disparities."""

    selection = group_rates[:, :, 0]
    tpr = group_rates[:, :, 1]
    fpr = group_rates[:, :, 2]

    dp_gap = selection.max(axis=1) - selection.min(axis=1)

    eopp_gap = tpr.max(axis=1) - tpr.min(axis=1)

    fpr_gap = fpr.max(axis=1) - fpr.min(axis=1)

    eodds_gap = np.maximum(eopp_gap, fpr_gap)

    return {
        "Demographic_Parity_Difference": dp_gap,
        "Equal_Opportunity_Difference": eopp_gap,
        "False_Positive_Rate_Difference": fpr_gap,
        "Equalized_Odds_Difference": eodds_gap,
    }


# ============================================================
# FIXED POINT ESTIMATES
# ============================================================

def calculate_point_estimates(groups):
    """Calculate observed fairness estimates."""

    estimates = {}

    for group_type, subgroup_list in groups.items():

        rates = []

        for name, y_true, probabilities in subgroup_list:

            rates.append(
                calculate_group_rates(
                    y_true,
                    probabilities,
                )
            )

        rates = np.stack(rates, axis=1)

        estimates[group_type] = calculate_fairness_gaps(
            rates
        )

    return estimates


# ============================================================
# CUMULATIVE BOOTSTRAP CONVERGENCE
# ============================================================

def run_convergence_bootstrap(groups, point_estimates):
    """Calculate percentile intervals at cumulative checkpoints."""

    rng = np.random.default_rng(RANDOM_SEED)

    alpha = 1.0 - CONFIDENCE_LEVEL

    results = []

    for group_type, subgroup_list in groups.items():

        print(
            f"\nRunning {group_type} convergence bootstrap..."
        )

        bootstrap_results = {
            metric: np.full(
                (MAX_ITERATIONS, len(THRESHOLDS)),
                np.nan,
                dtype=np.float64,
            )
            for metric in METRICS
        }

        valid_iterations = 0

        for iteration in range(MAX_ITERATIONS):

            sampled_group_rates = []

            try:

                for name, y_true, probabilities in subgroup_list:

                    sample_indices = rng.integers(
                        0,
                        len(y_true),
                        size=len(y_true),
                    )

                    sampled_y = y_true[sample_indices]

                    sampled_probabilities = probabilities[
                        sample_indices
                    ]

                    rates = calculate_group_rates(
                        sampled_y,
                        sampled_probabilities,
                    )

                    sampled_group_rates.append(rates)

                sampled_group_rates = np.stack(
                    sampled_group_rates,
                    axis=1,
                )

                gaps = calculate_fairness_gaps(
                    sampled_group_rates
                )

                for metric in METRICS:
                    bootstrap_results[metric][
                        valid_iterations
                    ] = gaps[metric]

                valid_iterations += 1

            except ValueError:
                continue

            if (iteration + 1) % 250 == 0:
                print(
                    f"Completed {iteration + 1:,}/"
                    f"{MAX_ITERATIONS:,} iterations"
                )

        if valid_iterations < MAX_ITERATIONS * 0.95:
            raise RuntimeError(
                f"Insufficient valid bootstrap iterations "
                f"for {group_type}: {valid_iterations}"
            )

        print(
            f"Valid bootstrap iterations: "
            f"{valid_iterations:,}/{MAX_ITERATIONS:,}"
        )

        for checkpoint in ITERATION_CHECKPOINTS:

            if checkpoint > valid_iterations:
                raise RuntimeError(
                    f"Checkpoint {checkpoint} exceeds "
                    f"valid iterations for {group_type}."
                )

            for metric in METRICS:

                values = bootstrap_results[metric][
                    :checkpoint
                ]

                lower = np.quantile(
                    values,
                    alpha / 2,
                    axis=0,
                )

                upper = np.quantile(
                    values,
                    1 - alpha / 2,
                    axis=0,
                )

                for index, threshold in enumerate(THRESHOLDS):

                    results.append(
                        {
                            "Group_Type": group_type,
                            "Threshold": threshold,
                            "Metric": metric,
                            "Bootstrap_Iterations": checkpoint,
                            "Random_Seed": RANDOM_SEED,
                            "Point_Estimate": point_estimates[
                                group_type
                            ][metric][index],
                            "CI_Lower": lower[index],
                            "CI_Upper": upper[index],
                            "CI_Width": (
                                upper[index] - lower[index]
                            ),
                            "Confidence_Level": CONFIDENCE_LEVEL,
                            "Valid_Bootstrap_Samples": checkpoint,
                        }
                    )

    return pd.DataFrame(results)


# ============================================================
# CONVERGENCE SUMMARY
# ============================================================

def create_convergence_summary(results):
    """Compare CI changes between consecutive checkpoints."""

    grouping = [
        "Group_Type",
        "Threshold",
        "Metric",
    ]

    records = []

    for keys, subset in results.groupby(grouping):

        subset = subset.sort_values(
            "Bootstrap_Iterations"
        ).reset_index(drop=True)

        for index, current in subset.iterrows():

            if index == 0:
                previous = None

                lower_change = np.nan
                upper_change = np.nan
                width_change = np.nan

            else:
                previous = subset.iloc[index - 1]

                lower_change = abs(
                    current["CI_Lower"] - previous["CI_Lower"]
                )

                upper_change = abs(
                    current["CI_Upper"] - previous["CI_Upper"]
                )

                width_change = abs(
                    current["CI_Width"] - previous["CI_Width"]
                )

            records.append(
                {
                    "Group_Type": keys[0],
                    "Threshold": keys[1],
                    "Metric": keys[2],
                    "Bootstrap_Iterations": int(
                        current["Bootstrap_Iterations"]
                    ),
                    "Point_Estimate": current["Point_Estimate"],
                    "CI_Lower": current["CI_Lower"],
                    "CI_Upper": current["CI_Upper"],
                    "CI_Width": current["CI_Width"],
                    "Absolute_CI_Lower_Change": lower_change,
                    "Absolute_CI_Upper_Change": upper_change,
                    "Absolute_CI_Width_Change": width_change,
                }
            )

    return pd.DataFrame(records)


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("NEURAL NETWORK FAIRNESS BOOTSTRAP CONVERGENCE")
    print("=" * 75)

    print(f"Random seed: {RANDOM_SEED}")
    print(f"Iteration checkpoints: {ITERATION_CHECKPOINTS}")
    print(f"Maximum bootstrap iterations: {MAX_ITERATIONS:,}")
    print(f"Confidence level: {CONFIDENCE_LEVEL:.0%}")
    print(f"Thresholds: {THRESHOLDS.tolist()}")
    print("Data source: Validation predictions only")
    print("Independent test set: NOT USED")
    print("Sampling strategy: Cumulative bootstrap samples")

    data = load_validation_data()

    groups = prepare_groups(data)

    print("\nCalculating fixed point estimates...")

    point_estimates = calculate_point_estimates(groups)

    results = run_convergence_bootstrap(
        groups,
        point_estimates,
    )

    summary = create_convergence_summary(results)

    expected_rows = (
        len(ITERATION_CHECKPOINTS)
        * len(groups)
        * len(THRESHOLDS)
        * len(METRICS)
    )

    if len(results) != expected_rows:
        raise RuntimeError(
            f"Unexpected result count: {len(results)} "
            f"(expected {expected_rows})"
        )

    if results.isna().any().any():
        raise RuntimeError(
            "Missing values detected in convergence results."
        )

    if not (
        results["CI_Lower"] <= results["CI_Upper"]
    ).all():
        raise RuntimeError("Invalid confidence interval bounds.")

    if not (
        results["CI_Width"] >= 0
    ).all():
        raise RuntimeError("Negative confidence interval width.")

    if not (
        results["Valid_Bootstrap_Samples"]
        == results["Bootstrap_Iterations"]
    ).all():
        raise RuntimeError("Checkpoint sample counts do not match.")

    results.to_csv(OUTPUT_PATH, index=False)

    summary.to_csv(SUMMARY_PATH, index=False)

    print("\n" + "=" * 75)
    print("BOOTSTRAP CONVERGENCE ANALYSIS COMPLETED")
    print("=" * 75)

    print(f"\nConvergence report: {OUTPUT_PATH}")
    print(f"Summary report: {SUMMARY_PATH}")

    print(f"\nConvergence report shape: {results.shape}")
    print(f"Summary report shape: {summary.shape}")

    selected_threshold = 0.654183

    selected = results[
        np.isclose(
            results["Threshold"],
            selected_threshold,
        )
    ]

    print(
        "\nSELECTED THRESHOLD CI WIDTHS "
        f"(threshold={selected_threshold}):"
    )

    print(
        selected[
            [
                "Group_Type",
                "Metric",
                "Bootstrap_Iterations",
                "CI_Width",
            ]
        ].to_string(index=False)
    )

    print("\nFinal checkpoint results:")

    final_results = results[
        results["Bootstrap_Iterations"] == MAX_ITERATIONS
    ]

    print(
        final_results.groupby("Group_Type")[
            "CI_Width"
        ].mean().to_string()
    )

    print("\nAll convergence validation checks passed.")


if __name__ == "__main__":
    main()
