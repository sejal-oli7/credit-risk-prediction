
"""
Neural Network Fairness Bootstrap Random Seed Stability Analysis
=================================================================

Evaluates the sensitivity of fairness bootstrap confidence intervals
to random seed selection.

Uses:
- Validation predictions only.
- Five independent random seeds.
- 1,000 bootstrap iterations per seed and demographic analysis.
- Seven classification thresholds.
- Gender and age subgroup analyses.

Outputs:
- reports/neural_network_fairness_seed_stability.csv
- reports/neural_network_fairness_seed_stability_summary.csv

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
    ROOT / "reports" / "neural_network_fairness_seed_stability.csv"
)

SUMMARY_PATH = (
    ROOT / "reports" / "neural_network_fairness_seed_stability_summary.csv"
)

SEEDS = [42, 21, 100, 2026, 7]

BOOTSTRAP_ITERATIONS = 1000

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
        raise ValueError("Bootstrap subgroup contains one class only.")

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
# POINT ESTIMATES
# ============================================================

def calculate_point_estimates(groups):
    """Calculate fixed point estimates independent of bootstrap seed."""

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

        estimates[group_type] = calculate_fairness_gaps(rates)

    return estimates


# ============================================================
# BOOTSTRAP FOR ONE SEED
# ============================================================

def run_bootstrap_for_seed(groups, point_estimates, seed):
    """Calculate confidence intervals using one random seed."""

    rng = np.random.default_rng(seed)

    alpha = 1.0 - CONFIDENCE_LEVEL

    results = []

    for group_type, subgroup_list in groups.items():

        print(
            f"\nSeed {seed} | Running {group_type} bootstrap..."
        )

        bootstrap_results = {
            metric: np.full(
                (BOOTSTRAP_ITERATIONS, len(THRESHOLDS)),
                np.nan,
                dtype=np.float64,
            )
            for metric in METRICS
        }

        valid_iterations = 0

        for iteration in range(BOOTSTRAP_ITERATIONS):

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
                        iteration
                    ] = gaps[metric]

                valid_iterations += 1

            except ValueError:
                continue

            if (iteration + 1) % 250 == 0:
                print(
                    f"Completed {iteration + 1:,}/"
                    f"{BOOTSTRAP_ITERATIONS:,} iterations"
                )

        if valid_iterations < BOOTSTRAP_ITERATIONS * 0.95:
            raise RuntimeError(
                f"Insufficient valid bootstrap iterations: "
                f"{group_type}, seed={seed}"
            )

        print(
            f"Valid iterations: "
            f"{valid_iterations:,}/{BOOTSTRAP_ITERATIONS:,}"
        )

        for metric in METRICS:

            values = bootstrap_results[metric][
                :valid_iterations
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
                        "Random_Seed": seed,
                        "Group_Type": group_type,
                        "Threshold": threshold,
                        "Metric": metric,
                        "Point_Estimate": point_estimates[
                            group_type
                        ][metric][index],
                        "CI_Lower": lower[index],
                        "CI_Upper": upper[index],
                        "CI_Width": upper[index] - lower[index],
                        "Confidence_Level": CONFIDENCE_LEVEL,
                        "Bootstrap_Iterations": BOOTSTRAP_ITERATIONS,
                        "Valid_Bootstrap_Samples": valid_iterations,
                    }
                )

    return pd.DataFrame(results)


# ============================================================
# SEED STABILITY SUMMARY
# ============================================================

def create_stability_summary(results):
    """Summarize confidence interval variability across seeds."""

    grouping = [
        "Group_Type",
        "Threshold",
        "Metric",
    ]

    summary = (
        results.groupby(grouping)
        .agg(
            Point_Estimate=("Point_Estimate", "mean"),
            Point_Estimate_Std=("Point_Estimate", "std"),
            CI_Lower_Mean=("CI_Lower", "mean"),
            CI_Lower_Std=("CI_Lower", "std"),
            CI_Lower_Min=("CI_Lower", "min"),
            CI_Lower_Max=("CI_Lower", "max"),
            CI_Upper_Mean=("CI_Upper", "mean"),
            CI_Upper_Std=("CI_Upper", "std"),
            CI_Upper_Min=("CI_Upper", "min"),
            CI_Upper_Max=("CI_Upper", "max"),
            CI_Width_Mean=("CI_Width", "mean"),
            CI_Width_Std=("CI_Width", "std"),
            CI_Width_Min=("CI_Width", "min"),
            CI_Width_Max=("CI_Width", "max"),
            Number_Of_Seeds=("Random_Seed", "nunique"),
        )
        .reset_index()
    )

    return summary


# ============================================================
# MAIN
# ============================================================

def main():

    print("=" * 75)
    print("NEURAL NETWORK FAIRNESS BOOTSTRAP SEED STABILITY")
    print("=" * 75)

    print(f"Seeds: {SEEDS}")
    print(f"Bootstrap iterations per seed: {BOOTSTRAP_ITERATIONS:,}")
    print(f"Total iterations per demographic analysis: "
          f"{len(SEEDS) * BOOTSTRAP_ITERATIONS:,}")
    print(f"Thresholds: {THRESHOLDS.tolist()}")
    print(f"Confidence level: {CONFIDENCE_LEVEL:.0%}")
    print("Data source: Validation predictions only")
    print("Independent test set: NOT USED")

    data = load_validation_data()

    groups = prepare_groups(data)

    print("\nCalculating fixed point estimates...")

    point_estimates = calculate_point_estimates(groups)

    all_results = []

    for seed in SEEDS:

        seed_results = run_bootstrap_for_seed(
            groups,
            point_estimates,
            seed,
        )

        all_results.append(seed_results)

    results = pd.concat(
        all_results,
        ignore_index=True,
    )

    summary = create_stability_summary(results)

    OUTPUT_PATH.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    results.to_csv(
        OUTPUT_PATH,
        index=False,
        float_format="%.8f",
    )

    summary.to_csv(
        SUMMARY_PATH,
        index=False,
        float_format="%.8f",
    )

    print("\n" + "=" * 75)
    print("SEED STABILITY ANALYSIS COMPLETED")
    print("=" * 75)

    print(f"\nSeed-specific report: {OUTPUT_PATH}")
    print(f"Summary report: {SUMMARY_PATH}")

    print(f"\nSeed-specific report shape: {results.shape}")
    print(f"Summary report shape: {summary.shape}")

    expected_rows = (
        len(SEEDS)
        * 2
        * len(THRESHOLDS)
        * len(METRICS)
    )

    if len(results) != expected_rows:
        raise ValueError(
            f"Expected {expected_rows} rows, "
            f"received {len(results)}."
        )

    if len(summary) != 2 * len(THRESHOLDS) * len(METRICS):
        raise ValueError("Unexpected summary row count.")

    if results.isna().any().any():
        raise ValueError("Missing values in seed-specific results.")

    if summary.isna().any().any():
        raise ValueError("Missing values in stability summary.")

    if not (results["CI_Lower"] <= results["CI_Upper"]).all():
        raise ValueError("Invalid confidence interval bounds.")

    if not (
        results["Valid_Bootstrap_Samples"] >=
        BOOTSTRAP_ITERATIONS * 0.95
    ).all():
        raise ValueError("Insufficient valid bootstrap samples.")

    point_variation = (
        results.groupby(
            ["Group_Type", "Threshold", "Metric"]
        )["Point_Estimate"]
        .std()
        .max()
    )

    print(f"\nMaximum point-estimate standard deviation: "
          f"{point_variation:.12f}")

    if not np.isclose(point_variation, 0.0, atol=1e-12):
        raise ValueError(
            "Point estimates unexpectedly vary across seeds."
        )

    print("\nMean confidence interval width by demographic group:")

    print(
        summary.groupby("Group_Type")["CI_Width_Mean"]
        .mean()
        .to_string()
    )

    print("\nMaximum CI width standard deviation by group:")

    print(
        summary.groupby("Group_Type")["CI_Width_Std"]
        .max()
        .to_string()
    )

    print("\nAll structural and stability checks passed.")


if __name__ == "__main__":
    main()
